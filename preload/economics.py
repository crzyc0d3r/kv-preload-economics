"""Break-even analysis for keeping a prefilled KV cache around.

Self-hosted
    One prefill costs ``gpu $/h * prefill seconds``. Keeping the cache costs
    ``$/GB-month * cache GB`` in some storage tier, and every query that reuses
    it pays the tier's load time on the GPU instead of a prefill. The cache
    pays for itself once the monthly storage bill is smaller than the
    prefill cost saved: ``break-even queries/month = storage / saved``.

Provider-hosted
    Prompt caching is priced as a multiplier on the base input price: writes
    cost ``write_mult`` (commonly 1.25x), reads ``read_mult`` (commonly 0.1x)
    and entries expire after a TTL that is refreshed on each hit. Caching
    beats plain prefill once each write is followed by more than
    ``(write_mult - 1) / (1 - read_mult)`` reads within the TTL. With Poisson
    arrivals at rate ``lambda`` and TTL ``tau`` the expected reads per write
    are ``exp(lambda * tau) - 1``, which gives a minimum query rate.

Usable context
    Advertised windows are larger than what stays reliable on demanding
    tasks. ``usable_context`` applies a per-task fraction (configurable) and
    ``check_corpus`` warns when the corpus does not fit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .prefill_cost import GPUSpec
from .tables import format_table

HOURS_PER_MONTH = 730.0


# ---------------------------------------------------------------------------
# Storage tiers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StorageTier:
    """Where a KV cache can live between queries."""

    key: str
    name: str
    usd_per_gb_month: float | None  # None: derived from the GPU price (HBM)
    load_gbps: float  # bandwidth into GPU memory, GB/s (inf = already resident)
    first_byte_s: float = 0.0
    note: str = ""

    def price(self, gpu: GPUSpec) -> float:
        """$/GB-month; HBM is charged as its share of the GPU's hourly price."""
        if self.usd_per_gb_month is not None:
            return self.usd_per_gb_month
        return gpu.usd_per_hour * HOURS_PER_MONTH / gpu.hbm_gb

    def load_seconds(self, cache_gb: float) -> float:
        """Time to bring the cache into GPU memory."""
        if math.isinf(self.load_gbps):
            return 0.0
        return self.first_byte_s + cache_gb / self.load_gbps


TIERS: dict[str, StorageTier] = {
    "hbm": StorageTier("hbm", "GPU HBM (resident)", None, math.inf, note="opportunity cost of GPU memory"),
    "ram": StorageTier("ram", "CPU RAM (pinned)", 4.0, 25.0, note="PCIe transfer per query"),
    "nvme": StorageTier("nvme", "Local NVMe", 0.15, 5.0, 0.001, note="disk read per query"),
    "object": StorageTier("object", "Object storage", 0.023, 0.5, 0.1, note="network fetch per query"),
}


@dataclass(frozen=True)
class SelfHostedBreakEven:
    """Outcome of :func:`self_hosted_breakeven`."""

    tier: StorageTier
    cache_gb: float
    prefill_seconds: float
    prefill_usd: float
    load_seconds: float
    load_usd: float
    storage_usd_month: float

    @property
    def saved_per_query_usd(self) -> float:
        """Prefill cost avoided per query, net of the load cost."""
        return self.prefill_usd - self.load_usd

    @property
    def breakeven_queries_per_month(self) -> float:
        """Queries per month needed for the cache to pay for itself."""
        if self.saved_per_query_usd <= 0:
            return math.inf
        return self.storage_usd_month / self.saved_per_query_usd


def self_hosted_breakeven(cache_gb: float, prefill_seconds: float, gpu: GPUSpec, tier: StorageTier) -> SelfHostedBreakEven:
    """Compare storing the cache in ``tier`` with recomputing it every time."""
    usd_per_second = gpu.usd_per_hour / 3600.0
    load_seconds = tier.load_seconds(cache_gb)
    return SelfHostedBreakEven(
        tier=tier,
        cache_gb=cache_gb,
        prefill_seconds=prefill_seconds,
        prefill_usd=prefill_seconds * usd_per_second,
        load_seconds=load_seconds,
        load_usd=load_seconds * usd_per_second,
        storage_usd_month=tier.price(gpu) * cache_gb,
    )


def self_hosted_table(cache_gb: float, prefill_seconds: float, gpu: GPUSpec, tiers: list[StorageTier] | None = None) -> str:
    """One row per storage tier."""
    rows = []
    for tier in tiers or list(TIERS.values()):
        result = self_hosted_breakeven(cache_gb, prefill_seconds, gpu, tier)
        rows.append(
            [
                tier.name,
                tier.price(gpu),
                result.storage_usd_month,
                result.load_seconds,
                result.saved_per_query_usd,
                result.breakeven_queries_per_month,
                result.breakeven_queries_per_month / 30.0,
            ]
        )
    headers = ["tier", "$/GB-mo", "storage $/mo", "load s", "saved $/query", "break-even q/mo", "q/day"]
    title = (
        f"Self-hosted break-even: cache {cache_gb:.1f} GB, prefill {prefill_seconds:.1f} s "
        f"(${prefill_seconds * gpu.usd_per_hour / 3600:.4f}) on {gpu.name} @ ${gpu.usd_per_hour}/h"
    )
    return format_table(headers, rows, title=title)


# ---------------------------------------------------------------------------
# Provider prompt caching
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProviderPricing:
    """Token prices in $/million plus cache multipliers and TTL."""

    key: str
    name: str
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    cache_write_mult: float = 1.25
    cache_read_mult: float = 0.1
    ttl_minutes: float = 5.0

    @property
    def breakeven_reads(self) -> float:
        """Reads per write at which caching costs the same as no caching."""
        if self.cache_read_mult >= 1:
            return math.inf
        return max(0.0, (self.cache_write_mult - 1.0) / (1.0 - self.cache_read_mult))

    @property
    def min_queries_per_hour(self) -> float:
        """Poisson arrival rate above which caching pays off (TTL refreshed on hit)."""
        if math.isinf(self.breakeven_reads):
            return math.inf
        return math.log1p(self.breakeven_reads) / self.ttl_minutes * 60.0

    def hit_rate(self, queries_per_hour: float) -> float:
        """Expected cache-hit fraction for Poisson arrivals."""
        return 1.0 - math.exp(-queries_per_hour / 60.0 * self.ttl_minutes)

    def usd(self, input_tokens: float = 0, output_tokens: float = 0, cache_read: float = 0, cache_write: float = 0) -> float:
        """Cost of one request broken down by token class."""
        base = self.input_usd_per_mtok / 1e6
        return (
            input_tokens * base
            + cache_read * base * self.cache_read_mult
            + cache_write * base * self.cache_write_mult
            + output_tokens * self.output_usd_per_mtok / 1e6
        )


PROVIDERS: dict[str, ProviderPricing] = {
    "explicit-5m": ProviderPricing("explicit-5m", "explicit cache, 5 min TTL (1.25x / 0.1x)", 3.0, 15.0, 1.25, 0.1, 5),
    "explicit-1h": ProviderPricing("explicit-1h", "explicit cache, 1 h TTL (2x / 0.1x)", 3.0, 15.0, 2.0, 0.1, 60),
    "implicit": ProviderPricing("implicit", "implicit cache, no write premium (1x / 0.5x)", 3.0, 15.0, 1.0, 0.5, 10),
}


def provider_table(corpus_tokens: int, providers: list[ProviderPricing] | None = None) -> str:
    """Break-even reads and minimum query rate per provider pricing model."""
    rows = []
    for pricing in providers or list(PROVIDERS.values()):
        write = pricing.usd(cache_write=corpus_tokens)
        read = pricing.usd(cache_read=corpus_tokens)
        plain = pricing.usd(input_tokens=corpus_tokens)
        rows.append(
            [
                pricing.name,
                pricing.ttl_minutes,
                plain,
                write,
                read,
                pricing.breakeven_reads,
                pricing.min_queries_per_hour,
            ]
        )
    headers = ["pricing", "TTL min", "plain $", "write $", "read $", "break-even reads/write", "min q/hour"]
    return format_table(headers, rows, title=f"Provider prompt caching for a {corpus_tokens:,}-token corpus")


# ---------------------------------------------------------------------------
# Usable context
# ---------------------------------------------------------------------------
DEGRADATION_PROFILES: dict[str, float] = {
    "lookup": 1.0,  # needle-in-a-haystack style retrieval stays fine near the limit
    "summarization": 0.5,
    "reasoning": 0.25,  # multi-hop reasoning over the whole context degrades early
}


@dataclass(frozen=True)
class ContextCheck:
    """Result of :func:`check_corpus`."""

    advertised_tokens: int
    usable_tokens: int
    corpus_tokens: int
    profile: str

    @property
    def fits(self) -> bool:
        return self.corpus_tokens <= self.usable_tokens

    @property
    def message(self) -> str:
        if self.fits:
            return (
                f"OK: corpus {self.corpus_tokens:,} tokens fits the usable window "
                f"({self.usable_tokens:,} of {self.advertised_tokens:,} advertised, profile '{self.profile}')."
            )
        return (
            f"WARNING: corpus {self.corpus_tokens:,} tokens exceeds the usable window of "
            f"{self.usable_tokens:,} tokens ({self.advertised_tokens:,} advertised, profile '{self.profile}'); "
            f"expect quality loss or split the corpus ({math.ceil(self.corpus_tokens / self.usable_tokens)} shards)."
        )


def usable_context(advertised_tokens: int, profile: str = "reasoning", fraction: float | None = None) -> int:
    """Tokens that remain reliable for ``profile`` (or an explicit fraction)."""
    if fraction is None:
        if profile not in DEGRADATION_PROFILES:
            raise KeyError(f"unknown profile {profile!r}; choose from {sorted(DEGRADATION_PROFILES)}")
        fraction = DEGRADATION_PROFILES[profile]
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    return int(advertised_tokens * fraction)


def check_corpus(corpus_tokens: int, advertised_tokens: int = 131072, profile: str = "reasoning", fraction: float | None = None) -> ContextCheck:
    """Compare the corpus against the usable window and build a warning."""
    return ContextCheck(advertised_tokens, usable_context(advertised_tokens, profile, fraction), corpus_tokens, profile)
