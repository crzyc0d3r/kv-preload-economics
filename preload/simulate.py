"""Simulate a month of queries against three serving strategies.

A. **RAG** (self-hosted): retrieve ``k`` chunks and prefill them with the
   question on every query.
B. **Naive preloading** (self-hosted): the whole corpus is prefilled once,
   its KV cache lives in a storage tier, every query loads it (unless the
   tier is GPU memory), prefills only the question and decodes against the
   full context. Pays the tier's storage price for the month.
C. **Provider prompt caching**: the corpus is sent as a cached prefix; a
   query within the TTL of the previous one is a cache read, otherwise a
   cache write. Arrivals follow a Poisson process so the hit rate emerges
   from the query rate and the TTL.

A fourth row, provider calls without caching, is printed as a reference.

Self-hosted cost is GPU seconds times the hourly price (per-second billing,
no idle time); decode time is a memory-bandwidth estimate where the weight
read is amortised over ``decode_batch`` concurrent sequences but every
sequence reads its own KV cache. Latency is time to first token (TTFT).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import mean

from .economics import ProviderPricing, StorageTier, check_corpus
from .kvsize import ModelSpec, kv_bytes
from .prefill_cost import GPUSpec, prefill_seconds
from .tables import format_table

SECONDS_PER_DAY = 86400.0


@dataclass(frozen=True)
class SimConfig:
    """Everything the simulation needs; see the CLI for defaults."""

    model: ModelSpec
    gpu: GPUSpec
    tier: StorageTier
    provider: ProviderPricing
    corpus_tokens: int = 100_000
    queries_per_day: float = 200.0
    days: int = 30
    query_tokens: int = 200
    output_tokens: int = 300
    rag_chunks: int = 8
    chunk_tokens: int = 512
    retrieval_latency_s: float = 0.05
    provider_overhead_s: float = 0.4
    provider_gpus: int = 8
    efficiency: float = 0.5
    num_gpus: int = 1
    decode_batch: int = 8
    advertised_context: int = 131072
    profile: str = "reasoning"
    seed: int = 0

    @property
    def rag_prompt_tokens(self) -> int:
        return self.rag_chunks * self.chunk_tokens + self.query_tokens

    @property
    def cache_gb(self) -> float:
        return kv_bytes(self.model, self.corpus_tokens) / 1e9


@dataclass(frozen=True)
class StrategyResult:
    """Per-strategy totals for the simulated month."""

    label: str
    queries: int
    compute_usd: float
    storage_usd: float
    ttfts: tuple[float, ...]
    hit_rate: float | None
    note: str

    @property
    def total_usd(self) -> float:
        return self.compute_usd + self.storage_usd

    @property
    def usd_per_query(self) -> float:
        return self.total_usd / self.queries if self.queries else 0.0

    @property
    def mean_ttft(self) -> float:
        return mean(self.ttfts) if self.ttfts else 0.0

    @property
    def p95_ttft(self) -> float:
        return percentile(self.ttfts, 95)


def percentile(values: tuple[float, ...] | list[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in 0..100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[rank - 1]


def poisson_arrivals(rate_per_second: float, horizon_s: float, rng: random.Random) -> list[float]:
    """Arrival timestamps of a Poisson process (exponential gaps)."""
    times: list[float] = []
    now = 0.0
    while True:
        now += rng.expovariate(rate_per_second)
        if now > horizon_s:
            return times
        times.append(now)


def gpu_usd(cfg: SimConfig, seconds: float) -> float:
    """Cost of ``seconds`` of self-hosted GPU time."""
    return seconds * cfg.gpu.usd_per_hour * cfg.num_gpus / 3600.0


def decode_seconds(cfg: SimConfig, context_tokens: int) -> float:
    """Memory-bound decode time for one answer against ``context_tokens``."""
    bandwidth = cfg.gpu.hbm_gbps * 1e9 * cfg.num_gpus
    per_token = (cfg.model.weights_bytes / cfg.decode_batch + kv_bytes(cfg.model, context_tokens)) / bandwidth
    return cfg.output_tokens * per_token


def simulate_rag(cfg: SimConfig, arrivals: list[float]) -> StrategyResult:
    """Strategy A: retrieve top-k chunks, prefill them every time."""
    prefill = prefill_seconds(cfg.model, cfg.rag_prompt_tokens, cfg.gpu, cfg.efficiency, cfg.num_gpus)
    decode = decode_seconds(cfg, cfg.rag_prompt_tokens)
    ttft = cfg.retrieval_latency_s + prefill
    n = len(arrivals)
    return StrategyResult(
        label=f"A  RAG, top-{cfg.rag_chunks} x {cfg.chunk_tokens} tok (self-hosted)",
        queries=n,
        compute_usd=n * gpu_usd(cfg, prefill + decode),
        storage_usd=0.0,
        ttfts=(ttft,) * n,
        hit_rate=None,
        note=f"prefill {cfg.rag_prompt_tokens:,} tok/query, decode {decode:.1f} s",
    )


def simulate_preload(cfg: SimConfig, arrivals: list[float]) -> StrategyResult:
    """Strategy B: whole corpus cached in ``cfg.tier``, loaded per query."""
    initial_prefill = prefill_seconds(cfg.model, cfg.corpus_tokens, cfg.gpu, cfg.efficiency, cfg.num_gpus)
    load = cfg.tier.load_seconds(cfg.cache_gb)
    query_prefill = prefill_seconds(
        cfg.model, cfg.query_tokens, cfg.gpu, cfg.efficiency, cfg.num_gpus, context=cfg.corpus_tokens
    )
    decode = decode_seconds(cfg, cfg.corpus_tokens + cfg.query_tokens)
    n = len(arrivals)
    per_query = load + query_prefill + decode
    return StrategyResult(
        label=f"B  preload, cache in {cfg.tier.name} (self-hosted)",
        queries=n,
        compute_usd=gpu_usd(cfg, initial_prefill) + n * gpu_usd(cfg, per_query),
        storage_usd=cfg.tier.price(cfg.gpu) * cfg.cache_gb * cfg.days / 30.0,
        ttfts=(load + query_prefill,) * n,
        hit_rate=1.0,
        note=f"cache {cfg.cache_gb:.1f} GB, load {load:.1f} s, decode {decode:.1f} s",
    )


def simulate_provider(cfg: SimConfig, arrivals: list[float], caching: bool = True) -> StrategyResult:
    """Strategy C: provider prompt caching with TTL (or plain calls if ``caching`` is off)."""
    pricing = cfg.provider
    ttl_s = pricing.ttl_minutes * 60.0
    full_prefill = cfg.provider_overhead_s + prefill_seconds(
        cfg.model, cfg.corpus_tokens + cfg.query_tokens, cfg.gpu, cfg.efficiency, cfg.provider_gpus
    )
    cached_prefill = cfg.provider_overhead_s + prefill_seconds(
        cfg.model, cfg.query_tokens, cfg.gpu, cfg.efficiency, cfg.provider_gpus, context=cfg.corpus_tokens
    )
    usd = 0.0
    hits = 0
    ttfts: list[float] = []
    last: float | None = None
    for now in arrivals:
        hit = caching and last is not None and now - last <= ttl_s
        last = now
        if hit:
            hits += 1
            usd += pricing.usd(input_tokens=cfg.query_tokens, output_tokens=cfg.output_tokens, cache_read=cfg.corpus_tokens)
            ttfts.append(cached_prefill)
        elif caching:
            usd += pricing.usd(input_tokens=cfg.query_tokens, output_tokens=cfg.output_tokens, cache_write=cfg.corpus_tokens)
            ttfts.append(full_prefill)
        else:
            usd += pricing.usd(input_tokens=cfg.corpus_tokens + cfg.query_tokens, output_tokens=cfg.output_tokens)
            ttfts.append(full_prefill)
    n = len(arrivals)
    label = f"C  provider {pricing.name}" if caching else "   provider, no caching (reference)"
    expected = pricing.hit_rate(cfg.queries_per_day / 24.0)
    note = f"expected hit rate {expected:.0%} at {cfg.queries_per_day / 24:.1f} q/h" if caching else ""
    return StrategyResult(label, n, usd, 0.0, tuple(ttfts), hits / n if (n and caching) else None, note)


def run(cfg: SimConfig) -> list[StrategyResult]:
    """Run all strategies on one shared arrival sequence."""
    rng = random.Random(cfg.seed)
    arrivals = poisson_arrivals(cfg.queries_per_day / SECONDS_PER_DAY, cfg.days * SECONDS_PER_DAY, rng)
    return [
        simulate_rag(cfg, arrivals),
        simulate_preload(cfg, arrivals),
        simulate_provider(cfg, arrivals, caching=True),
        simulate_provider(cfg, arrivals, caching=False),
    ]


def simulation_table(cfg: SimConfig, results: list[StrategyResult]) -> str:
    """Render the strategy comparison plus the usable-context check."""
    rows = [
        [
            r.label,
            r.queries,
            r.total_usd,
            r.usd_per_query,
            r.mean_ttft,
            r.p95_ttft,
            "-" if r.hit_rate is None else f"{r.hit_rate:.0%}",
            r.note,
        ]
        for r in results
    ]
    headers = ["strategy", "queries", "$/month", "$/query", "mean TTFT s", "p95 TTFT s", "hit rate", "notes"]
    title = (
        f"Simulated {cfg.days} days: corpus {cfg.corpus_tokens:,} tok, {cfg.queries_per_day:g} q/day, "
        f"{cfg.model.name}, {cfg.num_gpus}x {cfg.gpu.name} @ ${cfg.gpu.usd_per_hour}/h, seed {cfg.seed}"
    )
    check = check_corpus(cfg.corpus_tokens, cfg.advertised_context, cfg.profile)
    return format_table(headers, rows, title=title) + "\n" + check.message
