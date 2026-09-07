"""Break-even arithmetic and the usable-context helper."""
from __future__ import annotations

import math

import pytest

from preload.economics import PROVIDERS, TIERS, ProviderPricing, check_corpus, self_hosted_breakeven, usable_context
from preload.prefill_cost import GPUS


def test_breakeven_queries_fall_as_prefill_gets_more_expensive() -> None:
    gpu, tier = GPUS["h100"], TIERS["nvme"]
    cheap = self_hosted_breakeven(30.0, prefill_seconds=20.0, gpu=gpu, tier=tier)
    expensive = self_hosted_breakeven(30.0, prefill_seconds=80.0, gpu=gpu, tier=tier)
    assert expensive.breakeven_queries_per_month < cheap.breakeven_queries_per_month


def test_tier_ordering() -> None:
    gpu = GPUS["h100"]
    results = {key: self_hosted_breakeven(30.0, 60.0, gpu, tier) for key, tier in TIERS.items()}
    assert TIERS["hbm"].price(gpu) > TIERS["ram"].price(gpu) > TIERS["nvme"].price(gpu) > TIERS["object"].price(gpu)
    assert results["nvme"].breakeven_queries_per_month < results["ram"].breakeven_queries_per_month
    assert results["hbm"].load_seconds == 0.0
    assert results["hbm"].storage_usd_month == pytest.approx(30.0 * 3.0 * 730 / 80)


def test_cache_never_pays_when_loading_costs_more_than_prefill() -> None:
    slow = self_hosted_breakeven(30.0, prefill_seconds=1.0, gpu=GPUS["h100"], tier=TIERS["object"])
    assert slow.saved_per_query_usd < 0
    assert math.isinf(slow.breakeven_queries_per_month)


def test_provider_breakeven_reads_and_rate() -> None:
    pricing = PROVIDERS["explicit-5m"]
    assert pricing.breakeven_reads == pytest.approx(0.25 / 0.9)
    # At exactly the break-even rate, Poisson arrivals give exactly break-even reads per write.
    reads_per_write = math.exp(pricing.min_queries_per_hour / 60 * pricing.ttl_minutes) - 1
    assert reads_per_write == pytest.approx(pricing.breakeven_reads)
    assert pricing.hit_rate(0) == 0 and 0 < pricing.hit_rate(10) < 1
    assert PROVIDERS["implicit"].breakeven_reads == 0
    assert math.isinf(ProviderPricing("x", "x", 1, 1, cache_read_mult=1.0).breakeven_reads)


def test_provider_cost_arithmetic() -> None:
    pricing = PROVIDERS["explicit-5m"]
    assert pricing.usd(input_tokens=1_000_000) == pytest.approx(3.0)
    assert pricing.usd(cache_write=1_000_000) == pytest.approx(3.75)
    assert pricing.usd(cache_read=1_000_000) == pytest.approx(0.30)
    assert pricing.usd(output_tokens=1_000_000) == pytest.approx(15.0)


def test_usable_context_and_warning() -> None:
    assert usable_context(131_072, "reasoning") == 32_768
    assert usable_context(131_072, "lookup") == 131_072
    assert usable_context(131_072, fraction=0.5) == 65_536
    assert check_corpus(20_000, 131_072, "reasoning").fits
    warning = check_corpus(100_000, 131_072, "reasoning")
    assert not warning.fits and warning.message.startswith("WARNING") and "4 shards" in warning.message
    with pytest.raises(KeyError):
        usable_context(1000, "nonsense")
