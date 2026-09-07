"""Simulation behaviour: determinism, hit-rate law, cost trends."""
from __future__ import annotations

import random

import pytest

from preload.cli import main
from preload.economics import PROVIDERS, TIERS
from preload.kvsize import MODELS
from preload.prefill_cost import GPUS
from preload.simulate import SimConfig, percentile, poisson_arrivals, run


def _cfg(**overrides: object) -> SimConfig:
    base = dict(model=MODELS["llama3-70b"], gpu=GPUS["h100"], tier=TIERS["nvme"], provider=PROVIDERS["explicit-5m"])
    base.update(overrides)
    return SimConfig(**base)  # type: ignore[arg-type]


def test_deterministic_for_a_seed() -> None:
    first, second = run(_cfg(seed=7)), run(_cfg(seed=7))
    assert [r.total_usd for r in first] == [r.total_usd for r in second]
    assert [r.total_usd for r in first] != [r.total_usd for r in run(_cfg(seed=8))]


def test_hit_rate_matches_poisson_closed_form() -> None:
    for qpd in (50.0, 200.0, 2000.0):
        result = run(_cfg(queries_per_day=qpd, seed=1))[2]
        expected = PROVIDERS["explicit-5m"].hit_rate(qpd / 24)
        assert result.hit_rate == pytest.approx(expected, abs=0.05)
    low, high = run(_cfg(queries_per_day=20))[2], run(_cfg(queries_per_day=2000))[2]
    assert low.hit_rate < high.hit_rate
    assert low.usd_per_query > high.usd_per_query


def test_preload_cost_per_query_falls_with_volume_and_rag_ignores_corpus_size() -> None:
    few, many = run(_cfg(queries_per_day=10))[1], run(_cfg(queries_per_day=1000))[1]
    assert many.usd_per_query < few.usd_per_query
    small, large = run(_cfg(corpus_tokens=20_000))[0], run(_cfg(corpus_tokens=120_000))[0]
    assert small.mean_ttft == pytest.approx(large.mean_ttft)
    assert run(_cfg(corpus_tokens=120_000))[1].mean_ttft > run(_cfg(corpus_tokens=20_000))[1].mean_ttft


def test_hbm_has_no_load_time_but_pays_storage() -> None:
    hbm, nvme = run(_cfg(tier=TIERS["hbm"]))[1], run(_cfg(tier=TIERS["nvme"]))[1]
    assert hbm.mean_ttft < nvme.mean_ttft
    assert hbm.storage_usd > nvme.storage_usd


def test_helpers() -> None:
    arrivals = poisson_arrivals(1 / 60, 3600 * 24, random.Random(0))
    assert arrivals == sorted(arrivals) and 1000 < len(arrivals) < 1900
    assert percentile([1, 2, 3, 4, 5], 50) == 3 and percentile([], 95) == 0


def test_cli_report_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["report", "--corpus-tokens", "50000", "--queries-per-day", "100", "--days", "7"]) == 0
    out = capsys.readouterr().out
    assert "KV cache size" in out and "Simulated 7 days" in out and "break-even" in out
