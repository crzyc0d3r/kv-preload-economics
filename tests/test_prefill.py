"""Prefill estimates: monotonic, superlinear, faster on faster GPUs."""
from __future__ import annotations

import pytest

from preload.kvsize import MODELS
from preload.prefill_cost import GPUS, attention_share, prefill_flops, prefill_seconds


def test_time_grows_superlinearly_with_tokens() -> None:
    spec, gpu = MODELS["llama3-70b"], GPUS["h100"]
    t4k = prefill_seconds(spec, 4096, gpu)
    t128k = prefill_seconds(spec, 131_072, gpu)
    assert t128k > 32 * t4k  # 32x the tokens, more than 32x the time (attention term)
    times = [prefill_seconds(spec, t, gpu) for t in (1024, 4096, 16384, 65536, 131_072)]
    assert times == sorted(times)


def test_faster_gpu_and_more_gpus_reduce_time() -> None:
    spec = MODELS["llama3-8b"]
    assert prefill_seconds(spec, 16384, GPUS["h100"]) < prefill_seconds(spec, 16384, GPUS["a100"]) < prefill_seconds(spec, 16384, GPUS["l20"])
    assert prefill_seconds(spec, 16384, GPUS["h100"], num_gpus=4) == pytest.approx(prefill_seconds(spec, 16384, GPUS["h100"]) / 4)


def test_attention_share_increases_with_context() -> None:
    spec = MODELS["llama3-70b"]
    assert attention_share(spec, 4096) < attention_share(spec, 131_072)
    linear, attention = prefill_flops(spec, 1000)
    assert linear == pytest.approx(2 * 70.6e9 * 1000)
    assert attention > 0


def test_continuation_costs_less_than_full_prefill() -> None:
    spec, gpu = MODELS["llama3-70b"], GPUS["h100"]
    assert prefill_seconds(spec, 200, gpu, context=100_000) < prefill_seconds(spec, 100_200, gpu)


def test_efficiency_validation() -> None:
    with pytest.raises(ValueError):
        prefill_seconds(MODELS["llama3-8b"], 100, GPUS["h100"], efficiency=0)
