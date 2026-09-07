"""Prefill time from a FLOPs model.

Processing ``T`` prompt tokens costs roughly ``2 * params * T`` FLOPs for the
dense (linear) layers plus a quadratic attention term. Appending ``T`` new
tokens to an existing context of ``C`` tokens costs::

    linear    = 2 * params * T
    attention = 4 * layers * hidden_dim * (T * C + T^2 / 2)    # causal

Wall time is FLOPs divided by the GPU's dense BF16 peak times an efficiency
factor (model FLOPs utilisation); 0.5 is a realistic prefill MFU. All numbers
are estimates for capacity planning, not benchmarks.
"""
from __future__ import annotations

from dataclasses import dataclass

from .kvsize import DEFAULT_CONTEXTS, MODELS, ModelSpec
from .tables import format_table


@dataclass(frozen=True)
class GPUSpec:
    """Peak numbers plus a placeholder hourly price (override on the CLI)."""

    key: str
    name: str
    tflops_bf16: float  # dense BF16 peak
    hbm_gb: float
    hbm_gbps: float  # memory bandwidth, GB/s
    usd_per_hour: float


GPUS: dict[str, GPUSpec] = {
    "l20": GPUSpec("l20", "L20 (48 GB)", 119.5, 48.0, 864.0, 1.0),
    "a100": GPUSpec("a100", "A100 (80 GB)", 312.0, 80.0, 2039.0, 1.8),
    "h100": GPUSpec("h100", "H100 SXM (80 GB)", 989.0, 80.0, 3350.0, 3.0),
}


def prefill_flops(spec: ModelSpec, tokens: int, context: int = 0) -> tuple[float, float]:
    """``(linear, attention)`` FLOPs to prefill ``tokens`` after ``context``."""
    linear = 2.0 * spec.params_b * 1e9 * tokens
    attention = 4.0 * spec.layers * spec.hidden_dim * (tokens * context + tokens * tokens / 2.0)
    return linear, attention


def prefill_seconds(
    spec: ModelSpec,
    tokens: int,
    gpu: GPUSpec,
    efficiency: float = 0.5,
    num_gpus: int = 1,
    context: int = 0,
) -> float:
    """Estimated wall time of a prefill, assuming ideal scaling over ``num_gpus``."""
    if not 0 < efficiency <= 1:
        raise ValueError("efficiency must be in (0, 1]")
    linear, attention = prefill_flops(spec, tokens, context)
    return (linear + attention) / (gpu.tflops_bf16 * 1e12 * efficiency * num_gpus)


def attention_share(spec: ModelSpec, tokens: int) -> float:
    """Fraction of prefill FLOPs spent in attention at this length."""
    linear, attention = prefill_flops(spec, tokens)
    return attention / (linear + attention)


def prefill_table(
    models: list[ModelSpec] | None = None,
    gpus: list[GPUSpec] | None = None,
    contexts: tuple[int, ...] = DEFAULT_CONTEXTS,
    efficiency: float = 0.5,
    num_gpus: int = 1,
) -> str:
    """Seconds per prefill for every model x GPU x context combination."""
    rows = []
    for spec in models or list(MODELS.values()):
        for gpu in gpus or list(GPUS.values()):
            rows.append(
                [spec.name, gpu.name]
                + [prefill_seconds(spec, t, gpu, efficiency, num_gpus) for t in contexts]
                + [f"{attention_share(spec, contexts[-1]):.0%}"]
            )
    headers = ["model", "gpu"] + [f"{t // 1024}K (s)" for t in contexts] + [f"attn share @{contexts[-1] // 1024}K"]
    suffix = f", {num_gpus} GPU(s)" if num_gpus > 1 else ""
    return format_table(headers, rows, title=f"Prefill time estimate (MFU {efficiency:.0%}{suffix})")
