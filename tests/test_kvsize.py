"""Known KV-cache sizes and ordering between architectures."""
from __future__ import annotations

from preload.kvsize import GIB, MODELS, kv_bytes, kv_gib


def test_llama3_8b_is_128_kib_per_token() -> None:
    assert MODELS["llama3-8b"].kv_bytes_per_token == 131_072


def test_70b_at_128k_is_tens_of_gb() -> None:
    size = kv_gib(MODELS["llama3-70b"], 131_072)
    assert size == 40.0
    assert 20 <= size <= 80


def test_architectures_are_ordered_mla_lt_gqa_lt_mha() -> None:
    per_token = {key: spec.kv_bytes_per_token for key, spec in MODELS.items()}
    assert per_token["deepseek-mla"] < per_token["llama3-8b"] < per_token["mha-7b"]
    assert per_token["llama3-8b"] < per_token["llama3-70b"]


def test_size_is_linear_in_tokens() -> None:
    spec = MODELS["llama3-8b"]
    assert kv_bytes(spec, 2000) == 2 * kv_bytes(spec, 1000)
    assert kv_bytes(spec, 0) == 0
    assert kv_bytes(spec, 8 * 1024) == spec.kv_bytes_per_token * 8 * 1024 and kv_gib(spec, 8192) * GIB == kv_bytes(spec, 8192)
