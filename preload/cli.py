"""Command-line interface: ``kv``, ``prefill``, ``breakeven``, ``simulate``, ``report``."""
from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Sequence

from .economics import PROVIDERS, TIERS, check_corpus, provider_table, self_hosted_table
from .kvsize import DEFAULT_CONTEXTS, MODELS, kv_table
from .prefill_cost import GPUS, prefill_seconds, prefill_table
from .simulate import SimConfig, run, simulation_table


def _config(args: argparse.Namespace) -> SimConfig:
    """Translate CLI flags into a :class:`SimConfig`."""
    gpu = GPUS[args.gpu]
    if args.gpu_usd_per_hour is not None:
        gpu = replace(gpu, usd_per_hour=args.gpu_usd_per_hour)
    return SimConfig(
        model=MODELS[args.model],
        gpu=gpu,
        tier=TIERS[args.tier],
        provider=PROVIDERS[args.provider],
        corpus_tokens=args.corpus_tokens,
        queries_per_day=args.queries_per_day,
        days=args.days,
        query_tokens=args.query_tokens,
        output_tokens=args.output_tokens,
        rag_chunks=args.rag_chunks,
        chunk_tokens=args.chunk_tokens,
        efficiency=args.efficiency,
        num_gpus=args.num_gpus,
        provider_gpus=args.provider_gpus,
        decode_batch=args.decode_batch,
        advertised_context=args.advertised_context,
        profile=args.profile,
        seed=args.seed,
    )


def cmd_kv(args: argparse.Namespace) -> int:
    print(kv_table(contexts=tuple(args.contexts)))
    return 0


def cmd_prefill(args: argparse.Namespace) -> int:
    print(prefill_table(contexts=tuple(args.contexts), efficiency=args.efficiency, num_gpus=args.num_gpus))
    return 0


def cmd_breakeven(args: argparse.Namespace) -> int:
    cfg = _config(args)
    seconds = prefill_seconds(cfg.model, cfg.corpus_tokens, cfg.gpu, cfg.efficiency, cfg.num_gpus)
    print(self_hosted_table(cfg.cache_gb, seconds, cfg.gpu))
    print()
    print(provider_table(cfg.corpus_tokens))
    print()
    print(check_corpus(cfg.corpus_tokens, cfg.advertised_context, cfg.profile).message)
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    cfg = _config(args)
    print(simulation_table(cfg, run(cfg)))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """All tables in one go."""
    cmd_kv(args)
    print()
    cmd_prefill(args)
    print()
    cmd_breakeven(args)
    print()
    cmd_simulate(args)
    return 0


def _add_scenario_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--corpus-tokens", type=int, default=100_000, help="tokens in the preloaded corpus")
    parser.add_argument("--queries-per-day", type=float, default=200.0)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--model", choices=sorted(MODELS), default="llama3-70b")
    parser.add_argument("--gpu", choices=sorted(GPUS), default="h100")
    parser.add_argument("--gpu-usd-per-hour", type=float, default=None, help="override the preset price")
    parser.add_argument("--num-gpus", type=int, default=1, help="GPUs used per self-hosted request")
    parser.add_argument("--provider-gpus", type=int, default=8, help="GPUs assumed behind a provider request (latency only)")
    parser.add_argument("--tier", choices=sorted(TIERS), default="nvme", help="where the KV cache lives")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="explicit-5m")
    parser.add_argument("--query-tokens", type=int, default=200)
    parser.add_argument("--output-tokens", type=int, default=300)
    parser.add_argument("--rag-chunks", type=int, default=8)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--efficiency", type=float, default=0.5, help="prefill FLOPs utilisation (0-1]")
    parser.add_argument("--decode-batch", type=int, default=8, help="concurrent sequences sharing weight reads")
    parser.add_argument("--advertised-context", type=int, default=131072)
    parser.add_argument("--profile", choices=("lookup", "summarization", "reasoning"), default="reasoning")
    parser.add_argument("--seed", type=int, default=0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="preload", description="Economics of preloading knowledge into a model's KV cache.")
    sub = parser.add_subparsers(dest="command", required=True)

    kv = sub.add_parser("kv", help="KV cache size per token and per context length")
    kv.add_argument("--contexts", type=int, nargs="+", default=list(DEFAULT_CONTEXTS))
    kv.set_defaults(func=cmd_kv)

    prefill = sub.add_parser("prefill", help="prefill time estimates per GPU")
    prefill.add_argument("--contexts", type=int, nargs="+", default=list(DEFAULT_CONTEXTS))
    prefill.add_argument("--efficiency", type=float, default=0.5)
    prefill.add_argument("--num-gpus", type=int, default=1)
    prefill.set_defaults(func=cmd_prefill)

    for name, func, help_text in (
        ("breakeven", cmd_breakeven, "storage tier and provider break-even tables"),
        ("simulate", cmd_simulate, "simulate a month of queries under three strategies"),
        ("report", cmd_report, "print every table"),
    ):
        command = sub.add_parser(name, help=help_text)
        _add_scenario_flags(command)
        command.add_argument("--contexts", type=int, nargs="+", default=list(DEFAULT_CONTEXTS))
        command.set_defaults(func=func)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point used by ``python -m preload``."""
    args = build_parser().parse_args(argv)
    return int(args.func(args))
