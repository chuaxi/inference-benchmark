import argparse
import os
from collections.abc import Sequence

from . import concurrency as concurrency_benchmark
from . import loop_request as loop_benchmark
from . import single_request as single_benchmark
from . import streaming as streaming_benchmark
from .config import (
    BenchmarkConfig,
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_PROMPT,
    DEFAULT_TEMPERATURE,
)


def positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer: {value!r}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def non_negative_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid number: {value!r}") from exc
    if number < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench",
        description=(
            "Benchmark an OpenAI-compatible chat completions endpoint. "
            "Choose a test with one of the subcommands."
        ),
    )

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"API base URL (default: {DEFAULT_BASE_URL})",
    )
    common.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", DEFAULT_API_KEY),
        help="API key (default: $OPENAI_API_KEY or EMPTY)",
    )
    common.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"model ID (default: {DEFAULT_MODEL})",
    )
    common.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help=f"user prompt (default: {DEFAULT_PROMPT!r})",
    )
    common.add_argument(
        "--max-tokens",
        type=positive_int,
        default=DEFAULT_MAX_TOKENS,
        help=f"maximum output tokens (default: {DEFAULT_MAX_TOKENS})",
    )
    common.add_argument(
        "--temperature",
        type=non_negative_float,
        default=DEFAULT_TEMPERATURE,
        help=f"sampling temperature (default: {DEFAULT_TEMPERATURE})",
    )

    subparsers = parser.add_subparsers(dest="test", required=True)

    subparsers.add_parser(
        "single",
        parents=[common],
        help="run one non-streaming request and report latency",
    )

    loop_parser = subparsers.add_parser(
        "loop",
        parents=[common],
        help="run several non-streaming requests sequentially",
    )
    loop_parser.add_argument(
        "--requests",
        type=positive_int,
        default=5,
        help="number of sequential requests (default: 5)",
    )

    subparsers.add_parser(
        "streaming",
        parents=[common],
        help="run one streamed request and report TTFT, TPOT and speed",
    )

    concurrency_parser = subparsers.add_parser(
        "concurrency",
        parents=[common],
        help="run concurrent requests and report aggregate throughput and cost",
    )
    concurrency_parser.add_argument(
        "--concurrency",
        type=positive_int,
        default=4,
        help="number of concurrent requests (default: 4)",
    )
    concurrency_parser.add_argument(
        "--price-per-hour",
        type=non_negative_float,
        default=0.60,
        help="GPU rental price in USD per hour (default: 0.60)",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = BenchmarkConfig(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )

    try:
        if args.test == "single":
            single_benchmark.run(config)
        elif args.test == "loop":
            loop_benchmark.run(config, requests=args.requests)
        elif args.test == "streaming":
            streaming_benchmark.run(config)
        elif args.test == "concurrency":
            concurrency_benchmark.run(
                config,
                concurrency=args.concurrency,
                price_per_hour=args.price_per_hour,
            )
    except ValueError as exc:
        parser.exit(1, f"bench: error: {exc}\n")
