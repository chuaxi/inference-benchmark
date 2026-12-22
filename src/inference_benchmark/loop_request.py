from dataclasses import dataclass
import sys
import time

from openai import OpenAI

from .config import BenchmarkConfig


@dataclass(frozen=True, slots=True)
class LoopResult:
    latency: float
    output_tokens: int
    tokens_per_second: float


def run(
    config: BenchmarkConfig | None = None,
    requests: int = 5,
) -> list[LoopResult]:
    if requests < 1:
        raise ValueError("requests must be at least 1")

    config = config or BenchmarkConfig()
    client = OpenAI(
        base_url=config.base_url,
        api_key=config.api_key,
        max_retries=0,
    )
    results: list[LoopResult] = []

    try:
        for i in range(requests):
            start_time = time.perf_counter()

            response = client.chat.completions.create(
                model=config.model,
                messages=config.messages(),
                temperature=config.temperature,
                max_tokens=config.max_tokens,
            )

            latency = time.perf_counter() - start_time
            output_tokens = response.usage.completion_tokens
            tps = output_tokens / latency

            print(
                f"Request {i + 1}: "
                f"{latency:.3f}s | "
                f"{output_tokens} tokens | "
                f"{tps:.2f} tokens/s"
            )
            results.append(
                LoopResult(
                    latency=latency,
                    output_tokens=output_tokens,
                    tokens_per_second=tps,
                )
            )
    finally:
        client.close()

    return results


if __name__ == "__main__":
    from .cli import main

    main(["loop", *sys.argv[1:]])
