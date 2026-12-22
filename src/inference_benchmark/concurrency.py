import asyncio
from dataclasses import dataclass
import sys
import time

from openai import AsyncOpenAI

from .config import BenchmarkConfig


@dataclass(frozen=True, slots=True)
class ConcurrencyResult:
    concurrency: int
    total_tokens: int
    total_time: float
    throughput: float
    cost_per_million: float


async def _send_request(
    client: AsyncOpenAI,
    config: BenchmarkConfig,
    request_id: int,
) -> int:
    start_time = time.perf_counter()

    response = await client.chat.completions.create(
        model=config.model,
        messages=config.messages(),
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )

    latency = time.perf_counter() - start_time

    output_tokens = response.usage.completion_tokens

    print(
        f"Request {request_id}: "
        f"{latency:.3f}s | "
        f"{output_tokens} tokens | "
        f"{output_tokens / latency:.2f} tokens/s"
    )

    return output_tokens


async def _run_async(
    config: BenchmarkConfig,
    concurrency: int,
    price_per_hour: float,
) -> ConcurrencyResult:
    client = AsyncOpenAI(
        base_url=config.base_url,
        api_key=config.api_key,
        max_retries=0,
    )

    try:
        tasks = [
            _send_request(client, config, i)
            for i in range(1, concurrency + 1)
        ]

        start_time = time.perf_counter()

        results = await asyncio.gather(*tasks)

        total_time = time.perf_counter() - start_time
    finally:
        await client.close()

    total_tokens = sum(results)

    throughput = total_tokens / total_time

    cost_per_million = (
        price_per_hour * 1_000_000 / (throughput * 3600)
    )

    print()
    print(f"Concurrency: {concurrency}")
    print(f"Total tokens: {total_tokens}")
    print(f"Total time: {total_time:.3f}s")
    print(f"Throughput: {throughput:.2f} tokens/s")
    print(f"Cost per million: ${cost_per_million:.4f}")

    return ConcurrencyResult(
        concurrency=concurrency,
        total_tokens=total_tokens,
        total_time=total_time,
        throughput=throughput,
        cost_per_million=cost_per_million,
    )


def run(
    config: BenchmarkConfig | None = None,
    concurrency: int = 4,
    price_per_hour: float = 0.60,
) -> ConcurrencyResult:
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if price_per_hour < 0:
        raise ValueError("price_per_hour must not be negative")

    config = config or BenchmarkConfig()
    return asyncio.run(_run_async(config, concurrency, price_per_hour))


if __name__ == "__main__":
    from .cli import main

    main(["concurrency", *sys.argv[1:]])
