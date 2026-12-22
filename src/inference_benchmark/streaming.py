from dataclasses import dataclass
import sys
import time

from openai import OpenAI

from .config import BenchmarkConfig


@dataclass(frozen=True, slots=True)
class StreamingResult:
    output_tokens: int
    ttft: float
    tpot: float
    e2e_latency: float
    decode_speed: float
    effective_speed: float


def run(config: BenchmarkConfig | None = None) -> StreamingResult:
    config = config or BenchmarkConfig()
    client = OpenAI(
        base_url=config.base_url,
        api_key=config.api_key,
        max_retries=0,
    )

    try:
        start_time = time.perf_counter()

        stream = client.chat.completions.create(
            model=config.model,
            messages=config.messages(),
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )

        first_token_time = None
        last_token_time = None
        output_tokens = None

        for chunk in stream:
            now = time.perf_counter()

            if chunk.usage:
                output_tokens = chunk.usage.completion_tokens

            if not chunk.choices:
                continue

            content = chunk.choices[0].delta.content

            if content:
                if first_token_time is None:
                    first_token_time = now

                last_token_time = now

        end_time = time.perf_counter()
    finally:
        client.close()

    if first_token_time is None or not output_tokens or output_tokens < 2:
        raise ValueError("Insufficient output to calculate metrics")

    if last_token_time == first_token_time:
        raise ValueError("Only one text chunk received; cannot estimate TPOT")

    ttft = first_token_time - start_time
    e2e = end_time - start_time
    tpot = (last_token_time - first_token_time) / (output_tokens - 1)
    decode_speed = 1 / tpot
    effective_speed = output_tokens / e2e

    print(f"Output tokens: {output_tokens}")
    print(f"TTFT: {ttft * 1000:.2f} ms")
    print(f"TPOT: {tpot * 1000:.2f} ms")
    print(f"E2E latency: {e2e:.3f} s")
    print(f"Decode speed: {decode_speed:.2f} tokens/s")
    print(f"Effective speed: {effective_speed:.2f} tokens/s")

    return StreamingResult(
        output_tokens=output_tokens,
        ttft=ttft,
        tpot=tpot,
        e2e_latency=e2e,
        decode_speed=decode_speed,
        effective_speed=effective_speed,
    )


if __name__ == "__main__":
    from .cli import main

    main(["streaming", *sys.argv[1:]])
