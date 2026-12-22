from dataclasses import dataclass
import sys
import time

from openai import OpenAI

from .config import BenchmarkConfig


@dataclass(frozen=True, slots=True)
class SingleResult:
    content: str
    input_tokens: int
    output_tokens: int
    latency: float


def run(config: BenchmarkConfig | None = None) -> SingleResult:
    config = config or BenchmarkConfig()
    client = OpenAI(
        base_url=config.base_url,
        api_key=config.api_key,
        max_retries=0,
    )

    try:
        start_time = time.perf_counter()

        response = client.chat.completions.create(
            model=config.model,
            messages=config.messages(),
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

        latency = time.perf_counter() - start_time
    finally:
        client.close()

    content = response.choices[0].message.content or ""
    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens

    print(content)
    print(f"Input tokens: {input_tokens}")
    print(f"Output tokens: {output_tokens}")
    print(f"End-to-end latency: {latency:.3f} seconds")

    return SingleResult(
        content=content,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency=latency,
    )


if __name__ == "__main__":
    from .cli import main

    main(["single", *sys.argv[1:]])
