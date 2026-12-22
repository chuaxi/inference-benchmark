from openai import AsyncOpenAI
import asyncio
import time

client = AsyncOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    max_retries=0,
)


async def send_request(request_id):

    start_time = time.perf_counter()

    response = await client.chat.completions.create(
        model="Qwen2.5-7B-Instruct",
        messages=[
            {
                "role": "user",
                "content": "Explain how GPU inference works in detail."
            }
        ],
        temperature=0,
        max_tokens=256,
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


async def main():

    concurrency = 4

    tasks = [
        send_request(i)
        for i in range(1, concurrency + 1)
    ]

    start_time = time.perf_counter()

    results = await asyncio.gather(*tasks)

    total_time = time.perf_counter() - start_time

    total_tokens = sum(results)

    throughput = total_tokens / total_time

    cost_per_million = (
        0.60 * 1_000_000 / (throughput * 3600)
    )

    print()
    print(f"Concurrency: {concurrency}")
    print(f"Total tokens: {total_tokens}")
    print(f"Total time: {total_time:.3f}s")
    print(f"Throughput: {throughput:.2f} tokens/s")
    print(f"Cost per million: ${cost_per_million:.4f}")

    await client.close()


asyncio.run(main())