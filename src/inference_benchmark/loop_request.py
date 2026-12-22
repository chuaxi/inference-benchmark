from openai import OpenAI
import time


client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    max_retries=0,
)

for i in range(5):
    start_time = time.perf_counter()

    response = client.chat.completions.create(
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
    tps = output_tokens / latency

    print(
        f"Request {i+1}: "
        f"{latency:.3f}s | "
        f"{output_tokens} tokens | "
        f"{tps:.2f} tokens/s"
    )