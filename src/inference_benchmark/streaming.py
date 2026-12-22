from openai import OpenAI
import time

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    max_retries=0,
)

start_time = time.perf_counter()

stream = client.chat.completions.create(
    model="Qwen2.5-7B-Instruct",
    messages=[
        {
            "role": "user",
            "content": "Explain how GPU inference works in detail."
        }
    ],
    temperature=0,
    max_tokens=256,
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

if first_token_time is None or not output_tokens or output_tokens < 2:
    raise ValueError("Insufficient output to calculate metrics")

if last_token_time == first_token_time:
    raise ValueError("Only one text chunk received; cannot estimate TPOT")

ttft = first_token_time - start_time
e2e = end_time - start_time
tpot = (last_token_time - first_token_time) / (output_tokens - 1)

print(f"Output tokens: {output_tokens}")
print(f"TTFT: {ttft * 1000:.2f} ms")
print(f"TPOT: {tpot * 1000:.2f} ms")
print(f"E2E latency: {e2e:.3f} s")
print(f"Decode speed: {1 / tpot:.2f} tokens/s")
print(f"Effective speed: {output_tokens / e2e:.2f} tokens/s")