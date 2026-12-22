from openai import OpenAI
import time

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    max_retries=0,
)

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

end_time = time.perf_counter()

latency = end_time - start_time

print(response.choices[0].message.content)

print(f"Input tokens: {response.usage.prompt_tokens}")
print(f"Output tokens: {response.usage.completion_tokens}")
print(f"End-to-end latency: {latency:.3f} seconds")