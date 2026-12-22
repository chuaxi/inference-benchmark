# Inference Benchmark

Four Python scripts measure how an OpenAI-compatible chat endpoint responds to one request, five sequential requests, or four concurrent requests. Use the streaming test to see how quickly text starts arriving and the concurrency test to see how many output tokens the server delivers across all clients.

## Quick start

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/), and a running Chat Completions server such as vLLM. The scripts run on the client machine. The GPU can be on a remote host.

From the repository root, install the locked dependencies and check the endpoint.

```bash
uv sync --locked
curl -fsS http://localhost:8000/v1/models
```

Look for `Qwen2.5-7B-Instruct` in the returned model IDs. If the server runs remotely, make sure your SSH tunnel forwards local port 8000 to port 8000 on the server.

Run one request to check the model response and token counts.

```bash
uv run python -m inference_benchmark.single_request
```

## Run the benchmarks

Each command prints its results to the terminal. Run the modules directly. The `bench` entry point currently prints a greeting.

| Module | Workload | Reported results |
| --- | --- | --- |
| [single_request](src/inference_benchmark/single_request.py) | One request | Response text, input and output tokens, end-to-end latency |
| [loop_request](src/inference_benchmark/loop_request.py) | Five requests, one at a time | Latency, output tokens and tokens/s for each request |
| [streaming](src/inference_benchmark/streaming.py) | One streamed response | TTFT, TPOT, end-to-end latency, decode speed and effective speed |
| [concurrency](src/inference_benchmark/concurrency.py) | Four requests launched together | Per-request results, aggregate throughput and estimated cost per million output tokens |

```bash
uv run python -m inference_benchmark.loop_request
uv run python -m inference_benchmark.streaming
uv run python -m inference_benchmark.concurrency
```

## Read the results

**How long does a user wait?** Time to first token (TTFT) measures the delay until the client receives the first nonempty text chunk. End-to-end latency covers the entire request, including network time and any server queueing.

**How fast does the response arrive?** The streaming script estimates time per output token (TPOT) by dividing the time between the first and last text chunks by the output token count minus one. Decode speed is the reciprocal of TPOT in seconds. Effective speed divides all output tokens by end-to-end latency, so it includes the initial wait.

The streaming endpoint must support `stream_options={"include_usage": True}` and report completion tokens. The estimate requires at least two output tokens and two text chunks arriving at distinct times. A chunk can contain multiple tokens.

**How much work does the server handle?** The concurrency script divides total output tokens by the elapsed time for the whole batch. For example, four requests returning 256 tokens each in 7.52 seconds deliver about **136 tokens/s combined**, even though each user sees roughly **34 tokens/s**.

## Estimate GPU rental cost

[concurrency.py](src/inference_benchmark/concurrency.py) assumes **$0.60 per GPU-hour**. Replace `0.60` with your hourly rental rate before comparing deployments.

```text
USD per million output tokens = hourly USD × 1,000,000 / (aggregate output tokens/s × 3,600)
```

At 136 tokens/s, the estimate is about $1.23 per million output tokens. This assumes the measured throughput continues for the entire paid hour. Idle time, storage and other infrastructure costs are excluded.

## Compare runs

All four scripts use the prompt “Explain how GPU inference works in detail.” They set `temperature=0`, cap output at 256 tokens and disable SDK retries. Responses can finish earlier. The endpoint, model ID and request settings are defined in each script. The default API key `EMPTY` is a placeholder for a local server. For authenticated endpoints, read credentials from an environment variable and keep them out of Git.

For a steady-state comparison, warm up the server first, then repeat each test with the same prompt, output limit and concurrency. Record the GPU, model precision, server version and prefix caching settings. Repeating the same prompt can benefit from caching. A single batch of four requests measures one load level and does not establish maximum server capacity.
