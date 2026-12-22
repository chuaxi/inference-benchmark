# Inference Benchmark

A CLI with four tests that measure how an OpenAI-compatible chat endpoint responds to one request, repeated sequential requests, a streamed request, or concurrent requests. Use the streaming test to see how quickly text starts arriving and the concurrency test to see how many output tokens the server delivers across all clients.

## Quick start

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/), and a running Chat Completions server such as vLLM. The CLI runs on the client machine. The GPU can be on a remote host.

From the repository root, build the virtual environment and install the CLI, then check the endpoint.

```bash
make build
.venv/bin/bench --help
curl -fsS http://localhost:8000/v1/models
```

`make build` creates `.venv` using the locked dependencies from `uv.lock` and installs the package in editable mode. Either activate the environment (`source .venv/bin/activate`) or call `.venv/bin/bench` directly. Use `make clean` to remove the environment.

Look for `Qwen2.5-7B-Instruct` in the returned model IDs. If the server runs remotely, make sure your SSH tunnel forwards local port 8000 to port 8000 on the server.

Run one request to check the model response and token counts.

```bash
uv run bench single
```

Run `uv run bench --help` or `uv run bench <test> --help` to see all options.

## Run the benchmarks

Select the test with a subcommand. Each command prints its results to the terminal.

| Subcommand | Workload | Reported results |
| --- | --- | --- |
| `single` | One request | Response text, input and output tokens, end-to-end latency |
| `loop` | Five requests, one at a time by default | Latency, output tokens and tokens/s for each request |
| `streaming` | One streamed response | TTFT, TPOT, end-to-end latency, decode speed and effective speed |
| `concurrency` | Four requests launched together by default | Per-request results, aggregate throughput and estimated cost per million output tokens |

```bash
uv run bench single
uv run bench loop
uv run bench streaming
uv run bench concurrency
```

Test-specific options:

```bash
# Run 10 sequential requests
uv run bench loop --requests 10

# Run 8 concurrent requests with a custom hourly GPU price
uv run bench concurrency --concurrency 8 --price-per-hour 0.80
```

All tests share these options, which can be placed after the subcommand:

| Option | Default | Description |
| --- | --- | --- |
| `--base-url` | `http://localhost:8000/v1` | OpenAI-compatible API base URL |
| `--api-key` | `$OPENAI_API_KEY` or `EMPTY` | API key sent to the endpoint |
| `--model` | `Qwen2.5-7B-Instruct` | Model ID |
| `--prompt` | `Explain how GPU inference works in detail.` | User prompt |
| `--max-tokens` | `256` | Maximum output tokens |
| `--temperature` | `0` | Sampling temperature |

For example:

```bash
uv run bench streaming \
  --base-url http://localhost:8000/v1 \
  --model Qwen2.5-7B-Instruct \
  --prompt "Explain how GPU inference works in detail." \
  --max-tokens 256 \
  --temperature 0
```

The original modules can still be executed directly, for example `uv run python -m inference_benchmark.single_request`, and accept the same options.

## Read the results

**How long does a user wait?** Time to first token (TTFT) measures the delay until the client receives the first nonempty text chunk. End-to-end latency covers the entire request, including network time and any server queueing.

**How fast does the response arrive?** The streaming test estimates time per output token (TPOT) by dividing the time between the first and last text chunks by the output token count minus one. Decode speed is the reciprocal of TPOT in seconds. Effective speed divides all output tokens by end-to-end latency, so it includes the initial wait.

The streaming endpoint must support `stream_options={"include_usage": True}` and report completion tokens. The estimate requires at least two output tokens and two text chunks arriving at distinct times. A chunk can contain multiple tokens.

**How much work does the server handle?** The concurrency test divides total output tokens by the elapsed time for the whole batch. For example, four requests returning 256 tokens each in 7.52 seconds deliver about **136 tokens/s combined**, even though each user sees roughly **34 tokens/s**.

## Estimate GPU rental cost

The concurrency test assumes **$0.60 per GPU-hour** by default. Change it with `--price-per-hour` to match your hourly rental rate before comparing deployments.

```text
USD per million output tokens = hourly USD × 1,000,000 / (aggregate output tokens/s × 3,600)
```

At 136 tokens/s, the estimate is about $1.23 per million output tokens. This assumes the measured throughput continues for the entire paid hour. Idle time, storage and other infrastructure costs are excluded.

## Compare runs

All four tests use the default prompt “Explain how GPU inference works in detail.” They set `temperature=0`, cap output at 256 tokens and disable SDK retries by default. Responses can finish earlier. Endpoint, model ID and request settings can be overridden with the shared CLI options. The default API key `EMPTY` is a placeholder for a local server. For authenticated endpoints, read credentials from an environment variable and keep them out of Git.

For a steady-state comparison, warm up the server first, then repeat each test with the same prompt, output limit and concurrency. Record the GPU, model precision, server version and prefix caching settings. Repeating the same prompt can benefit from caching. A single batch of four requests measures one load level and does not establish maximum server capacity.
