from dataclasses import dataclass

DEFAULT_BASE_URL = "http://localhost:8000/v1"
DEFAULT_API_KEY = "EMPTY"
DEFAULT_MODEL = "Qwen2.5-7B-Instruct"
DEFAULT_PROMPT = "Explain how GPU inference works in detail."
DEFAULT_MAX_TOKENS = 256
DEFAULT_TEMPERATURE = 0.0


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    base_url: str = DEFAULT_BASE_URL
    api_key: str = DEFAULT_API_KEY
    model: str = DEFAULT_MODEL
    prompt: str = DEFAULT_PROMPT
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "user", "content": self.prompt}]
