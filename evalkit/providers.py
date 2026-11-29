import os
import time
from dataclasses import dataclass


@dataclass
class Completion:
    text: str
    latency_s: float
    input_tokens: int
    output_tokens: int


class MockProvider:
    """Offline provider for tests: answers from a dict keyed by question."""

    def __init__(self, answers=None, default="I don't know"):
        self.name = "mock"
        self.answers = answers or {}
        self.default = default

    def complete(self, prompt: str) -> Completion:
        start = time.perf_counter()
        text = self.default
        for question, answer in self.answers.items():
            if question in prompt:
                text = answer
                break
        return Completion(
            text, time.perf_counter() - start, len(prompt.split()), len(text.split())
        )


class GeminiProvider:
    def __init__(self, model="gemini-2.5-flash", api_key=None):
        from google import genai
        from google.genai import types

        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is missing.")
        self.name = f"gemini:{model}"
        self.model = model
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=60_000))

    def complete(self, prompt: str) -> Completion:
        start = time.perf_counter()
        response = self.client.models.generate_content(
            model=self.model, contents=prompt
        )
        latency = time.perf_counter() - start
        usage = response.usage_metadata
        tokens_in = (getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
        tokens_out = 0
        if usage:
            tokens_out = (getattr(usage, "candidates_token_count", 0) or 0) + (
                getattr(usage, "thoughts_token_count", 0) or 0
            )
        return Completion(response.text or "", latency, tokens_in, tokens_out)