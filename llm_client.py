"""One sequential Gemini session per question, method and condition."""
import os
import time
from collections.abc import Iterable
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

FINAL_INSTRUCTION = "Return only the concise factual answer, without explanation or citations."


class RunError(RuntimeError):
    """Stop the run and return run.result()."""


class BudgetExhausted(RunError):
    """An intermediate refusal still permits a smaller final request."""


class GeminiRun:
    def __init__(self, token_budget: int = 8000, *, model: str | None = None,
                 max_output_tokens: int = 512, final_reserve: int = 1024,
                 client: genai.Client | None = None):
        self.started = time.perf_counter()
        if token_budget < 0 or max_output_tokens <= 0 or final_reserve < 0:
            raise ValueError("Invalid token limits")
        load_dotenv(Path(__file__).with_name(".env"))
        self.model = model or os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
        self.budget = token_budget
        self.max_output = max_output_tokens
        self.reserve = final_reserve
        self.client = client
        self.calls: list[dict] = []
        self.accessed: dict[str, None] = {}
        self.used = 0
        self.unknown = False
        self.error_type: str | None = None
        self.error: str | None = None
        self.count_requests = 0

    @property
    def remaining(self) -> int:
        return 0 if self.unknown else max(0, self.budget - self.used)

    def _fail(self, kind: str, message: str) -> None:
        self.error_type, self.error = kind, message
        if kind == "budget":
            raise BudgetExhausted(message)
        raise RunError(message)

    def _models(self):
        if self.client is None:
            key = os.getenv("GEMINI_API_KEY", "").strip()
            if not key:
                self._fail("configuration", "Set GEMINI_API_KEY in .env")
            # Retry explicitly so SDK retries cannot hide generation attempts.
            options = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=1))
            self.client = genai.Client(api_key=key, vertexai=False, http_options=options)
        return self.client.models

    def generate(self, prompt: str, *, passage_ids: Iterable[str], final: bool = False) -> str:
        """Pass IDs of all excerpts in this prompt. Only the root answer is final."""
        if self.error_type:
            if self.error_type == "budget" and final and self.used < self.budget:
                self.error_type = self.error = None
            else:
                self._fail(self.error_type, self.error)
        available = self.remaining - (0 if final else self.reserve)
        if available <= 0:
            self._fail("budget", "No allowance for this call")
        if final:
            prompt += "\n\n" + FINAL_INSTRUCTION
        ids = list(dict.fromkeys(passage_ids))
        request = {"model": self.model, "contents": prompt}
        try:
            models = self._models()
            for attempt in range(3):
                self.count_requests += 1
                try:
                    estimate = models.count_tokens(**request).total_tokens
                    break
                except errors.APIError as exc:
                    if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        except RunError:
            raise
        except Exception as exc:
            self._fail("api", f"count_tokens: {type(exc).__name__} {getattr(exc, 'code', '')}")
        if estimate is None or estimate < 0:
            self._fail("usage", "Missing input count")
        limit = min(self.max_output, available - estimate)
        if limit <= 0:
            self._fail("budget", "Prompt leaves no output allowance")
        config = types.GenerateContentConfig(
            max_output_tokens=limit, candidate_count=1, temperature=1.0,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
        )
        for attempt in range(3):
            call = {"estimated_input": estimate, "max_output_tokens": limit,
                    "final": final, "passage_ids": ids, "total_tokens": None}
            self.calls.append(call)
            try:
                response = models.generate_content(**request, config=config)
                break
            except Exception as exc:
                code = getattr(exc, "code", None)
                call["error"] = type(exc).__name__
                call["code"] = code
                # Retry only explicit rate-limit rejections, never ambiguous timeouts.
                if isinstance(exc, errors.APIError) and code == 429:
                    call["total_tokens"] = 0
                    if attempt < 2:
                        time.sleep(2 ** attempt)
                        continue
                else:
                    self.unknown = True
                self._fail("api", f"generate_content: {type(exc).__name__} {code}")

        self.accessed.update(dict.fromkeys(ids))
        usage = response.usage_metadata
        call.update(
            model_version=response.model_version,
            input_tokens=getattr(usage, "prompt_token_count", None),
            output_tokens=getattr(usage, "candidates_token_count", None),
            thinking_tokens=getattr(usage, "thoughts_token_count", None),
            total_tokens=getattr(usage, "total_token_count", None),
        )
        total = call["total_tokens"]
        if total is None or total <= 0:
            self.unknown = True
            self._fail("usage", "Missing or invalid provider total")
        self.used += total
        if self.used > self.budget:
            self._fail("budget", "Provider usage exceeded the run budget")
        text = (response.text or "").strip()
        if not text:
            self._fail("empty_response", "No answer text returned")
        return text

    def result(self, answer: str = "") -> dict:
        """Snapshot metrics after the method finishes, including any failed attempt."""
        kind = self.error_type or (None if answer.strip() else "missing_answer")
        status = "budget_exhausted" if kind == "budget" else ("error" if kind else "ok")
        return {
            "answer": answer.strip(), "status": status, "error_type": kind, "error": self.error,
            "model": self.model, "thinking_level": "minimal", "temperature": 1.0,
            "token_budget": self.budget, "max_output_tokens": self.max_output,
            "final_reserve": self.reserve, "total_tokens": None if self.unknown else self.used,
            "known_tokens": self.used, "overrun_tokens": max(0, self.used - self.budget),
            "accessed_passages": list(self.accessed), "num_calls": len(self.calls),
            "count_requests": self.count_requests, "calls": self.calls.copy(),
            "latency": time.perf_counter() - self.started,
        }
