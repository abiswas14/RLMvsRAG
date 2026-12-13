"""Route rlms 0.1.4 calls through GeminiRun instead of native provider clients."""
import asyncio
from collections.abc import Callable, Iterable
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from importlib.metadata import version
import json
import threading
import time
from typing import Any

from llm_client import GeminiRun, RunError
from methods.rlm_tracking import PassageTracker, TRACKING_INSTRUCTIONS
from rlm import RLM
from rlm.clients.base_lm import BaseLM
from rlm.core.lm_handler import LMHandler
from rlm.core.types import ModelUsageSummary, RLMChatCompletion, UsageSummary
from rlm.utils.prompts import format_rlm_query

SDK_VERSION = "0.1.4"
Prompt = str | dict[str, Any] | list[Any]


def serialize_prompt(prompt: Prompt) -> str:
    """Serialize text or JSON-compatible prompts without dropping fields or truncating content."""
    if isinstance(prompt, str):
        return prompt
    if not isinstance(prompt, (dict, list)):
        raise TypeError("Expected text or a JSON message object/list")

    def validate(value):
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise TypeError("JSON prompt keys must be strings")
            for item in value.values():
                validate(item)
        elif isinstance(value, list):
            for item in value:
                validate(item)
        elif value is not None and not isinstance(value, (str, bool, int, float)):
            raise TypeError("Prompt contains a non-JSON value")

    validate(prompt)
    return json.dumps(prompt, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _usage(calls: list[dict]) -> ModelUsageSummary:
    # SDK summaries are diagnostic; run.result() owns authoritative usage.
    return ModelUsageSummary(
        total_calls=len(calls),
        total_input_tokens=sum(c.get("input_tokens") or 0 for c in calls),
        total_output_tokens=sum((c.get("output_tokens") or 0) +
                                (c.get("thinking_tokens") or 0) for c in calls),
    )


class SharedRunBackend(BaseLM):
    """Share one GeminiRun across requests, with explicit provenance for each complete prompt."""

    def __init__(self, run: GeminiRun, *, provenance: Callable[[str], Iterable[str]]):
        if version("rlms") != SDK_VERSION:
            raise RuntimeError(f"This bridge requires rlms=={SDK_VERSION}")
        if not callable(provenance):
            raise TypeError("An explicit provenance resolver is required")
        super().__init__(model_name=run.model)
        self.run = run
        self.provenance = provenance
        if isinstance(provenance, PassageTracker):
            provenance.bind(self)
        self._lock = threading.RLock()
        self._failure: RunError | None = None
        self._last_usage = ContextVar(f"rlm_last_usage_{id(self)}", default=None)

    def raise_if_failed(self) -> None:
        """Restore control flow if SDK sockets/REPL code converted errors to text."""
        with self._lock:
            if self._failure is not None:
                raise self._failure

    def _generate(self, prompt: Prompt) -> tuple[str, ModelUsageSummary]:
        # Serialize provenance, counting, generation, retries, and ledger updates together.
        with self._lock:
            self.raise_if_failed()
            text = serialize_prompt(prompt)
            try:
                supplied = self.provenance(text)
            except RunError as exc:
                self._failure = exc
                if not self.run.error_type:
                    self.run.error_type, self.run.error = "provenance", str(exc)
                raise
            if isinstance(supplied, (str, bytes)):
                raise TypeError("Passage provenance must be an iterable of IDs")
            ids = list(supplied)
            if any(not isinstance(item, str) or not item for item in ids):
                raise ValueError("Passage IDs must be nonempty strings")
            before = len(self.run.calls)
            try:
                # Only the QA method's dedicated final call releases the reserve.
                response = self.run.generate(text, passage_ids=ids, final=False)
            except RunError as exc:
                self._failure = exc
                raise
            finally:
                if isinstance(self.provenance, PassageTracker):
                    for call in self.run.calls[before:]:
                        call["passage_spans"] = [dict(span) for span in self.provenance.request_spans]
            if isinstance(self.provenance, PassageTracker):
                self.provenance.approve(response)
            return response, _usage(self.run.calls[before:])

    def completion(self, prompt: Prompt) -> str:
        response, usage = self._generate(prompt)
        self._last_usage.set(usage)
        return response

    async def acompletion(self, prompt: Prompt) -> str:
        response, usage = await asyncio.to_thread(self._generate, prompt)
        self._last_usage.set(usage)
        return response

    def get_usage_summary(self) -> UsageSummary:
        with self._lock:
            return UsageSummary({self.model_name: _usage(self.run.calls)})

    def get_last_usage(self) -> ModelUsageSummary:
        # Batch diagnostics may be stale outside their async tasks; use run.result() for totals.
        return self._last_usage.get() or _usage([])


class SharedRunRLM(RLM):
    """Inject one shared backend and an explicit environment factory into the pinned SDK."""

    def __init__(self, backend: SharedRunBackend, *, environment_factory: Callable,
                 max_depth: int = 1, max_iterations: int = 30,
                 system_prompt: str | None = None, _depth: int = 0):
        if max_depth < 1 or max_iterations < 1:
            raise ValueError("Depth and iteration limits must be positive")
        if not callable(environment_factory):
            raise TypeError("An explicit isolated environment factory is required")
        self.shared_backend = backend
        self.environment_factory = environment_factory
        super().__init__(
            backend="gemini", backend_kwargs={"model_name": backend.model_name},
            depth=_depth, max_depth=max_depth, max_iterations=max_iterations,
            custom_system_prompt=system_prompt, max_concurrent_subcalls=1,
        )

    def completion(self, prompt: Prompt, root_prompt: str | None = None) -> RLMChatCompletion:
        if self.depth == 0 and isinstance(self.shared_backend.provenance, PassageTracker):
            self.shared_backend.provenance.approve(root_prompt)
        scope = getattr(self.environment_factory, "question_scope", None)
        with scope(self.shared_backend) if self.depth == 0 and scope else nullcontext():
            self.shared_backend.raise_if_failed()
            try:
                result = super().completion(prompt, root_prompt=root_prompt)
            except RunError:
                raise
            except Exception:
                # Restore failures that the SDK may have converted into answer text.
                self.shared_backend.raise_if_failed()
                raise
            self.shared_backend.raise_if_failed()
            return result

    def _setup_prompt(self, prompt, root_prompt=None):
        messages = super()._setup_prompt(prompt, root_prompt=root_prompt)
        if isinstance(self.shared_backend.provenance, PassageTracker):
            messages[0]["content"] += "\n\n" + TRACKING_INSTRUCTIONS
        return messages

    @contextmanager
    def _spawn_completion_context(self, prompt: Prompt):
        handler = LMHandler(self.shared_backend, batch_max_concurrent=1)
        environment = None
        try:
            environment = self.environment_factory(
                context_payload=prompt, lm_handler=handler,
                subcall_fn=self._subcall, depth=self.depth + 1,
            )
            yield handler, environment
        finally:
            try:
                if environment is not None:
                    environment.cleanup()
            finally:
                handler.stop()

    def _fallback_answer(self, message: Prompt,
                         root_prompt: str | None = None) -> RLMChatCompletion:
        started = time.perf_counter()
        prompt = format_rlm_query(root_prompt, message) if root_prompt is not None else message
        response = self.shared_backend.completion(prompt)
        return RLMChatCompletion(
            root_model=self.shared_backend.model_name, prompt=message, response=response,
            usage_summary=UsageSummary({self.shared_backend.model_name:
                                        self.shared_backend.get_last_usage()}),
            execution_time=time.perf_counter() - started,
        )

    def _subcall(self, instruction: str, context: Prompt,
                 model: str | None = None) -> RLMChatCompletion:
        if model is not None and model != self.shared_backend.model_name:
            raise ValueError("All RLM requests must use the shared run's model")
        child = SharedRunRLM(
            self.shared_backend, environment_factory=self.environment_factory,
            max_depth=self.max_depth, max_iterations=self.max_iterations,
            system_prompt=self.system_prompt, _depth=self.depth + 1,
        )
        try:
            return child.completion(context, root_prompt=instruction)
        finally:
            child.close()
