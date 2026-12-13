"""rlms 0.1.4 transport bridge; the QA method is not implemented.

The SDK has a BaseLM injection seam in LMHandler, but RLM's native factory and
recursive constructor bypass it. SharedRunRLM replaces just those construction
paths. Never instantiate the SDK's native Gemini backend for this project.
"""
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
from rlm import RLM
from rlm.clients.base_lm import BaseLM
from rlm.core.lm_handler import LMHandler
from rlm.core.types import ModelUsageSummary, RLMChatCompletion, UsageSummary
from rlm.utils.prompts import format_rlm_query

SDK_VERSION = "0.1.4"
Prompt = str | dict[str, Any] | list[Any]


def serialize_prompt(prompt: Prompt) -> str:
    """Preserve all roles, history, fields and REPL output without truncation.

    Only JSON-compatible structured prompts are supported. Reject unsupported
    objects instead of silently dropping their contents or using lossy repr().
    """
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
    # SDK diagnostics are projections, never a second budget ledger. Actual
    # provider totals (including unknown usage) remain exclusively in run.result().
    return ModelUsageSummary(
        total_calls=len(calls),
        total_input_tokens=sum(c.get("input_tokens") or 0 for c in calls),
        total_output_tokens=sum((c.get("output_tokens") or 0) +
                                (c.get("thinking_tokens") or 0) for c in calls),
    )


class SharedRunBackend(BaseLM):
    """One adapter per GeminiRun, shared by every root and recursive request.

    provenance receives the complete serialized prompt and must return explicit
    passage IDs supplied by trusted instrumentation. It must also cover repeated
    evidence in history/output. An empty tuple explicitly means no passage text.
    There is deliberately no default or text/ID matching heuristic.
    """

    def __init__(self, run: GeminiRun, *, provenance: Callable[[str], Iterable[str]]):
        if version("rlms") != SDK_VERSION:
            raise RuntimeError(f"This bridge requires rlms=={SDK_VERSION}")
        if not callable(provenance):
            raise TypeError("An explicit provenance resolver is required")
        super().__init__(model_name=run.model)
        self.run = run
        self.provenance = provenance
        self._lock = threading.RLock()
        self._failure: RunError | None = None
        self._last_usage = ContextVar(f"rlm_last_usage_{id(self)}", default=None)

    def raise_if_failed(self) -> None:
        """Restore control flow if SDK sockets/REPL code converted errors to text."""
        with self._lock:
            if self._failure is not None:
                raise self._failure

    def _generate(self, prompt: Prompt) -> tuple[str, ModelUsageSummary]:
        # Hold across provenance, count_tokens, generation, retries and ledger
        # updates. Both async batches and separate SDK worker threads share it.
        with self._lock:
            self.raise_if_failed()
            text = serialize_prompt(prompt)
            supplied = self.provenance(text)
            if isinstance(supplied, (str, bytes)):
                raise TypeError("Passage provenance must be an iterable of IDs")
            ids = list(supplied)
            if any(not isinstance(item, str) or not item for item in ids):
                raise ValueError("Passage IDs must be nonempty strings")
            before = len(self.run.calls)
            try:
                # SDK final/fallback responses are still reasoning calls. Only
                # the future QA method's dedicated final call releases reserve.
                response = self.run.generate(text, passage_ids=ids, final=False)
            except RunError as exc:
                self._failure = exc
                raise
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
        # The SDK's batched socket handler asks outside the async tasks, where
        # no single task's last usage exists. Its per-item summaries may be zero;
        # get_usage_summary() and, authoritatively, run.result() remain accurate.
        return self._last_usage.get() or _usage([])


class SharedRunRLM(RLM):
    """Narrow construction bridge for the pinned SDK, with no native factories.

    environment_factory is trusted host code called with keyword arguments
    context_payload, lm_handler, subcall_fn and depth. It returns an SDK BaseEnv
    compatible object. If it needs sockets it must call lm_handler.start(); this
    bridge stops the handler and cleans up the environment on exit. There is no
    default environment: use DockerRuntime for isolated generated code. A factory
    may provide question_scope(backend), entered only for the root completion.

    Unsupported upstream options (alternate providers, persistence, compaction,
    streaming and SDK budgets) are intentionally not exposed. Use run.result()
    for authoritative metrics; the SDK's usage summaries are diagnostic only.
    """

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
        scope = getattr(self.environment_factory, "question_scope", None)
        with scope(self.shared_backend) if self.depth == 0 and scope else nullcontext():
            self.shared_backend.raise_if_failed()
            try:
                return super().completion(prompt, root_prompt=root_prompt)
            finally:
                # Upstream catches child/socket errors, sometimes returning an
                # apparent final answer. Never let that hide a shared-run failure.
                self.shared_backend.raise_if_failed()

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
