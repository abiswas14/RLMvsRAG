"""Offline tests against the real pinned SDK; no generated Python is executed."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
import unittest
from unittest.mock import Mock, patch

from google.genai import errors, types
from rlm.core.comms_utils import LMRequest
from rlm.core.lm_handler import LMHandler, LMRequestHandler
from rlm.core.types import REPLResult

from llm_client import BudgetExhausted, GeminiRun, RunError
from methods.rlm_backend import SharedRunBackend, SharedRunRLM, serialize_prompt


def response(text="mock answer", total=15):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]))],
        model_version="mock",
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=3, thoughts_token_count=2,
            total_token_count=total,
        ),
    )


class ScriptedEnvironment:
    """Trusted test fixture, not a REPL implementation or SDK replacement."""

    def __init__(self, action, **kwargs):
        self.action = action
        self.kwargs = kwargs
        self.cleaned = False

    def execute_code(self, code):
        return self.action(self.kwargs, code)

    def cleanup(self):
        self.cleaned = True


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.dotenv = patch("llm_client.load_dotenv")
        self.dotenv.start()
        self.addCleanup(self.dotenv.stop)
        self.native = patch("google.genai.Client", side_effect=AssertionError("native client"))
        self.native.start()
        self.addCleanup(self.native.stop)
        self.factory = patch("rlm.core.rlm.get_client", side_effect=AssertionError("SDK factory"))
        self.factory.start()
        self.addCleanup(self.factory.stop)
        self.client = Mock()
        self.models = self.client.models
        self.models.count_tokens.return_value = types.CountTokensResponse(total_tokens=10)
        self.models.generate_content.return_value = response()
        self.run = GeminiRun(1000, client=self.client, final_reserve=20, max_output_tokens=12)
        self.provenance = Mock(return_value=())
        self.backend = SharedRunBackend(self.run, provenance=self.provenance)

    def test_full_prompt_and_explicit_provenance(self):
        history = [
            {"role": "system", "content": "System instructions"},
            {"role": "user", "content": "IDs mentioned only: p99"},
            {"role": "assistant", "content": "prior response"},
            {"role": "tool", "name": "repl", "content": "évidence" * 5000,
             "metadata": {"nested": ["keep all fields"]}},
        ]
        self.provenance.return_value = ["p1", "p1", "p2"]
        self.backend.completion(history)
        prompt = self.models.generate_content.call_args.kwargs["contents"]
        self.assertEqual(json.loads(prompt), history)
        self.assertEqual(self.models.count_tokens.call_args.kwargs["contents"], prompt)
        self.provenance.assert_called_once_with(prompt)
        self.assertEqual(self.run.result()["accessed_passages"], ["p1", "p2"])
        self.assertFalse(self.run.calls[0]["final"])
        self.provenance.return_value = ()
        self.backend.completion("A bare ID p99 is not exposure")
        self.assertEqual(self.run.calls[1]["passage_ids"], [])

    def test_provenance_and_prompt_validation_before_dispatch(self):
        for bad in (object(), {"content": object()}, {"content": float("nan")}, {1: "value"}):
            with self.assertRaises((TypeError, ValueError)):
                self.backend.completion(bad)
        for bad in ("p1", [None], [""]):
            self.provenance.return_value = bad
            with self.assertRaises((TypeError, ValueError)):
                self.backend.completion("prompt")
        self.models.count_tokens.assert_not_called()
        self.assertEqual(serialize_prompt("plain text"), "plain text")

    def test_sdk_root_recursive_child_leaf_and_history_share_run(self):
        self.models.generate_content.side_effect = [
            response("```repl\nroot_child\n```"),
            response("```repl\nchild_leaf\n```"),
            response("leaf evidence"),
            response("```repl\nfinish\n```"),
        ]
        self.provenance.side_effect = [(), (), ("p1",), ("p1",)]
        environments = []

        def action(kwargs, code):
            if code == "root_child":
                result = kwargs["subcall_fn"]("child task", "child context")
                return REPLResult(stdout=result.response, stderr="", locals={})
            if code == "child_leaf":
                result = kwargs["subcall_fn"]("leaf task", "passage excerpt")
                return REPLResult(stdout="", stderr="", locals={}, final_answer=result.response)
            self.assertEqual(code, "finish")
            return REPLResult(stdout="", stderr="", locals={}, final_answer="done")

        def environment_factory(**kwargs):
            env = ScriptedEnvironment(action, **kwargs)
            environments.append(env)
            return env

        engine = SharedRunRLM(self.backend, environment_factory=environment_factory,
                              max_depth=2, system_prompt="Exact system instruction")
        result = engine.completion("root context", root_prompt="root question")
        self.assertEqual(result.response, "done")
        self.assertEqual(self.run.result(result.response)["total_tokens"], 60)
        self.assertEqual(self.run.result()["num_calls"], 4)
        self.assertEqual(self.run.result()["accessed_passages"], ["p1"])
        self.assertTrue(all(not c["final"] for c in self.run.calls))
        self.assertTrue(all(env.cleaned for env in environments))
        self.assertEqual([env.kwargs["depth"] for env in environments], [1, 2])
        prompts = [c.kwargs["contents"] for c in self.models.generate_content.call_args_list]
        last_history = json.loads(prompts[-1])
        self.assertTrue(any("Exact system instruction" in m["content"] for m in last_history))
        self.assertTrue(any("root_child" in m["content"] for m in last_history))
        self.assertTrue(any("leaf evidence" in m["content"] for m in last_history))
        self.assertIn("passage excerpt", prompts[2])

    def test_sdk_handler_async_batch_uses_same_ledger(self):
        handler = LMHandler(self.backend)
        self.assertEqual(handler.completion("root"), "mock answer")
        request_handler = object.__new__(LMRequestHandler)
        batch = request_handler._handle_batched(
            LMRequest(prompts=["child a", "child b"], depth=1), handler)
        self.assertEqual([c.response for c in batch.chat_completions], ["mock answer"] * 2)
        self.assertEqual(self.run.result()["total_tokens"], 45)
        self.assertEqual(self.run.result()["num_calls"], 3)
        self.assertEqual(handler.get_usage_summary().model_usage_summaries[
            self.run.model].total_calls, 3)

    def test_sdk_iteration_limit_fallback_stays_intermediate(self):
        self.models.generate_content.side_effect = [response("still working"), response("fallback")]
        env = ScriptedEnvironment(Mock(side_effect=AssertionError("no code expected")))
        engine = SharedRunRLM(self.backend, environment_factory=lambda **kwargs: env,
                              max_iterations=1)
        result = engine.completion("root context", root_prompt="question")
        self.assertEqual(result.response, "fallback")
        self.assertEqual(self.run.result()["total_tokens"], 30)
        self.assertTrue(all(not c["final"] for c in self.run.calls))
        history = json.loads(self.models.generate_content.call_args.kwargs["contents"])
        self.assertTrue(any(m["content"] == "still working" for m in history))
        self.assertTrue(env.cleaned)

    def test_sync_async_requests_serialize_entire_provider_transaction(self):
        state = {"active": 0, "peak": 0}
        state_lock = threading.Lock()

        def count(**kwargs):
            with state_lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.005)
            return types.CountTokensResponse(total_tokens=10)

        def generate(**kwargs):
            time.sleep(0.005)
            with state_lock:
                state["active"] -= 1
            return response()

        async def batch():
            return await asyncio.gather(*(self.backend.acompletion(str(i)) for i in range(8)))

        self.models.count_tokens.side_effect = count
        self.models.generate_content.side_effect = generate
        with ThreadPoolExecutor(max_workers=5) as pool:
            tasks = [pool.submit(self.backend.completion, str(i)) for i in range(4)]
            tasks.append(pool.submit(asyncio.run, batch()))
            for task in tasks:
                task.result(timeout=10)
        self.assertEqual(state, {"active": 0, "peak": 1})
        self.assertEqual(self.run.result()["num_calls"], 12)
        self.assertEqual(self.run.result()["total_tokens"], 180)

    def test_swallowed_child_budget_failure_restored_at_sdk_boundary(self):
        self.run.budget = 50
        self.models.generate_content.return_value = response("```repl\nchild\n```")
        envs = []

        def action(kwargs, code):
            try:
                kwargs["subcall_fn"]("child instruction", "child context")
            except BudgetExhausted:
                pass  # Emulate the SDK's exception-to-text REPL handling.
            return REPLResult(stdout="Error was hidden", stderr="", locals={},
                              final_answer="must not be returned")

        def factory(**kwargs):
            env = ScriptedEnvironment(action, **kwargs)
            envs.append(env)
            return env

        # Root consumes 15, leaving 35: 15 usable before the reserve. Make the
        # child's input too large, so it cannot trigger provider generation.
        self.models.count_tokens.side_effect = [types.CountTokensResponse(total_tokens=10),
                                               types.CountTokensResponse(total_tokens=15)]
        engine = SharedRunRLM(self.backend, environment_factory=factory)
        with self.assertRaises(BudgetExhausted):
            engine.completion("root")
        with self.assertRaises(BudgetExhausted):
            self.backend.completion("must not dispatch")
        self.assertEqual(self.models.generate_content.call_count, 1)
        self.assertEqual(self.run.result()["status"], "budget_exhausted")
        self.assertTrue(envs[0].cleaned)
        # Final reserve is still usable through the authoritative shared run.
        self.models.count_tokens.side_effect = None
        self.models.generate_content.return_value = response("final")
        self.assertEqual(self.run.generate("short", passage_ids=[], final=True), "final")

    def test_sdk_batch_error_conversion_does_not_hide_run_error(self):
        self.models.generate_content.side_effect = TimeoutError("private detail")
        batch = object.__new__(LMRequestHandler)._handle_batched(
            LMRequest(prompts=["first", "second"], depth=1), LMHandler(self.backend))
        self.assertTrue(all(item.error for item in batch.chat_completions))
        with self.assertRaises(RunError):
            self.backend.raise_if_failed()
        self.assertEqual(self.models.generate_content.call_count, 1)
        self.assertEqual(self.run.result()["error_type"], "api")
        self.assertIsNone(self.run.result()["total_tokens"])

    @patch("llm_client.time.sleep")
    def test_shared_client_owns_retry_and_usage(self, sleep):
        self.models.generate_content.side_effect = [errors.APIError(429, {}), response()]
        self.assertEqual(self.backend.completion("prompt"), "mock answer")
        self.assertEqual(self.run.result()["num_calls"], 2)
        self.assertEqual(self.run.result()["total_tokens"], 15)
        self.assertEqual(self.backend.get_last_usage().total_calls, 2)
        sleep.assert_called_once()

    def test_model_override_and_sdk_version_rejected(self):
        engine = SharedRunRLM(self.backend, environment_factory=Mock())
        with self.assertRaises(ValueError):
            engine._subcall("instruction", "context", model="untracked-provider")
        with patch("methods.rlm_backend.version", return_value="0.1.5"):
            with self.assertRaises(RuntimeError):
                SharedRunBackend(self.run, provenance=self.provenance)
        self.models.count_tokens.assert_not_called()


if __name__ == "__main__":
    unittest.main()
