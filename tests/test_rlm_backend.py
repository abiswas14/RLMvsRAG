"""Offline tests against the real pinned SDK; no generated Python is executed."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time
import unittest
from unittest.mock import Mock, patch

from google.genai import types
from rlm.core.types import REPLResult

from llm_client import BudgetExhausted, GeminiRun
from methods.rlm import SharedRunBackend, SharedRunRLM
from methods.rlm_tracking import PassageTracker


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
        self.tracker = PassageTracker([dict(id="p1", title="Title", text="passage excerpt")])
        self.backend = SharedRunBackend(self.run, self.tracker)

    def test_sdk_root_recursive_child_leaf_and_history_share_run(self):
        self.models.generate_content.side_effect = [
            response("```repl\nroot_child\n```"),
            response("```repl\nchild_leaf\n```"),
            response("leaf evidence"),
            response("```repl\nfinish\n```"),
        ]
        evidence = self.tracker.render(dict(id="p1", field="text", start=0, end=None))
        environments = []

        def action(kwargs, code):
            if code == "root_child":
                result = kwargs["subcall_fn"]("child task", "child context")
                return REPLResult(stdout=result.response, stderr="", locals={})
            if code == "child_leaf":
                result = kwargs["subcall_fn"]("leaf task", evidence)
                return REPLResult(stdout="", stderr="", locals={}, final_answer=result.response)
            self.assertEqual(code, "finish")
            return REPLResult(stdout="", stderr="", locals={}, final_answer="done")

        def environment_factory(**kwargs):
            env = ScriptedEnvironment(action, **kwargs)
            environments.append(env)
            return env

        engine = SharedRunRLM(self.backend, runtime=environment_factory,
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

        # The child's input consumes its remaining allowance, so generation must be blocked.
        self.models.count_tokens.side_effect = [types.CountTokensResponse(total_tokens=10),
                                               types.CountTokensResponse(total_tokens=15)]
        engine = SharedRunRLM(self.backend, runtime=factory)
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

if __name__ == "__main__":
    unittest.main()
