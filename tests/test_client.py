import unittest
from unittest.mock import Mock, patch

from google.genai import errors, types

from llm_client import BudgetExhausted, FINAL_INSTRUCTION, GeminiRun, RunError


def response(total=15, text="Lima"):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]))],
        model_version="mock",
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=3, thoughts_token_count=2,
            total_token_count=total,
        ),
    )


class BudgetTests(unittest.TestCase):
    def setUp(self):
        client = Mock()
        self.models = client.models
        self.models.count_tokens.return_value = types.CountTokensResponse(total_tokens=10)
        self.models.generate_content.return_value = response()
        self.run_state = GeminiRun(50, client=client, final_reserve=20, max_output_tokens=12)

    def test_shared_calls(self):
        run = self.run_state
        run.generate("parent", passage_ids=["p1"])
        child = run
        child.generate("child", passage_ids=["p1", "p2"])
        self.assertEqual(run.remaining, 20)
        answer = run.generate("answer", passage_ids=["p2"], final=True)
        result = run.result(answer)
        self.assertEqual(result["total_tokens"], 45)
        self.assertEqual(result["num_calls"], 3)
        self.assertEqual(result["accessed_passages"], ["p1", "p2"])
        self.assertEqual(result["status"], "ok")
        self.assertEqual([c["max_output_tokens"] for c in result["calls"]], [12, 5, 10])
        args = self.models.generate_content.call_args.kwargs
        self.assertEqual(self.models.count_tokens.call_args.kwargs["contents"], args["contents"])
        self.assertIn(FINAL_INSTRUCTION, args["contents"])
        self.assertEqual(args["config"].thinking_config.thinking_level, types.ThinkingLevel.MINIMAL)

    def test_reserve_and_final(self):
        run = self.run_state
        self.models.count_tokens.return_value.total_tokens = 30
        with self.assertRaises(BudgetExhausted):
            run.generate("long", passage_ids=["x"])
        self.assertEqual(run.result()["status"], "budget_exhausted")
        self.models.generate_content.assert_not_called()
        self.models.count_tokens.return_value.total_tokens = 10
        answer = run.generate("short", passage_ids=["y"], final=True)
        self.assertEqual(run.result(answer)["accessed_passages"], ["y"])
        self.assertEqual(run.result(answer)["status"], "ok")

    def test_overrun(self):
        self.models.generate_content.return_value = response(52)
        with self.assertRaises(BudgetExhausted):
            self.run_state.generate("x", passage_ids=[], final=True)
        result = self.run_state.result()
        self.assertEqual(result["total_tokens"], 52)
        self.assertEqual(result["overrun_tokens"], 2)

    def test_missing_total(self):
        self.models.generate_content.return_value = response(None)
        for _ in range(2):
            with self.assertRaises(RunError):
                self.run_state.generate("x", passage_ids=[])
        self.assertEqual(self.models.generate_content.call_count, 1)
        self.assertIsNone(self.run_state.result()["total_tokens"])

    @patch("llm_client.time.sleep")
    def test_rate_limit(self, sleep):
        self.models.generate_content.side_effect = [errors.APIError(429, {}), response()]
        answer = self.run_state.generate("x", passage_ids=[], final=True)
        result = self.run_state.result(answer)
        self.assertEqual(result["num_calls"], 2)
        self.assertEqual(result["total_tokens"], 15)
        sleep.assert_called_once()

    def test_timeout(self):
        self.models.generate_content.side_effect = TimeoutError("sensitive")
        with self.assertRaises(RunError):
            self.run_state.generate("x", passage_ids=["p1"])
        result = self.run_state.result()
        self.assertEqual(result["error_type"], "api")
        self.assertNotIn("sensitive", result["error"])
        self.assertIsNone(result["total_tokens"])
        self.assertEqual(result["num_calls"], 1)
