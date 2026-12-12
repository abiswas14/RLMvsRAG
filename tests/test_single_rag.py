import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from google.genai import types

from evaluate_retrieval import score
from llm_client import FINAL_INSTRUCTION
from methods.single_rag import answer_question
from retriever import BM25Retriever

DATA = Path(__file__).resolve().parents[1] / "data"


class SingleRagTests(unittest.TestCase):
    def setUp(self):
        self.row = json.loads((DATA / "sample.json").read_bytes())[0]
        self.question = self.row["question"]
        self.passages = self.row["passages"]
        self.hits = BM25Retriever(self.passages).retrieve(self.question, k=5)
        self.ids = [p["id"] for p in self.hits]
        self.models = Mock()
        self.models.count_tokens.return_value = types.CountTokensResponse(total_tokens=200)
        self.models.generate_content.return_value = types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=" Lima ")]))],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=200, candidates_token_count=3, thoughts_token_count=2,
                total_token_count=205,
            ),
        )
        client = patch("llm_client.GeminiRun._models", return_value=self.models)
        self.get_models = client.start()
        self.addCleanup(client.stop)

    def test_one_final_call_with_only_ranked_evidence(self):
        result = answer_question(self.question, self.passages)
        self.models.generate_content.assert_called_once()
        args = self.models.generate_content.call_args.kwargs
        prompt = args["contents"]
        self.assertIn(self.question, prompt)
        self.assertTrue(prompt.endswith(FINAL_INSTRUCTION))
        self.assertEqual(self.models.count_tokens.call_args.kwargs["contents"], prompt)
        self.assertEqual(args["config"].max_output_tokens, 512)
        self.assertEqual(len(self.ids), 5)
        for p in self.passages:
            self.assertEqual(p["text"] in prompt, p in self.hits)
        self.assertEqual(sorted(self.hits, key=lambda p: prompt.index(p["text"])), self.hits)
        self.assertEqual(result["retrieved_passages"], self.ids)
        self.assertEqual(result["accessed_passages"], self.ids)
        self.assertEqual(result["token_budget"], 8000)
        self.assertEqual(result["total_tokens"], 205)
        self.assertEqual(result["num_calls"], 1)
        self.assertGreaterEqual(result["latency"], 0)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer"], "Lima")

    def test_budget_refusal_does_not_count_retrieval_as_access(self):
        result = answer_question(self.question, self.passages, token_budget=200)
        self.models.generate_content.assert_not_called()
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(result["retrieved_passages"], self.ids)
        self.assertEqual(result["accessed_passages"], [])
        self.assertEqual(result["total_tokens"], 0)

    def test_generation_error(self):
        self.models.generate_content.side_effect = TimeoutError()
        result = answer_question(self.question, self.passages)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["error_type"], "api")
        self.assertEqual(result["answer"], "")
        self.assertIsNone(result["total_tokens"])

    def test_offline_scoring(self):
        missed = next(p["id"] for p in self.passages if p not in self.hits)
        label = dict(question_id="q", hops=2, distractor_count=4,
                     supporting_ids=[self.ids[0], missed])
        row = score([self.row], {self.row["id"]: label})[0]
        self.get_models.assert_not_called()
        self.assertEqual(row["recall"], 0.5)
        self.assertEqual(row["missing_ids"], [missed])
        self.assertEqual(row["retrieved_ids"], self.ids)
