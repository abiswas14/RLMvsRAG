import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from google.genai import types

from evaluate import evaluate_run
from llm_client import FINAL_INSTRUCTION
from methods.iterative_rag import answer_question
from retriever import BM25Retriever

DATA = Path(__file__).resolve().parents[1] / "data"


def response(text, total=205):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(total_token_count=total),
    )


class IterativeRagTests(unittest.TestCase):
    def setUp(self):
        self.row = json.loads((DATA / "sample.json").read_bytes())[0]
        self.question = self.row["question"]
        self.passages = self.row["passages"]
        self.models = Mock()
        self.models.count_tokens.return_value = types.CountTokensResponse(total_tokens=200)
        client = patch("llm_client.GeminiRun._models", return_value=self.models)
        client.start()
        self.addCleanup(client.stop)

    def test_followup_reuses_index_and_tracks_each_prompt(self):
        index = BM25Retriever(self.passages)
        first = index.retrieve(self.question, k=2)
        followup = "Mira Lane birthplace"
        more = [p for p in index.retrieve(followup, k=4) if p not in first][:2]
        self.models.generate_content.side_effect = [
            response(followup), response("STOP"), response(" Lima "),
        ]
        with patch("methods.iterative_rag.BM25Retriever", return_value=index) as factory:
            result = answer_question(self.question, self.passages)
        factory.assert_called_once_with(self.passages)
        ids = [p["id"] for p in first + more]
        self.assertEqual(result["retrieved_passages"], ids)
        self.assertEqual(result["accessed_passages"], ids)
        self.assertEqual(result["total_tokens"], 615)
        self.assertEqual(result["num_calls"], 3)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer"], "Lima")
        for i, call in enumerate(result["calls"]):
            prompt = self.models.generate_content.call_args_list[i].kwargs["contents"]
            self.assertIn(self.question, prompt)
            self.assertEqual(prompt.endswith(FINAL_INSTRUCTION), i == 2)
            self.assertCountEqual(call["passage_ids"], ids if i else ids[:2])
            for p in self.passages:
                self.assertEqual(prompt.count(p["text"]), int(p["id"] in call["passage_ids"]))

    def test_offline_scoring(self):
        self.models.generate_content.side_effect = [
            response("Mira Lane Peru"), response("STOP"), response("Lima"),
        ]
        result = answer_question(self.question, self.passages)
        labels = json.loads((DATA / "sample_labels.json").read_bytes())
        scored = evaluate_run(result, labels[self.row["id"]])
        self.assertEqual(scored["answer_f1"], 1)
        self.assertEqual(scored["supporting_recall"], 1)

    def test_repeated_query_stops(self):
        self.models.generate_content.side_effect = [response(self.question.upper()), response("Lima")]
        result = answer_question(self.question, self.passages)
        self.assertEqual(len(result["retrieved_passages"]), 2)
        self.assertEqual([c["final"] for c in result["calls"]], [False, True])

    def test_round_limit_and_no_duplicates(self):
        passages = [dict(id=str(i), title="City", text=str(i)) for i in range(12)]
        self.models.generate_content.side_effect = [response(s) for s in ("a", "b", "c", "Lima")]
        result = answer_question("City?", passages)
        self.assertEqual(result["retrieved_passages"], [str(i) for i in range(8)])
        self.assertEqual([c["final"] for c in result["calls"]], [False] * 3 + [True])

    def test_small_corpus_goes_directly_to_final(self):
        self.models.generate_content.return_value = response("Lima")
        result = answer_question(self.question, self.passages[:2])
        self.assertEqual(result["num_calls"], 1)
        self.assertTrue(result["calls"][0]["final"])

    def test_intermediate_refusal_releases_final_reserve(self):
        self.models.generate_content.return_value = response("Lima")
        result = answer_question(self.question, self.passages, token_budget=1100)
        self.assertEqual(result["count_requests"], 2)
        self.assertEqual(result["num_calls"], 1)
        self.assertTrue(result["calls"][0]["final"])
        self.assertEqual(result["status"], "ok")

    def test_final_shrinks_before_generation(self):
        self.models.count_tokens.side_effect = [
            types.CountTokensResponse(total_tokens=n) for n in (600, 200)
        ]
        self.models.generate_content.return_value = response("Lima")
        result = answer_question(self.question, self.passages, token_budget=500)
        self.assertEqual(len(result["retrieved_passages"]), 2)
        self.assertEqual(result["accessed_passages"], result["retrieved_passages"][:1])
        self.assertEqual(result["calls"][0]["max_output_tokens"], 300)

    def test_refused_prompts_do_not_count_as_access(self):
        result = answer_question(self.question, self.passages, token_budget=200)
        self.models.generate_content.assert_not_called()
        self.assertEqual(result["accessed_passages"], [])
        self.assertEqual(result["status"], "budget_exhausted")

    def test_overrun_stops_before_final(self):
        self.models.generate_content.return_value = response("STOP", total=8001)
        result = answer_question(self.question, self.passages)
        self.assertEqual(result["overrun_tokens"], 1)
        self.assertEqual(result["num_calls"], 1)
        self.assertEqual(result["status"], "budget_exhausted")

    def test_generation_error_preserves_known_usage(self):
        self.models.generate_content.side_effect = [response("STOP"), TimeoutError()]
        result = answer_question(self.question, self.passages)
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["answer"], "")
        self.assertIsNone(result["total_tokens"])
        self.assertEqual(result["known_tokens"], 205)
