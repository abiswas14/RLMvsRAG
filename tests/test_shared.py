import inspect
import json
import unittest
from pathlib import Path

from evaluate import aggregate, answer_f1, evaluate_run, exact_match, supporting_recall
from methods import iterative_rag, rlm, single_rag
from retriever import BM25Retriever, tokenize

DATA = Path(__file__).resolve().parents[1] / "data"


class SharedTests(unittest.TestCase):
    def test_sample(self):
        rows = json.loads((DATA / "sample.json").read_text())
        labels = json.loads((DATA / "sample_labels.json").read_text())
        self.assertCountEqual([r["id"] for r in rows], labels.keys())
        self.assertEqual({g["hops"] for g in labels.values()}, {2, 3, 4})
        for row in rows:
            self.assertEqual(set(row), {"id", "question", "passages"})
            gold = labels[row["id"]]
            ids = {p["id"] for p in row["passages"]}
            self.assertEqual(len(ids), len(row["passages"]))
            self.assertLess(set(gold["supporting_ids"]), ids)
            self.assertEqual(len(set(gold["supporting_ids"])), gold["hops"])
            self.assertTrue(gold["answer"])
            for p in row["passages"]:
                self.assertEqual(set(p), {"id", "title", "text"})
                self.assertTrue(all(p.values()))

    def test_stubs(self):
        for method in (single_rag, iterative_rag, rlm):
            self.assertEqual(inspect.signature(method.answer_question),
                             inspect.signature(single_rag.answer_question))
            with self.assertRaises(NotImplementedError):
                method.answer_question("Question?", [])

    def test_retrieval(self):
        passages = json.loads((DATA / "sample.json").read_text())[0]["passages"]
        index = BM25Retriever(passages)
        self.assertEqual(tokenize("MiRA, Lane!"), ["mira", "lane"])
        self.assertEqual(index.retrieve("LIMA!")[0]["id"], "p2")
        self.assertEqual(index.retrieve("press", 1), [passages[2]])
        self.assertEqual(index.retrieve("unmatched"), passages[:5])
        self.assertEqual(BM25Retriever([]).retrieve("x"), [])

    def test_scoring(self):
        self.assertEqual(exact_match("The U.S.A. ", "usa"), 1)
        self.assertAlmostEqual(answer_f1("red red blue", "red blue"), 0.8)
        self.assertEqual(answer_f1("", ""), 1)
        self.assertEqual(answer_f1("", "red"), 0)
        self.assertEqual(supporting_recall(["a", "a", "x"], ["a", "b"]), 0.5)
        with self.assertRaises(ValueError):
            supporting_recall([], [])

    def test_aggregation(self):
        label = dict(answer="Vltava", answer_aliases=["Moldau"], supporting_ids=["a"])
        run = dict(answer="Moldau", accessed_passages=["a"], status="ok",
                   total_tokens=10, latency=1, num_calls=1)
        good = evaluate_run(run, label)
        self.assertEqual(good["answer_f1"], 1)
        self.assertEqual(good["exact_match"], 1)
        over = evaluate_run(dict(run, status="budget_exhausted", total_tokens=20), label)
        error = evaluate_run(dict(run, status="error", error_type="api", answer="",
                                  total_tokens=None), label)
        summary = aggregate([good, over, error])
        self.assertEqual(summary["mean_total_tokens"], 15)
        self.assertEqual(summary["unknown_usage_runs"], 1)
        self.assertEqual(summary["mean_answer_f1"], 1/3)
        self.assertEqual(summary["failure_rate"], 2/3)
        for k in ("budget_exhaustion_rate", "api_error_rate", "missing_answer_rate"):
            self.assertEqual(summary[k], 1/3)
