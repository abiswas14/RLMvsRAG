import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from evaluate import aggregate
import run_experiments as runner


def result(status="ok"):
    return dict(answer="Lima" if status == "ok" else "", accessed_passages=["p1"],
                total_tokens=21, latency=0.2, num_calls=1, status=status,
                error_type={"ok": None, "budget_exhausted": "budget", "error": "api"}[status])


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "runs.jsonl"
        self.config = {"method": "single_rag", "model": "mock"}
        self.inputs, self.labels = [], {}
        for h in runner.HOPS:
            for i in range(5):
                for d in runner.COUNTS:
                    key = f"{h}-{i}-{d}"
                    self.inputs.append(dict(id=key, question="Where?", passages=[
                        dict(id="p1", title="Title", text="Text")]))
                    self.labels[key] = dict(question_id=f"{h}-{i}", hops=h, distractor_count=d,
                                            answer="Lima", supporting_ids=["p1"])

    def test_stratified_selection(self):
        args = (self.inputs, self.labels, runner.HOPS, runner.COUNTS, 9, 42)
        selected = runner.select(*args)
        self.assertEqual(selected, runner.select(*args))
        self.assertEqual(len(selected), 36)
        for h in runner.HOPS:
            group = [self.labels[x["id"]] for x in selected if self.labels[x["id"]]["hops"] == h]
            self.assertEqual(len({l["question_id"] for l in group}), 3)
            self.assertEqual(len(group), 12)
        filtered = runner.select(self.inputs, self.labels, [3], [5, 100], 2, 42)
        self.assertEqual(len(filtered), 4)
        for x in filtered:
            self.assertEqual(self.labels[x["id"]]["hops"], 3)
            self.assertIn(self.labels[x["id"]]["distractor_count"], [5, 100])

    @patch("run_experiments.subprocess.run")
    def test_worker_payload(self, process):
        process.return_value = Mock(returncode=0, stdout=json.dumps(result()))
        x = self.inputs[0]
        x.update(self.labels[x["id"]])
        x["passages"][0]["is_supporting"] = True
        for method in runner.METHODS:
            runner.invoke(method, x)
            args = json.loads(process.call_args.kwargs["input"])
            self.assertEqual(args, dict(question="Where?", token_budget=8000,
                                        passages=[dict(id="p1", title="Title", text="Text")]))
            self.assertEqual(process.call_args.args[0][-1], method)

    def test_interrupt_resume_and_partial_line(self):
        args = (self.inputs[:2], self.labels, self.config, self.path)
        with self.assertRaises(KeyboardInterrupt):
            runner.run(*args, call=Mock(side_effect=[result(), KeyboardInterrupt()]))
        self.assertEqual(len(self.path.read_text().splitlines()), 1)
        with self.path.open("ab") as f:
            f.write(b'{"instance_id": "partial')
        call = Mock(return_value=result())
        rows = runner.run(*args, call=call)
        call.assert_called_once()
        self.assertEqual(len(rows), 2)
        self.assertEqual(aggregate(rows)["mean_answer_f1"], 1)
        self.assertEqual(rows[0]["supporting_recall"], 1)
        self.assertEqual(rows[0]["exact_match"], 1)
        self.assertNotIn("supporting_ids", rows[0])
        with self.assertRaises(ValueError):
            runner.history(self.path, {"method": "rlm"})

    def test_retry_only_errors(self):
        args = (self.inputs[:3], self.labels, self.config, self.path)
        call = Mock(side_effect=[result(), result("budget_exhausted"), result("error")])
        stats = aggregate(runner.run(*args, call=call))
        self.assertEqual(stats["api_error_rate"], 1/3)
        self.assertEqual(stats["budget_exhaustion_rate"], 1/3)
        retry = Mock(return_value=result())
        runner.run(*args, call=retry)
        retry.assert_not_called()
        latest = runner.run(*args, call=retry, retry_errors=True)
        retry.assert_called_once()
        self.assertEqual(latest[-1]["attempt"], 2)
        self.assertEqual(len(self.path.read_text().splitlines()), 4)
        self.assertEqual(len(latest), 3)

    def test_worker_crash(self):
        rows = runner.run(self.inputs, self.labels, self.config, self.path,
                          call=Mock(side_effect=RuntimeError("sensitive")))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["error_type"], "worker")
        self.assertIsNone(aggregate(rows)["mean_num_calls"])
        self.assertNotIn("sensitive", self.path.read_text())

    @patch("run_experiments.run")
    @patch("run_experiments.dataset")
    def test_default_dry_run(self, dataset, run):
        dataset.return_value = self.inputs, self.labels
        read_bytes = Path.read_bytes
        for method in ("single_rag", "rlm"):
            paths = []

            def read(path):
                paths.append(path.name)
                return read_bytes(path)

            with patch("sys.argv", ["runner", "--method", method, "--pilot"]), \
                    patch.object(Path, "read_bytes", read):
                runner.main()
            for name in ("rlm_backend.py", "rlm_runtime.py", "rlm_tracking.py"):
                self.assertEqual(name in paths, method == "rlm")
        run.assert_not_called()
