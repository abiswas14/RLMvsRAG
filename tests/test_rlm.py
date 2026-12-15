"""Offline QA integration using the real SDK and a trusted worker fixture, not a sandbox."""
import subprocess
import json
import sys
import time
import unittest
from unittest.mock import Mock, patch

from google.genai import types

from llm_client import FINAL_INSTRUCTION
from methods.rlm import _observed_evidence, _observed_spans, answer_question
from methods.rlm_runtime import DockerEnvironment, DockerRuntime, RuntimeConfig, RuntimeFailure, _WORKER
from methods.rlm_tracking import PassageTracker


PASSAGES = [dict(id="p1", title="Mira", text="Mira was born in Lima.", is_supporting=True),
            dict(id="p2", title="Noise", text="Unrelated evidence.")]


def response(text):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]))],
        model_version="mock", usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=5, total_token_count=15))


def count(tokens):
    return types.CountTokensResponse(total_tokens=tokens)


class RlmTests(unittest.TestCase):
    def setUp(self):
        self.models = Mock()
        self.models.count_tokens.return_value = count(10)
        self.processes = []
        real_popen = subprocess.Popen

        def worker(command, **kwargs):
            self.assertEqual(command[:2], ["docker", "run"])
            process = real_popen([sys.executable, "-I", "-u", "-c", _WORKER], **kwargs)
            self.processes.append(process)
            return process

        for target, options in [
            ("llm_client.load_dotenv", {}),
            ("llm_client.GeminiRun._models", {"return_value": self.models}),
            ("google.genai.Client", {"side_effect": AssertionError("live client")}),
            ("methods.rlm_runtime.subprocess.Popen", {"side_effect": worker}),
            ("methods.rlm_runtime.subprocess.run", {"return_value": subprocess.CompletedProcess([], 0, "", "")}),
        ]:
            patcher = patch(target, **options)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.assert_stopped)

    def assert_stopped(self):
        for process in self.processes:
            try:
                self.assertIsNotNone(process.poll(), "orphan fixture")
                self.assertTrue(process.stdin.closed)
                self.assertTrue(process.stdout.closed)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    def test_recursive_qa_and_final_excerpts_use_fresh_shared_runs(self):
        self.models.generate_content.side_effect = [
            response("```repl\nassert set(context['passages'][0]) == {'id', 'title', 'text'}\nx = rlm_query('Find the birthplace', compose(excerpt('p1')))\nanswer.update(content=x, ready=True)\n```"),
            response("```repl\nx = llm_query(compose('Extract birthplace: ', excerpt('p1')))\nanswer.update(content=x, ready=True)\n```"),
            response("Mira's birthplace is Lima."), response(" Lima "),
            response("```repl\nanswer.update(content=excerpt('p1'), ready=True)\n```"),
            response("Lima"),
        ]
        first = answer_question("Where was Mira born?", PASSAGES)
        second = answer_question("Where was Mira born?", PASSAGES)
        for result, total in [(first, 60), (second, 30)]:
            self.assertEqual(result["answer"], "Lima")
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["total_tokens"], total)
            self.assertEqual(result["accessed_passages"], ["p1"])
            self.assertEqual(result["token_budget"], 8000)
            self.assertEqual([c["final"] for c in result["calls"]],
                             [False] * (result["num_calls"] - 1) + [True])
        self.assertEqual(first["num_calls"], 4)
        self.assertEqual([c["passage_ids"] for c in first["calls"]], [[], [], ["p1"], []])
        self.assertEqual(second["calls"][-1]["passage_spans"],
                         [dict(id="p1", field="text", start=0, end=len(PASSAGES[0]["text"]))])
        final_prompt = self.models.generate_content.call_args.kwargs["contents"]
        self.assertTrue(final_prompt.endswith(FINAL_INSTRUCTION))
        self.assertNotIn(PASSAGES[1]["text"], final_prompt)

    def test_intermediate_budget_recovers_from_observed_spans(self):
        self.models.count_tokens.side_effect = [count(10), count(10), count(8000), count(10)]
        self.models.generate_content.side_effect = [
            response("```repl\nshow(excerpt('p1'))\n```"),
            response("```repl\nshow('continue')\n```"), response("Lima")]
        result = answer_question("Where was Mira born?", PASSAGES)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["total_tokens"], 45)
        self.assertEqual(result["num_calls"], 3)
        self.assertEqual(result["count_requests"], 4)
        self.assertEqual(result["calls"][-1]["passage_ids"], ["p1"])
        self.assertIn(PASSAGES[0]["text"], self.models.generate_content.call_args.kwargs["contents"])

    def test_recovery_preserves_new_evidence_and_shrinks_without_unseen_text(self):
        passages = [dict(id='old', title='', text='earlier ' * 200),
                    dict(id='new', title='', text='UNSEEN' + 'table row ' * 120 + 'LATEST DATE' + 'HIDDEN')]
        old = dict(id='old', field='text', start=0, end=1400)
        new = dict(id='new', field='text', start=6, end=len(passages[1]['text']) - 6)
        run = Mock(calls=[dict(model_version='mock', passage_spans=[old]),
                          dict(model_version='mock', passage_spans=[old, dict(new, end=606)]),
                          dict(model_version='mock', passage_spans=[old, dict(new, start=600)]),
                          dict(model_version='mock', passage_spans=[old]),
                          dict(passage_spans=[dict(new, start=0)])])
        tracker = PassageTracker(passages)
        spans = _observed_spans(run)
        self.assertEqual(spans, [new, old])
        for limit in (10000, 1200, 256):
            evidence = _observed_evidence(tracker, spans, limit)
            self.assertEqual(tracker(evidence), ['new', 'old'])
            self.assertIn('LATEST DATE', evidence)
            self.assertNotIn('UNSEEN', evidence)
            self.assertNotIn('HIDDEN', evidence)
            self.assertLessEqual(sum(s['end'] - s['start'] for s in tracker.request_spans), limit)
        self.models.count_tokens.side_effect = [count(10), count(10), count(8000), count(8000), count(8000), count(10)]
        self.models.generate_content.side_effect = [
            response("```repl\nshow(excerpt('old')); show(excerpt('new', start=6, end=" + str(new['end']) + "))\n```"),
            response("```repl\nshow('continue')\n```"), response('LATEST DATE')]
        result = answer_question('When?', passages)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['num_calls'], 3)
        self.assertEqual(result['count_requests'], 6)
        self.assertEqual(result['total_tokens'], 45)
        final_prompt = self.models.generate_content.call_args.kwargs['contents']
        self.assertIn('LATEST DATE', final_prompt)
        self.assertNotIn('UNSEEN', final_prompt)
        self.assertNotIn('HIDDEN', final_prompt)

    def test_inspection_errors_allow_correction_without_exposing_raw_output(self):
        for code in ("show(context['passages'][0]['title'])",
                     "print(len(context['passages'])); show(excerpt('p1'))",
                     "raise ValueError(context['passages'][0]['text'])",
                     "show(excerpt('p1', end=200))"):
            with self.subTest(code=code):
                self.models.generate_content.side_effect = [
                    response("```repl\nanswer.update(content='stale answer', ready=True)\n" + code + "\n```"),
                    response("```repl\nshow(excerpt('p1'))\n```"),
                    response("```repl\nanswer.update(content='Lima', ready=True)\n```"), response('Lima')]
                self.models.generate_content.reset_mock()
                result = answer_question('Where?', PASSAGES)
                self.assertEqual(result['status'], 'ok')
                self.assertEqual(result['answer'], 'Lima')
                self.assertEqual(result['total_tokens'], 60)
                self.assertEqual([c['passage_ids'] for c in result['calls']], [[], [], ['p1'], []])
                correction = self.models.generate_content.call_args_list[1].kwargs['contents']
                self.assertIn('Inspection output discarded:', correction)
                self.assertNotIn(PASSAGES[0]['title'], correction)
                self.assertNotIn(PASSAGES[0]['text'], correction)
                self.assertNotIn('Traceback', correction)

    def test_root_context_inspection_exposes_only_structure_before_selected_evidence(self):
        self.models.generate_content.side_effect = [
            response("```repl\nshow(context)\n```"),
            response("```repl\nshow(excerpt('p1'))\n```"),
            response("```repl\nanswer.update(content='Lima', ready=True)\n```"), response("Lima")]
        result = answer_question("Where was Mira born?", PASSAGES)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["answer"], "Lima")
        self.assertEqual(result["total_tokens"], 60)
        self.assertEqual([c["passage_ids"] for c in result["calls"]], [[], [], ["p1"], []])
        history = json.loads(self.models.generate_content.call_args_list[1].kwargs["contents"])
        self.assertIn("list of 2 dictionaries", history[-2]["content"])
        self.assertNotIn('p1', history[-2]["content"])
        self.assertNotIn('p2', history[-2]["content"])
        self.assertIn("context['passages'] is a LIST", history[0]["content"])
        self.assertNotIn("pause and plan", history[0]["content"])
        self.assertNotIn("100k tokens", str(history))
        self.assertIn("8000 input and output tokens total", history[1]["content"])
        for passage in PASSAGES:
            self.assertNotIn(passage["text"], str(history))

    def test_final_prompt_shrinks_or_refuses_without_fabricated_access(self):
        self.models.count_tokens.side_effect = [count(10), count(10), count(8000), count(10)]
        self.models.generate_content.side_effect = [
            response("```repl\nshow(excerpt('p1'))\n```"),
            response("```repl\nanswer.update(content='A long finding', ready=True)\n```"), response("Lima")]
        result = answer_question("Where?", PASSAGES)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["num_calls"], 3)
        self.assertEqual(result["count_requests"], 4)
        self.assertEqual(result["calls"][-1]["passage_ids"], ["p1"])
        self.models.reset_mock()
        self.models.count_tokens.side_effect = None
        self.models.count_tokens.return_value = count(8000)
        result = answer_question("Where?", PASSAGES, token_budget=50)
        self.models.generate_content.assert_not_called()
        self.assertEqual(result["status"], "budget_exhausted")
        self.assertEqual(result["total_tokens"], 0)
        self.assertEqual(result["accessed_passages"], [])

    def test_api_provenance_and_cleanup_errors_do_not_finalize(self):
        for failure, generated in [
            ("api", TimeoutError("provider")),
            ("provenance", response("```repl\nllm_query(context['passages'][0]['text'])\n```")),
        ]:
            with self.subTest(failure=failure):
                self.models.generate_content.side_effect = [generated]
                result = answer_question("Where?", PASSAGES)
                self.assertEqual(result["error_type"], failure)
                self.assertEqual(result["answer"], "")
                self.assertEqual(result["num_calls"], 1)
                self.assertEqual(result["total_tokens"], None if failure == "api" else 15)
                if failure == "provenance":
                    self.assertEqual(result["last_repl_code"], "llm_query(context['passages'][0]['text'])")
                else:
                    self.assertNotIn("last_repl_code", result)
        cleanup = DockerEnvironment.cleanup
        failed = False

        def fail_once(environment):
            nonlocal failed
            cleanup(environment)
            if not failed:
                failed = True
                raise RuntimeFailure("cleanup failed")

        self.models.count_tokens.side_effect = [count(10), count(8000)]
        self.models.generate_content.side_effect = [response("```repl\nx = llm_query('follow-up')\n```")]
        with patch.object(DockerEnvironment, "cleanup", fail_once):
            result = answer_question("Where?", PASSAGES)
        self.assertEqual(result["error_type"], "runtime")
        self.assertEqual(result["error"], "cleanup failed")
        self.assertEqual(result["num_calls"], 1)
        self.assertEqual(result["answer"], "")
        self.models.count_tokens.side_effect = None
        self.models.generate_content.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            answer_question("Where?", PASSAGES)
        self.assert_stopped()

    def test_question_deadline_includes_final_generation(self):
        def generate(**kwargs):
            if kwargs["contents"].endswith(FINAL_INSTRUCTION):
                time.sleep(2)
            return response("```repl\nanswer.update(content='Lima', ready=True)\n```")

        self.models.generate_content.side_effect = generate
        factory = lambda **kwargs: DockerRuntime(RuntimeConfig(question_timeout=0.3), **kwargs)
        with patch("methods.rlm.DockerRuntime", side_effect=factory):
            result = answer_question("Where?", PASSAGES)
        self.assertEqual(result["error_type"], "timeout")
        self.assertEqual(result["known_tokens"], 15)
        self.assertIsNone(result["total_tokens"])
        self.assertEqual(result["num_calls"], 2)
        self.assertTrue(result["calls"][-1]["final"])
        self.assertEqual(result["answer"], "")


if __name__ == "__main__":
    unittest.main()
