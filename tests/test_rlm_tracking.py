"""Offline source/protocol tests; the subprocess fixture is NOT a sandbox test."""
import json
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from google.genai import types
from rlm.core.lm_handler import LMHandler
from rlm.core.types import REPLResult, RLMIteration, CodeBlock
from rlm.utils.parsing import format_iteration

from llm_client import BudgetExhausted, GeminiRun
from methods.rlm import SharedRunBackend, SharedRunRLM, serialize_prompt
from methods.rlm_runtime import DockerRuntime, _WORKER
from methods.rlm_tracking import PassageTracker, ProvenanceError

PASSAGES = [
    {'id': 'p1', 'title': 'A title', 'text': 'North café\nwas founded in 1832.'},
    {'id': 'p2', 'title': 'B title', 'text': 'South research station opened in 1980.'},
]


def excerpt(pid='p1', start=0, end=None, field='text'):
    return dict(id=pid, field=field, start=start, end=end)


def response(text='model answer'):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]))],
        model_version='mock', usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=5, total_token_count=15))


def formatted(stdout, limit=20000, other=None):
    blocks = [CodeBlock(code='show(...)', result=REPLResult(stdout=text, stderr='', locals={}))
              for text in ([stdout] if other is None else [stdout, other])]
    iteration = RLMIteration(prompt=[], response='model code', code_blocks=blocks)
    return format_iteration(iteration, max_character_length=limit)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tracker = PassageTracker(PASSAGES)
        self.models = Mock()
        self.models.count_tokens.return_value = types.CountTokensResponse(total_tokens=10)
        self.models.generate_content.return_value = response()
        with patch('llm_client.load_dotenv'):
            self.run = GeminiRun(1000, client=Mock(models=self.models), final_reserve=20)
        self.backend = SharedRunBackend(self.run, tracker=self.tracker)


class TrackerTests(Fixture):
    def test_slices_composition_unicode_and_repeated_history(self):
        text = self.tracker.render({'parts': ['Evidence: ', excerpt(start=6, end=10),
                                               '\n', excerpt('p2', end=5), excerpt(field='title')]},
                                   {'Evidence: '})
        history = [{'role': 'user', 'content': text}]
        self.backend.completion(history)
        self.backend.completion(history + [{'role': 'assistant', 'content': 'next'}])
        self.assertEqual(self.run.result()['accessed_passages'], ['p1', 'p2'])
        self.assertEqual(self.run.calls[0]['passage_spans'], [
            dict(id='p1', field='text', start=6, end=10),
            dict(id='p2', field='text', start=0, end=5),
            dict(id='p1', field='title', start=0, end=7)])
        self.assertEqual(self.run.calls[0]['passage_spans'], self.run.calls[1]['passage_spans'])
        self.assertIn('café', json.loads(self.models.generate_content.call_args.kwargs['contents'])[0]['content'])

    def test_sdk_truncation_counts_only_visible_source(self):
        text = self.tracker.render(excerpt(start=6))
        start = text.index('⟧') + 1
        # SDK prepends one newline to stdout before truncating.
        for limit, expected in [(start - 4, []), (start + 1, []), (start + 3, ['p1']), (1000, ['p1'])]:
            with self.subTest(limit=limit):
                self.assertEqual(self.tracker(serialize_prompt(formatted(text, limit))), expected)
        self.tracker(serialize_prompt(formatted(text, start + 3)))
        self.assertEqual(self.tracker.request_spans, [dict(id='p1', field='text', start=6, end=8)])
        self.assertEqual(self.tracker(serialize_prompt(formatted(text, len(text) - 5))), ['p1'])

        tracker = PassageTracker([dict(id='p', title='', text='... + [123 chars...] real evidence' * 100)])
        text = tracker.render(excerpt('p'))
        start = text.index('⟧') + 1
        self.assertEqual(tracker(serialize_prompt(formatted(text, start + 1))), [])
        self.assertEqual(tracker(serialize_prompt(formatted(text, start + 60))), ['p'])
        self.assertEqual(tracker.request_spans[0]['end'], 59)

        tracker = PassageTracker([dict(id='p1', title='', text='x' * 25000), PASSAGES[1]])
        one = tracker.render(excerpt('p1'))
        two = tracker.render(excerpt('p2'))
        self.assertEqual(tracker(serialize_prompt(formatted(one + two))), ['p1'])
        self.assertLess(tracker.request_spans[0]['end'], 20000)
        self.assertEqual(tracker(serialize_prompt(formatted(one, other=two))), ['p1', 'p2'])

    def test_invalid_provenance_is_rejected_before_model_calls(self):
        with self.assertRaises(ValueError):
            PassageTracker(PASSAGES + [PASSAGES[0]])
        bad = [excerpt('unknown'), excerpt(start=-1), excerpt(start=True), excerpt(end=10000),
               excerpt(field=[]), dict(excerpt(), text='forged'), {'parts': 'bad'},
               {'ids': ['unknown']}, {'id': 'p1'}, {'parts': [123]},
               {'question': 'Q', 'passages': [dict(PASSAGES[0], text='forged')]}]
        for value in bad:
            with self.subTest(value=value), self.assertRaises(ProvenanceError):
                PassageTracker(PASSAGES).render(value)

        text = self.tracker.render(excerpt())
        with self.assertRaises(ProvenanceError):
            self.backend.completion(text.replace('North', 'False', 1))
        with self.assertRaises(ProvenanceError):
            self.backend.completion('later')
        self.assertEqual(self.run.result()['error_type'], 'provenance')
        self.assertEqual(self.run.result()['accessed_passages'], [])
        self.models.count_tokens.assert_not_called()
        self.models.generate_content.assert_not_called()

    def test_budget_rejected_prompt_is_not_accessed(self):
        self.run.budget = 5
        with self.assertRaises(BudgetExhausted):
            self.backend.completion(self.tracker.render(excerpt()))
        self.assertEqual(self.run.result()['accessed_passages'], [])
        self.assertEqual(self.run.calls, [])

class TrackedRuntimeTests(Fixture):
    # Real SDK/transport, but ONLY fixed trusted test scripts execute on host.
    def setUp(self):
        super().setUp()
        real_popen = subprocess.Popen
        self.processes = []
        def fixture(command, **kwargs):
            proc = real_popen([sys.executable, '-I', '-u', '-c', _WORKER], **kwargs)
            self.processes.append(proc)
            return proc
        self.popen = patch('methods.rlm_runtime.subprocess.Popen', side_effect=fixture)
        self.popen.start()
        self.addCleanup(self.popen.stop)
        self.remove = patch('methods.rlm_runtime.subprocess.run', return_value=
                            subprocess.CompletedProcess([], 0, '', ''))
        self.remove.start()
        self.addCleanup(self.remove.stop)
        self.addCleanup(self.assert_closed)
        self.runtime = DockerRuntime(tracker=self.tracker)

    def assert_closed(self):
        for process in self.processes:
            self.assertIsNotNone(process.poll())
            self.assertTrue(process.stdin.closed)
            self.assertTrue(process.stdout.closed)

    def env(self):
        return self.runtime(context_payload={'question': 'Q', 'passages': PASSAGES},
                            lm_handler=LMHandler(self.backend), subcall_fn=Mock(), depth=1)

    def test_local_search_id_only_output_then_tracked_stdout(self):
        with self.runtime.question_scope(self.backend):
            env = self.env()
            local = env.execute_code("hits = [p['id'] for p in context['passages'] if 'North' in p['text']]")
            self.assertEqual(local.stdout, '')
            self.assertEqual(local.locals, {})
            ids = env.execute_code('show(passage_ids(hits))')
            self.backend.completion(formatted(ids.stdout))
            self.assertEqual(self.run.calls[0]['passage_ids'], [])
            result = env.execute_code("show(compose('Evidence: ', excerpt(hits[0], start=6, end=10)))")
            self.backend.completion(formatted(result.stdout))
        self.assertEqual(self.run.calls[1]['passage_ids'], ['p1'])
        self.assertEqual(self.run.result()['accessed_passages'], ['p1'])

    def test_untracked_output_is_discarded_and_model_sinks_remain_fail_closed(self):
        scripts = [(True, "print(context['passages'][0]['text'])"),
                   (False, "llm_query(context['passages'][0]['text'])"),
                   (False, "rlm_query(context['passages'][0]['text'], 'context')"),
                   (False, "answer.update(content=context['passages'][0]['text'], ready=True)"),
                   (True, "raise ValueError(context['passages'][0]['text'])"),
                   (True, "show(excerpt('p1')); print('raw')")]
        for recoverable, code in scripts:
            with self.subTest(code=code):
                tracker = PassageTracker(PASSAGES)
                with patch('llm_client.load_dotenv'):
                    run = GeminiRun(client=Mock(models=self.models))
                backend = SharedRunBackend(run, tracker=tracker)
                runtime = DockerRuntime(tracker=tracker)
                with runtime.question_scope(backend):
                    env = runtime(context_payload={'passages': PASSAGES}, lm_handler=LMHandler(backend),
                                  subcall_fn=Mock(), depth=1)
                    if recoverable:
                        result = env.execute_code(code)
                        self.assertEqual(result.stdout, '')
                        self.assertIsNone(result.final_answer)
                        self.assertIn('Inspection output discarded:', result.stderr)
                        self.assertNotIn(PASSAGES[0]['text'], result.stderr)
                        self.assertIsNone(run.error_type)
                        self.assertIsNone(backend._failure)
                        self.assertIn(PASSAGES[0]['text'], env.execute_code("show(excerpt('p1'))").stdout)
                    else:
                        with self.assertRaises(ProvenanceError):
                            env.execute_code(code)
                        self.assertEqual(run.error_type, 'provenance')
                self.assertEqual(run.result()['accessed_passages'], [])
        self.models.generate_content.assert_not_called()

    def test_direct_batched_and_leaf_calls_share_ledger(self):
        self.models.generate_content.side_effect = [
            response("```repl\na = llm_query_batched([compose('Summarize ', excerpt('p1', end=5)), compose('Summarize ', excerpt('p2'))])\nb = rlm_query('Extract', compose(excerpt('p1', field='title')))\nanswer.update(content=b, ready=True)\n```"),
            response('first'), response('second'), response('leaf')]
        with self.runtime.question_scope(self.backend):
            result = SharedRunRLM(self.backend, self.runtime, max_depth=1).completion(
                {'question': 'Q', 'passages': PASSAGES}, root_prompt='Q')
        self.assertEqual(result.response, 'leaf')
        self.assertEqual([call['passage_ids'] for call in self.run.calls], [[], ['p1'], ['p2'], ['p1']])
        self.assertEqual(self.run.result()['total_tokens'], 60)

    def test_root_history_and_recursive_metadata_exposure(self):
        self.models.generate_content.side_effect = [
            response("```repl\nx = rlm_query('Inspect', compose(excerpt('p2')))\nshow(excerpt('p1'))\n```"),
            response("```repl\nshow(context)\n```"),
            response("```repl\nanswer.update(content='child done', ready=True)\n```"),
            response("```repl\nshow('continue')\n```"),
            response("```repl\nanswer.update(content='done', ready=True)\n```")]
        with self.runtime.question_scope(self.backend):
            result = SharedRunRLM(self.backend, self.runtime, max_depth=2).completion(
                {'question': 'North', 'passages': PASSAGES}, root_prompt='North')
        self.assertEqual(result.response, 'done')
        self.assertEqual([call['passage_ids'] for call in self.run.calls], [[], [], ['p2'], ['p1'], ['p1']])
        self.assertEqual(self.run.result()['accessed_passages'], ['p2', 'p1'])

if __name__ == '__main__':
    unittest.main()
