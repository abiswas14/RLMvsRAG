"""Test lifecycle behavior with trusted local fixtures and isolation with opt-in Docker checks."""
import json
import os
import shutil
import signal
import subprocess
import sys
import textwrap
import time
import unittest
from unittest.mock import Mock, patch

from google.genai import types
from rlm.core.lm_handler import LMHandler

from llm_client import GeminiRun
from methods.rlm import answer_question, SharedRunBackend, SharedRunRLM
from methods.rlm_tracking import PassageTracker
from methods.rlm_runtime import (
    DockerRuntime, RuntimeConfig, RuntimeDeadline, _WORKER,
)


_CONTAINER_BOUNDARY_CODE = textwrap.dedent("""\
    import os, socket
    assert not any('KEY' in key or 'TOKEN' in key for key in os.environ)
    assert not os.path.exists('/var/run/docker.sock')
    s = socket.socket(); s.settimeout(0.3)
    try:
        s.connect(('1.1.1.1', 443))
    except OSError:
        show('network blocked')
    else:
        raise AssertionError('network available')
    finally:
        s.close()
    value = 41
    show(llm_query('mock only'))
    """)


def response(text="mock answer"):
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]))],
        model_version="mock",
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=10, candidates_token_count=5, total_token_count=15),
    )


class RunFixture(unittest.TestCase):
    def setUp(self):
        self.dotenv = patch("llm_client.load_dotenv")
        self.dotenv.start()
        self.addCleanup(self.dotenv.stop)
        self.native = patch("google.genai.Client", side_effect=AssertionError("No live client"))
        self.native.start()
        self.addCleanup(self.native.stop)
        self.models = Mock()
        self.models.count_tokens.return_value = types.CountTokensResponse(total_tokens=10)
        self.models.generate_content.return_value = response()
        self.run = GeminiRun(client=Mock(models=self.models))
        self.tracker = PassageTracker([])
        self.backend = SharedRunBackend(self.run, self.tracker)

    def environment(self, runtime, payload="context"):
        return runtime(context_payload=payload, lm_handler=LMHandler(self.backend),
                       subcall_fn=Mock(side_effect=AssertionError("unexpected recursion")), depth=1)


class OfflineRuntimeTests(RunFixture):
    def setUp(self):
        super().setUp()
        self.processes = []
        real_popen = subprocess.Popen

        def trusted_worker(command, **kwargs):
            self.assertEqual(command[:2], ["docker", "run"])
            proc = real_popen([sys.executable, "-I", "-u", "-c", _WORKER], **kwargs)
            self.processes.append(proc)
            return proc

        self.popen = patch("methods.rlm_runtime.subprocess.Popen", side_effect=trusted_worker)
        self.popen.start()
        self.addCleanup(self.popen.stop)
        self.remove = patch("methods.rlm_runtime.subprocess.run", return_value=
                            subprocess.CompletedProcess([], 0, "", ""))
        self.remove_mock = self.remove.start()
        self.addCleanup(self.remove.stop)
        self.addCleanup(self.assert_processes_stopped)

    def assert_processes_stopped(self):
        for proc in self.processes:
            try:
                self.assertIsNotNone(proc.poll(), "orphan worker process")
                self.assertTrue(proc.stdin.closed)
                self.assertTrue(proc.stdout.closed)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

    def test_context_state_and_fresh_question(self):
        names = []
        for iteration in range(2):
            self.run = GeminiRun(client=Mock(models=self.models))
            self.tracker = PassageTracker([])
            self.backend = SharedRunBackend(self.run, self.tracker)
            runtime = DockerRuntime(tracker=self.tracker)
            with runtime.question_scope(self.backend):
                env = self.environment(runtime, {"question": "Q", "passages": []})
                names.append(env.name)
                first = env.execute_code("assert 'value' not in globals(); value = 41; show('fresh')")
                self.assertEqual(first.stdout, "fresh\n")
                result = env.execute_code("assert context['question'] == 'Q'; show('Q'); assert value + 1 == 42; answer.update(content='42', ready=True)")
                self.assertEqual(result.stdout, "Q\n")
                self.assertEqual(result.final_answer, "42")
            env.cleanup()  # Idempotent.
        self.assertNotEqual(*names)
        self.assertEqual(self.remove_mock.call_count, 2)

    def test_infinite_code_is_killed_and_completed_usage_survives(self):
        self.models.generate_content.return_value = response("```repl\nwhile True: pass\n```")
        runtime = DockerRuntime(RuntimeConfig(code_timeout=0.15, question_timeout=3), tracker=self.tracker)
        started = time.monotonic()
        with self.assertRaises(RuntimeDeadline), runtime.question_scope(self.backend):
            SharedRunRLM(self.backend, runtime=runtime).completion("context")
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(self.run.result()["total_tokens"], 15)
        self.assertEqual(self.run.result()["error_type"], "timeout")
        self.assertEqual(self.remove_mock.call_count, 1)

    def test_question_deadline_interrupts_root_generation_and_retains_usage(self):
        self.backend.completion("completed")
        self.models.generate_content.side_effect = lambda **kwargs: time.sleep(10)
        runtime = DockerRuntime(RuntimeConfig(question_timeout=0.15), tracker=self.tracker)
        with self.assertRaises(RuntimeDeadline), runtime.question_scope(self.backend):
            SharedRunRLM(self.backend, runtime=runtime).completion("context")
        result = self.run.result()
        self.assertEqual(result["known_tokens"], 15)
        self.assertIsNone(result["total_tokens"])
        self.assertEqual(result["num_calls"], 2)
        self.assertEqual(result["error_type"], "timeout")
        self.assertEqual(result["calls"][0]["total_tokens"], 15)

    def test_cleanup_waits_for_automatic_removal(self):
        removing = subprocess.CompletedProcess([], 1, "", "removal of container is already in progress")
        present = subprocess.CompletedProcess([], 0, "container-id\n", "")
        absent = subprocess.CompletedProcess([], 1, "", "Error: No such object: container")
        self.remove_mock.side_effect = [removing, present, removing, absent]
        runtime = DockerRuntime(tracker=self.tracker)
        with runtime.question_scope(self.backend):
            env = self.environment(runtime)
        self.assertTrue(env._cleaned)
        commands = [call.args[0] for call in self.remove_mock.call_args_list]
        self.assertEqual(commands, [
            ["docker", "rm", "--force", env.name],
            ["docker", "container", "inspect", "--format", "{{.Id}}", env.name],
        ] * 2)

    def test_question_timeout_preserves_cleanup_failure_details(self):
        self.remove_mock.side_effect = subprocess.TimeoutExpired("docker rm", 0.01)
        runtime = DockerRuntime(tracker=self.tracker)
        with self.assertRaises(RuntimeDeadline) as raised:
            with runtime.question_scope(self.backend):
                env = self.environment(runtime)
                signal.raise_signal(signal.SIGALRM)
        message = str(raised.exception)
        self.assertIn("question deadline exceeded", message)
        self.assertIn("containers may remain", message)
        self.assertIn(env.name, message)
        self.assertEqual(self.run.result()["error"], message)
        self.assertEqual(self.run.result()["error_type"], "timeout")

@unittest.skipUnless(os.getenv("RLM_DOCKER_TESTS") == "1", "set RLM_DOCKER_TESTS=1 for actual Docker isolation tests")
class DockerIntegrationTests(RunFixture):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("docker"):
            raise unittest.SkipTest("Docker CLI is unavailable")
        try:
            subprocess.run(["docker", "info"], capture_output=True, timeout=10, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise unittest.SkipTest("Docker daemon is unavailable") from exc
        try:
            subprocess.run(["docker", "image", "inspect", "python:3.11-slim"],
                           capture_output=True, timeout=10, check=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise unittest.SkipTest("Preloaded python:3.11-slim image is unavailable") from exc

    def assert_removed(self, name):
        result = subprocess.run(["docker", "inspect", name], capture_output=True, text=True, timeout=5)
        self.assertNotEqual(result.returncode, 0, "container remains after cleanup")
        self.assertTrue("No such object" in result.stderr or "No such container" in result.stderr,
                        f"Docker did not confirm removal: {result.stderr}")

    def test_container_boundary_state_and_host_mediated_model(self):
        runtime = DockerRuntime(tracker=self.tracker)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "must-not-enter-container", "OPENAI_API_KEY": "secret"}):
            with runtime.question_scope(self.backend):
                env = self.environment(runtime, {"question": "Q", "passages": []})
                details = json.loads(subprocess.run(["docker", "inspect", env.name],
                                                   capture_output=True, text=True, timeout=5, check=True).stdout)[0]
                self.assertEqual(details["HostConfig"]["NetworkMode"], "none")
                self.assertTrue(all(mount["Type"] == "tmpfs" and mount["Destination"] == "/tmp"
                                    for mount in details["Mounts"]))
                self.assertTrue(details["HostConfig"]["ReadonlyRootfs"])
                self.assertEqual(details["Config"]["User"], "65534:65534")
                result = env.execute_code(_CONTAINER_BOUNDARY_CODE)
                self.assertEqual(result.stderr, "", result.stderr)
                self.assertIn("network blocked\nmock answer", result.stdout)
                host_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                hidden = env.execute_code(f"assert not os.path.exists({host_path!r}); show('False')")
                self.assertEqual(hidden.stderr, "", hidden.stderr)
                self.assertEqual(hidden.stdout, "False\n")
                result = env.execute_code("assert value + 1 == 42; answer.update(content='42', ready=True)")
                self.assertEqual(result.final_answer, "42")
            self.assert_removed(env.name)
        self.assertEqual(self.run.result()["total_tokens"], 15)

    def test_tracked_qa_history_and_final_answer(self):
        passages = [dict(id="p1", title="Title", text="Verified evidence")]
        tracker = PassageTracker(passages)
        runtime = DockerRuntime(tracker=tracker)
        self.models.generate_content.side_effect = [
            response("```repl\nshow(excerpt('p1', start=0, end=8))\n```"),
            response("```repl\nanswer.update(content='done', ready=True)\n```"),
            response("done"),
        ]
        with patch("methods.rlm.GeminiRun", return_value=self.run), \
                patch("methods.rlm.PassageTracker", return_value=tracker), \
                patch("methods.rlm.DockerRuntime", return_value=runtime):
            result = answer_question("Question", passages)
        self.assertEqual(result["answer"], "done")
        self.assertEqual(result["status"], "ok")
        self.assertEqual([call["passage_ids"] for call in result["calls"]], [[], ["p1"], []])
        self.assertEqual(result["accessed_passages"], ["p1"])
        self.assertTrue(result["calls"][-1]["final"])
        for env in runtime._environments:
            self.assert_removed(env.name)

    def test_infinite_loop_and_descendants_are_removed(self):
        runtime = DockerRuntime(RuntimeConfig(code_timeout=0.5, question_timeout=10), tracker=self.tracker)
        with self.assertRaises(RuntimeDeadline):
            with runtime.question_scope(self.backend):
                env = self.environment(runtime)
                env.execute_code("import subprocess; subprocess.Popen(['python', '-c', 'while True: pass']);\nwhile True: pass")
        self.assert_removed(env.name)

if __name__ == "__main__":
    unittest.main()
