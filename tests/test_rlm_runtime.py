"""Offline lifecycle/protocol tests plus explicitly opted-in Docker isolation tests.

The offline transport fixture runs only fixed, trusted test code in a subprocess;
it is NOT an isolation test. Docker tests are the actual security verification.
"""
from concurrent.futures import ThreadPoolExecutor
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

from llm_client import GeminiRun, RunError
from methods.rlm_backend import SharedRunBackend, SharedRunRLM
from methods.rlm_runtime import (
    DockerRuntime, RuntimeConfig, RuntimeDeadline, RuntimeFailure, _WORKER,
    container_command,
)


_CONTAINER_BOUNDARY_CODE = textwrap.dedent("""\
    import os, socket
    assert not any('KEY' in key or 'TOKEN' in key for key in os.environ)
    assert not os.path.exists('/var/run/docker.sock')
    s = socket.socket(); s.settimeout(0.3)
    try:
        s.connect(('1.1.1.1', 443))
    except OSError:
        print('network blocked')
    else:
        raise AssertionError('network available')
    finally:
        s.close()
    value = 41
    print(llm_query('mock only'))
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
        self.backend = SharedRunBackend(self.run, provenance=lambda _: ())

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

    def test_docker_command_enforces_boundary(self):
        command = container_command(RuntimeConfig(), "rlm-test")
        for flag in ("--network=none", "--ipc=none", "--read-only", "--cap-drop=ALL",
                     "--security-opt=no-new-privileges", "--user=65534:65534",
                     "--pids-limit=32", "--memory=256m", "--memory-swap=256m", "--cpus=1",
                     "--pull=never", "--entrypoint=/usr/bin/env"):
            self.assertIn(flag, command)
        for forbidden in ("--volume", "-v", "--mount", "--env", "-e", "--publish", "--privileged", "--add-host"):
            self.assertNotIn(forbidden, command)
        self.assertEqual(command[command.index("python:3.11-slim") + 1:][:3],
                         ["-i", "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/tmp"])
        self.assertNotIn("docker.sock", " ".join(command))

    def test_config_validation(self):
        for value in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                RuntimeConfig(code_timeout=value)
        with self.assertRaises(ValueError):
            RuntimeConfig(image="--privileged")

    def test_docker_boundary_probe_compiles_without_docker(self):
        # The integration probe must parse before any imports/assertions run.
        # Compile only: executing its network checks on the host is not valid.
        compile(_CONTAINER_BOUNDARY_CODE, "<container boundary probe>", "exec")

    def test_context_state_errors_and_fresh_question(self):
        runtime = DockerRuntime()
        names = []
        for iteration in range(2):
            with runtime.question_scope(self.backend):
                env = self.environment(runtime, {"question": "Q", "passages": []})
                names.append(env.name)
                first = env.execute_code("print('value' in globals()); value = 41")
                self.assertEqual(first.stdout, "False\n")
                error = env.execute_code("raise ValueError('test error')")
                self.assertIn("ValueError: test error", error.stderr)
                result = env.execute_code("print(context['question']); answer.update(content=str(value + 1), ready=True)")
                self.assertEqual(result.stdout, "Q\n")
                self.assertEqual(result.final_answer, "42")
            env.cleanup()  # Idempotent.
        self.assertNotEqual(*names)
        self.assertEqual(self.remove_mock.call_count, 2)

    def test_real_adapter_root_child_leaf_use_same_run(self):
        self.models.generate_content.side_effect = [
            response("```repl\nx = rlm_query('child task', 'child context')\nanswer.update(content=x, ready=True)\n```"),
            response("```repl\nx = llm_query_batched(['first', 'second'])\ny = rlm_query('leaf task', 'leaf context')\nanswer.update(content=x[0] + ':' + y, ready=True)\n```"),
            response("one"), response("two"), response("leaf"),
        ]
        runtime = DockerRuntime()
        result = SharedRunRLM(self.backend, environment_factory=runtime, max_depth=2).completion(
            {"question": "Q", "passages": []}, root_prompt="Q")
        self.assertEqual(result.response, "one:leaf")
        self.assertEqual(self.run.result()["num_calls"], 5)
        self.assertEqual(self.run.result()["total_tokens"], 75)
        self.assertEqual(len(self.processes), 2)
        self.assertEqual(self.remove_mock.call_count, 2)
        self.assertTrue(all(not call["final"] for call in self.run.calls))

    def test_infinite_code_is_killed_and_completed_usage_survives(self):
        self.models.generate_content.return_value = response("```repl\nwhile True: pass\n```")
        runtime = DockerRuntime(RuntimeConfig(code_timeout=0.15, question_timeout=3))
        started = time.monotonic()
        with self.assertRaises(RuntimeDeadline):
            SharedRunRLM(self.backend, environment_factory=runtime).completion("context")
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(self.run.result()["total_tokens"], 15)
        self.assertEqual(self.run.result()["error_type"], "timeout")
        self.assertEqual(self.remove_mock.call_count, 1)

    def test_question_deadline_interrupts_root_generation_and_retains_usage(self):
        self.backend.completion("completed")
        self.models.generate_content.side_effect = lambda **kwargs: time.sleep(10)
        runtime = DockerRuntime(RuntimeConfig(question_timeout=0.15))
        with self.assertRaises(RuntimeDeadline):
            SharedRunRLM(self.backend, environment_factory=runtime).completion("context")
        result = self.run.result()
        self.assertEqual(result["known_tokens"], 15)
        self.assertIsNone(result["total_tokens"])
        self.assertEqual(result["num_calls"], 2)
        self.assertEqual(result["error_type"], "timeout")
        self.assertEqual(result["calls"][0]["total_tokens"], 15)

    def test_question_deadline_during_count_preserves_known_usage(self):
        self.backend.completion("completed")
        self.models.count_tokens.side_effect = lambda **kwargs: time.sleep(10)
        runtime = DockerRuntime(RuntimeConfig(question_timeout=0.15))
        with self.assertRaises(RuntimeDeadline):
            SharedRunRLM(self.backend, environment_factory=runtime).completion("context")
        result = self.run.result()
        self.assertEqual(result["total_tokens"], 15)
        self.assertEqual(result["num_calls"], 1)
        self.assertEqual(result["error_type"], "timeout")

    def test_timeout_reconciles_interrupted_response_bookkeeping(self):
        self.backend.completion("completed")
        # Model the two narrow signal windows outside GeminiRun's provider try:
        # an appended attempt without a response; a recorded total before used.
        for total, unknown in ((None, True), (7, False)):
            self.run.calls = [dict(total_tokens=15), dict(total_tokens=total)]
            self.run.used, self.run.unknown = 15, False
            runtime = DockerRuntime()
            with self.assertRaises(RuntimeDeadline):
                with runtime.question_scope(self.backend):
                    raise RuntimeDeadline("interrupted bookkeeping")
            self.assertEqual(self.run.result()["known_tokens"], 15 + (total or 0))
            self.assertEqual(self.run.unknown, unknown)
        self.run.unknown = True  # A prior ambiguous attempt must stay unknown.
        with self.assertRaises(RuntimeDeadline):
            with DockerRuntime().question_scope(self.backend):
                raise RuntimeDeadline("later deadline")
        self.assertIsNone(self.run.result()["total_tokens"])

    def test_code_budget_excludes_host_calls_but_question_budget_does_not(self):
        def slow_response(**kwargs):
            time.sleep(0.2)
            return response()
        self.models.generate_content.side_effect = slow_response
        runtime = DockerRuntime(RuntimeConfig(code_timeout=0.1, question_timeout=2))
        with runtime.question_scope(self.backend):
            env = self.environment(runtime)
            self.assertEqual(env.execute_code("print(llm_query('hello'))").stdout, "mock answer\n")
        runtime = DockerRuntime(RuntimeConfig(code_timeout=1, question_timeout=0.1))
        with self.assertRaises(RuntimeDeadline):
            with runtime.question_scope(self.backend):
                self.environment(runtime).execute_code("llm_query('slow')")
        self.assertIsNone(self.run.result()["total_tokens"])

    def test_provider_error_closes_runtime_and_stops_dispatch(self):
        self.models.generate_content.side_effect = [response("```repl\nllm_query('child')\n```"), TimeoutError()]
        runtime = DockerRuntime()
        with self.assertRaises(RunError):
            SharedRunRLM(self.backend, environment_factory=runtime).completion("context")
        self.assertEqual(self.run.result()["known_tokens"], 15)
        self.assertEqual(self.models.generate_content.call_count, 2)
        self.assertEqual(self.remove_mock.call_count, 1)

    def test_untrusted_protocol_rejects_model_operation_and_oversized_output(self):
        for code in (
            "llm_query('x', model='other-provider')",
            "import os; os.write(1, b'{\"type\":\"host_exec\",\"code\":\"bad\"}\\n')",
            "import os; os.write(1, b'x' * 20000)",
        ):
            runtime = DockerRuntime(RuntimeConfig(max_frame_bytes=4096))
            with self.assertRaises(RuntimeFailure):
                with runtime.question_scope(self.backend):
                    self.environment(runtime).execute_code(code)
        self.models.generate_content.assert_not_called()

    def test_partial_startup_failure_cleans_client_and_container(self):
        with patch("methods.rlm_runtime.DockerEnvironment._receive", side_effect=RuntimeFailure("startup")):
            runtime = DockerRuntime()
            with self.assertRaises(RuntimeFailure):
                with runtime.question_scope(self.backend):
                    self.environment(runtime)
        self.assertEqual(self.remove_mock.call_count, 1)

    def test_cleanup_failure_is_reported_and_host_client_still_killed(self):
        self.remove_mock.side_effect = subprocess.TimeoutExpired("docker rm", 0.01)
        runtime = DockerRuntime(RuntimeConfig(cleanup_timeout=0.1))
        with self.assertRaisesRegex(RuntimeFailure, "containers may remain"):
            with runtime.question_scope(self.backend):
                self.environment(runtime)
        self.assertEqual(self.run.result()["error_type"], "runtime")

    def test_cleanup_waits_for_automatic_removal(self):
        removing = subprocess.CompletedProcess([], 1, "", "removal of container is already in progress")
        present = subprocess.CompletedProcess([], 0, "container-id\n", "")
        absent = subprocess.CompletedProcess([], 1, "", "Error: No such object: container")
        self.remove_mock.side_effect = [removing, present, removing, absent]
        runtime = DockerRuntime()
        with runtime.question_scope(self.backend):
            env = self.environment(runtime)
        self.assertTrue(env._cleaned)
        commands = [call.args[0] for call in self.remove_mock.call_args_list]
        self.assertEqual(commands, [
            ["docker", "rm", "--force", env.name],
            ["docker", "container", "inspect", "--format", "{{.Id}}", env.name],
        ] * 2)

    def test_cleanup_does_not_treat_daemon_failure_as_absence(self):
        self.remove_mock.return_value = subprocess.CompletedProcess(
            [], 1, "", "permission denied while trying to connect to the Docker daemon")
        runtime = DockerRuntime()
        with self.assertRaisesRegex(RuntimeFailure, "permission denied"):
            with runtime.question_scope(self.backend):
                env = self.environment(runtime)
        self.assertFalse(env._cleaned)
        self.assertIn("permission denied", self.run.result()["error"])
        self.assertIn(env.name, self.run.result()["error"])

    def test_cleanup_retry_uses_one_bounded_allowance(self):
        def stuck(command, **kwargs):
            if command[1] == "rm":
                return subprocess.CompletedProcess(command, 1, "", "container removal stalled")
            return subprocess.CompletedProcess(command, 0, "still-present\n", "")
        self.remove_mock.side_effect = stuck
        runtime = DockerRuntime(RuntimeConfig(cleanup_timeout=0.03))
        with runtime.question_scope(self.backend):
            env = self.environment(runtime)
            started = time.monotonic()
            with self.assertRaisesRegex(RuntimeFailure, "container removal stalled"):
                env.cleanup()
            self.assertLess(time.monotonic() - started, 0.5)
            self.assertFalse(env._cleaned)
            self.remove_mock.side_effect = None  # Let the root retry succeed.

    def test_question_timeout_preserves_cleanup_failure_details(self):
        self.remove_mock.side_effect = subprocess.TimeoutExpired("docker rm", 0.01)
        runtime = DockerRuntime()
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

    def test_cleanup_reaps_client_before_named_removal(self):
        runtime = DockerRuntime()
        with runtime.question_scope(self.backend):
            env = self.environment(runtime)
            def removed(command, **kwargs):
                self.assertIsNotNone(env.process.poll())
                self.assertTrue(env.process.stdin.closed)
                self.assertTrue(env.process.stdout.closed)
                self.assertEqual(command, ["docker", "rm", "--force", env.name])
                return subprocess.CompletedProcess(command, 0, "", "")
            self.remove_mock.side_effect = removed

    def test_reap_timeout_still_closes_pipes_and_attempts_removal(self):
        runtime = DockerRuntime()
        with self.assertRaises(RuntimeFailure):
            with runtime.question_scope(self.backend):
                env = self.environment(runtime)
                real_wait = env.process.wait
                calls = 0
                def wait(**kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        raise subprocess.TimeoutExpired("worker", 0.01)
                    return real_wait(**kwargs)
                with patch.object(env.process, "wait", side_effect=wait):
                    try:
                        env.cleanup()
                    finally:
                        self.assertTrue(env.process.stdin.closed)
                        self.assertTrue(env.process.stdout.closed)
                        self.assertEqual(self.remove_mock.call_count, 1)
        self.assertEqual(self.remove_mock.call_count, 2)

    def test_alarm_restoration_and_worker_thread_rejected(self):
        previous = signal.getsignal(signal.SIGALRM)
        with DockerRuntime().question_scope(self.backend):
            pass
        self.assertIs(signal.getsignal(signal.SIGALRM), previous)
        self.assertEqual(signal.getitimer(signal.ITIMER_REAL), (0.0, 0.0))
        signal.setitimer(signal.ITIMER_REAL, 10)
        try:
            with self.assertRaisesRegex(RuntimeFailure, "alarm"):
                with DockerRuntime().question_scope(self.backend):
                    pass
            self.assertGreater(signal.getitimer(signal.ITIMER_REAL)[0], 0)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        def in_thread():
            with DockerRuntime().question_scope(self.backend):
                pass
        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaisesRegex(RuntimeFailure, "main thread"):
                pool.submit(in_thread).result()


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
        runtime = DockerRuntime()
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
                hidden = env.execute_code(f"print(os.path.exists({host_path!r}))")
                self.assertEqual(hidden.stderr, "", hidden.stderr)
                self.assertEqual(hidden.stdout, "False\n")
                result = env.execute_code("answer.update(content=str(value + 1), ready=True)")
                self.assertEqual(result.final_answer, "42")
            self.assert_removed(env.name)
        self.assertEqual(self.run.result()["total_tokens"], 15)

    def test_infinite_loop_and_descendants_are_removed(self):
        runtime = DockerRuntime(RuntimeConfig(code_timeout=0.5, question_timeout=10))
        with self.assertRaises(RuntimeDeadline):
            with runtime.question_scope(self.backend):
                env = self.environment(runtime)
                env.execute_code("import subprocess; subprocess.Popen(['python', '-c', 'while True: pass']);\nwhile True: pass")
        self.assert_removed(env.name)

    def test_sdk_completion_and_error_cleanup(self):
        self.models.generate_content.return_value = response("```repl\nprint(llm_query('mock'))\nanswer.update(content='done', ready=True)\n```")
        self.models.generate_content.side_effect = [self.models.generate_content.return_value, response("child")]
        runtime = DockerRuntime()
        result = SharedRunRLM(self.backend, environment_factory=runtime).completion("context")
        self.assertEqual(result.response, "done")
        self.assertEqual(self.run.result()["total_tokens"], 30)
        for env in runtime._environments:
            self.assert_removed(env.name)


if __name__ == "__main__":
    unittest.main()
