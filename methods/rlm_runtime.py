"""Run isolated Docker REPLs with JSON transport, bounded execution, and host-mediated model calls."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
import select
import signal
import subprocess
import threading
import time
import uuid

from llm_client import RunError
from methods.rlm_tracking import PassageTracker
from rlm.core.types import REPLResult, RLMChatCompletion, UsageSummary
from rlm.environments.base_env import IsolatedEnv


class RuntimeFailure(RunError):
    """Sandbox startup, transport or cleanup failed."""


class RuntimeDeadline(RuntimeFailure):
    """The code execution or overall question deadline expired."""


# Docker isolates this worker; all returned JSON is untrusted.
_WORKER = r'''
import contextlib, io, json, sys, traceback
wire_in, wire_out = sys.stdin, sys.stdout

def send(value):
    wire_out.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    wire_out.flush()

def request(kind, **values):
    send(dict(type=kind, **values))
    reply = json.loads(wire_in.readline())
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["response"]

def llm_query(prompt, model=None):
    return request("llm", prompt=prompt, model=model)

def llm_query_batched(prompts, model=None):
    return [llm_query(prompt, model) for prompt in prompts]

def rlm_query(instruction, context, model=None):
    return request("rlm", instruction=instruction, context=context, model=model)

def rlm_query_batched(queries, model=None):
    return [rlm_query(instruction, context, model) for instruction, context in queries]

def excerpt(id, field="text", start=0, end=None):
    return dict(id=id, field=field, start=start, end=end)

def compose(*parts):
    return {"parts": list(parts)}

def passage_ids(values):
    return {"ids": list(values)}

def show(*parts):
    displays.append(compose(*parts))
    print("\x1eDISPLAY:" + str(len(displays) - 1) + "\x1f")

class Output(io.StringIO):
    def write(self, value):
        room = max(0, 65536 - self.tell())
        super().write(value[:room])
        return len(value)

scope = {"__name__": "__main__", "answer": {"content": "", "ready": False}}
def SHOW_VARS():
    return {k: type(v).__name__ for k, v in scope.items() if not k.startswith("_")}
helpers = dict(llm_query=llm_query, llm_query_batched=llm_query_batched,
               rlm_query=rlm_query, rlm_query_batched=rlm_query_batched,
               SHOW_VARS=SHOW_VARS, excerpt=excerpt, compose=compose, show=show,
               passage_ids=passage_ids)
tracking = False
send({"type": "ready"})
for line in wire_in:
    message = json.loads(line)
    if message["type"] == "context":
        scope["context"] = message["context"]
        tracking = message.get("tracking", False)
        send({"type": "loaded"})
        continue
    scope.update(helpers)
    out, err = Output(), Output()
    displays = []
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            exec(message["code"], scope, scope)
        except BaseException:
            traceback.print_exc()
    answer = scope.get("answer")
    final = answer.get("content", "") if isinstance(answer, dict) and answer.get("ready") else None
    if final is not None and not tracking:
        final = str(final)
    send({"type": "result", "stdout": out.getvalue(), "stderr": err.getvalue(),
          "displays": displays, "locals": {k: type(v).__name__ for k, v in list(scope.items())[:128]
                     if not k.startswith("_") and k not in helpers}, "final_answer": final})
'''


@dataclass(frozen=True)
class RuntimeConfig:
    """Bound code time excluding model calls, root-completion time including them, and cleanup time separately."""
    image: str = "python:3.11-slim"
    code_timeout: float = 10.0
    question_timeout: float = 120.0
    cleanup_timeout: float = 5.0
    max_frame_bytes: int = 1024 * 1024

    def __post_init__(self):
        if not self.image or self.image.startswith("-"):
            raise ValueError("A trusted local Docker image is required")
        for value in (self.code_timeout, self.question_timeout, self.cleanup_timeout):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Timeouts must be finite and positive")
        if self.max_frame_bytes < 1024:
            raise ValueError("Frame limit must be at least 1024 bytes")


def container_command(config: RuntimeConfig, name: str) -> list[str]:
    """No shell, published ports, credentials, host mounts or Docker socket."""
    return [
        "docker", "run", "--rm", "--interactive", "--pull=never", "--name", name,
        "--network=none", "--ipc=none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--user=65534:65534",
        "--pids-limit=32", "--memory=256m", "--memory-swap=256m", "--cpus=1",
        "--tmpfs=/tmp:rw,noexec,nosuid,size=16m", "--workdir=/tmp",
        "--entrypoint=/usr/bin/env", config.image,
        "-i", "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/tmp",
        "python", "-I", "-u", "-c", _WORKER,
    ]


class DockerRuntime:
    """Create fresh root and child containers under one POSIX main-thread completion deadline."""
    def __init__(self, config: RuntimeConfig | None = None, *, tracker=None):
        self.tracker = tracker
        self.config = config or RuntimeConfig()
        self._active = False
        self._expired = False
        self._environments = []

    @contextmanager
    def question_scope(self, backend):
        if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
            raise RuntimeFailure("DockerRuntime requires the POSIX main thread")
        if self._active or signal.getitimer(signal.ITIMER_REAL)[0] != 0:
            raise RuntimeFailure("DockerRuntime cannot share an active question or alarm")
        if self.tracker is not None or isinstance(backend.provenance, PassageTracker):
            if backend.provenance is not self.tracker:
                raise RuntimeFailure("Runtime and backend must use the same tracker")
            self.tracker.bind(backend)
            self.tracker.start_question()
        old_handler = signal.getsignal(signal.SIGALRM)
        self._active, self._expired = True, False
        self._environments = []

        def expired(signum, frame):
            self._expired = True
            raise RuntimeDeadline("RLM question deadline exceeded")

        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, self.config.question_timeout)
        try:
            try:
                yield
                if self._expired:
                    raise RuntimeDeadline("RLM question deadline exceeded")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                # Retry interrupted cleanup for every container, even if one removal fails.
                failures = []
                for environment in reversed(self._environments):
                    try:
                        environment.cleanup()
                    except RuntimeFailure as exc:
                        failures.append(exc)
                if failures:
                    raise RuntimeFailure("Docker cleanup failed; containers may remain: " +
                                         ", ".join(e.name for e in self._environments if not e._cleaned) +
                                         "; " + "; ".join(str(exc) for exc in failures)) from failures[0]
        except BaseException as exc:
            if self._expired or isinstance(exc, RuntimeDeadline):
                # Reconcile interrupted bookkeeping while preserving unknown usage.
                totals = [call.get("total_tokens") for call in backend.run.calls]
                backend.run.unknown |= any(total is None for total in totals)
                backend.run.used = sum(total for total in totals
                                       if isinstance(total, int) and total >= 0)
                backend.run.error_type = "timeout"
                message = str(exc) if isinstance(exc, RuntimeDeadline) else "RLM question deadline exceeded"
                if isinstance(exc, RuntimeFailure) and not isinstance(exc, RuntimeDeadline):
                    message += "; " + str(exc)
                backend.run.error = message
                raise RuntimeDeadline(message) from exc
            if isinstance(exc, RuntimeFailure):
                backend.run.error_type, backend.run.error = "runtime", str(exc)
            raise
        finally:
            signal.signal(signal.SIGALRM, old_handler)
            self._active = False

    def __call__(self, *, context_payload, lm_handler, subcall_fn, depth):
        if not self._active:
            raise RuntimeFailure("Create environments inside SharedRunRLM.completion")
        environment = DockerEnvironment(self, lm_handler, subcall_fn, depth)
        self._environments.append(environment)  # Register before partial startup.
        environment.setup()
        environment.load_context(context_payload)
        return environment


class DockerEnvironment(IsolatedEnv):
    def __init__(self, runtime, lm_handler, subcall_fn, depth):
        super().__init__(depth=depth, max_concurrent_subcalls=1)
        self.runtime, self.handler, self.subcall = runtime, lm_handler, subcall_fn
        self.config = runtime.config
        self.name = "rlm-" + uuid.uuid4().hex
        self.process = None
        self._buffer = bytearray()
        self._cleaned = False
        self._started = False
        self._literals = frozenset()

    def setup(self):
        self._started = True
        try:
            self.process = subprocess.Popen(container_command(self.config, self.name),
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=subprocess.STDOUT, bufsize=0)
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
            if self._receive(time.monotonic() + self.config.question_timeout) != {"type": "ready"}:
                raise RuntimeFailure("Unexpected Docker worker startup response")
        except OSError as exc:
            raise RuntimeFailure("Docker could not start; check the CLI, daemon and local image") from exc

    def _wait(self, read, end):
        remaining = end - time.monotonic()
        if remaining <= 0:
            raise RuntimeDeadline("RLM code execution deadline exceeded")
        ready = select.select([self.process.stdout] if read else [],
                              [] if read else [self.process.stdin], [], remaining)
        if not (ready[0] if read else ready[1]):
            raise RuntimeDeadline("RLM code execution deadline exceeded")

    def _send(self, value, end):
        payload = (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode()
        if len(payload) > self.config.max_frame_bytes:
            raise RuntimeFailure("Sandbox input exceeds the JSON frame limit")
        pending = memoryview(payload)
        while pending:
            self._wait(False, end)
            try:
                size = os.write(self.process.stdin.fileno(), pending)
            except BlockingIOError:
                continue
            except OSError as exc:
                raise RuntimeFailure("Docker worker input closed") from exc
            pending = pending[size:]

    def _receive(self, end):
        while b"\n" not in self._buffer:
            self._wait(True, end)
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeFailure("Docker worker stopped; check the daemon and local image")
            self._buffer.extend(chunk)
            if len(self._buffer) > self.config.max_frame_bytes:
                raise RuntimeFailure("Sandbox output exceeds the JSON frame limit")
        line, _, rest = self._buffer.partition(b"\n")
        self._buffer = bytearray(rest)
        try:
            data = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise RuntimeFailure("Invalid sandbox JSON response") from exc
        if not isinstance(data, dict):
            raise RuntimeFailure("Sandbox response must be a JSON object")
        return data

    def load_context(self, context_payload):
        end = time.monotonic() + self.config.code_timeout
        self._send({"type": "context", "context": context_payload,
                    "tracking": self.runtime.tracker is not None}, end)
        if self._receive(end) != {"type": "loaded"}:
            raise RuntimeFailure("Sandbox context was not acknowledged")

    def _model_request(self, frame):
        # Container requests select prompt data only; host configuration stays fixed.
        if frame.get("model") not in (None, self.handler.default_client.model_name):
            raise RuntimeFailure("Sandbox model override is forbidden")
        tracker = self.runtime.tracker
        if tracker is not None:
            frame = dict(frame)
            if frame["type"] == "rlm":
                frame["instruction"] = tracker.render(frame.get("instruction"), self._literals)
                frame["context"] = tracker.render(frame.get("context"), self._literals)
            else:
                frame["prompt"] = tracker.render(frame.get("prompt"), self._literals)
        if frame["type"] == "rlm":
            if not isinstance(frame.get("instruction"), str) or not isinstance(frame.get("context"), (str, list, dict)):
                raise RuntimeFailure("Invalid recursive request")
            return self.subcall(frame["instruction"], frame["context"], frame.get("model"))
        if not isinstance(frame.get("prompt"), (str, list, dict)):
            raise RuntimeFailure("Invalid model prompt")
        started = time.perf_counter()
        response = self.handler.completion(frame["prompt"])
        client = self.handler.default_client
        return RLMChatCompletion(root_model=client.model_name, prompt=frame["prompt"],
                                 response=response, execution_time=time.perf_counter() - started,
                                 usage_summary=UsageSummary({client.model_name: client.get_last_usage()}))

    def execute_code(self, code):
        if self._cleaned or not isinstance(code, str):
            raise RuntimeFailure("Sandbox is closed or code is not text")
        tracker = self.runtime.tracker
        if tracker is not None:
            self._literals = tracker.code_literals(code)
        started = time.monotonic()
        end = started + self.config.code_timeout
        calls = []
        try:
            self._send({"type": "execute", "code": code}, end)
            while True:
                frame = self._receive(end)
                kind = frame.get("type")
                if kind in ("llm", "rlm"):
                    host_started = time.monotonic()
                    completion = self._model_request(frame)
                    calls.append(completion)
                    if tracker is not None:
                        tracker.approve(completion.response)
                    end += time.monotonic() - host_started
                    self._send({"response": completion.response}, end)
                elif kind == "result":
                    if (not isinstance(frame.get("stdout"), str) or
                            not isinstance(frame.get("stderr"), str) or
                            not isinstance(frame.get("locals"), dict) or
                            not all(isinstance(k, str) and isinstance(v, str) for k, v in frame["locals"].items()) or
                            (tracker is None and frame.get("final_answer") is not None and
                             not isinstance(frame["final_answer"], str))):
                        raise RuntimeFailure("Malformed sandbox result")
                    if tracker is not None:
                        frame["stdout"], frame["final_answer"] = tracker.result(frame, self._literals)
                        frame["locals"] = {}  # Dynamic names can contain corpus text.
                    return REPLResult(stdout=frame["stdout"], stderr=frame["stderr"],
                                      locals=frame["locals"], final_answer=frame.get("final_answer"),
                                      execution_time=time.monotonic() - started, rlm_calls=calls)
                else:
                    raise RuntimeFailure("Unsupported sandbox operation")
        except BaseException:
            self.cleanup()
            raise

    def _remove_container(self):
        """Wait out Docker's --rm race, without mistaking daemon errors for absence."""
        end = time.monotonic() + self.config.cleanup_timeout
        last_error = "Docker removal did not finish"
        while True:
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise RuntimeFailure(last_error)
            result = subprocess.run(["docker", "rm", "--force", self.name],
                                    capture_output=True, text=True, timeout=remaining)
            if result.returncode == 0:
                return
            last_error = (result.stderr.strip() or f"Docker rm exited {result.returncode}")[:1000]
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise RuntimeFailure(last_error)
            # Confirm absence because automatic removal can race with docker rm.
            inspected = subprocess.run(
                ["docker", "container", "inspect", "--format", "{{.Id}}", self.name],
                capture_output=True, text=True, timeout=remaining)
            if inspected.returncode:
                diagnostic = inspected.stderr.strip()
                if "No such container" in diagnostic or "No such object" in diagnostic:
                    return
                raise RuntimeFailure(last_error + "; cannot verify removal: " +
                                     (diagnostic or f"inspect exited {inspected.returncode}")[:1000])
            # Retry pending removal within the original cleanup deadline.
            time.sleep(min(0.05, max(0, end - time.monotonic())))

    def cleanup(self):
        if self._cleaned:
            return
        failures = []
        # Reap the client before removal to prevent a late container startup.
        if self.process is not None:
            try:
                if self.process.poll() is None:
                    self.process.kill()
                self.process.wait(timeout=self.config.cleanup_timeout)
            except (OSError, subprocess.TimeoutExpired) as exc:
                failures.append(exc)
            finally:
                for stream in (self.process.stdin, self.process.stdout):
                    try:
                        stream.close()
                    except OSError as exc:
                        failures.append(exc)
        if self._started:
            try:
                self._remove_container()
            except (OSError, subprocess.TimeoutExpired, RuntimeFailure) as exc:
                failures.append(exc)
        if failures:
            details = "; ".join(str(exc) for exc in failures)
            raise RuntimeFailure(f"Docker cleanup failed for {self.name}: {details}") from failures[0]
        self._cleaned = True
