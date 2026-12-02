"""OnCue's single-request LFM3 harness for Windows Vulkan."""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time

from oncue_assets import MODEL_SHA256, RUNTIME_TAG, default_assets, prepare_assets, verify_model
from oncue_memory import MemoryMonitor
from oncue_replay import Replay


ROOT = Path(__file__).resolve().parent
TARGET = re.compile(r"\bRX\s*6700\s*XT\b", re.IGNORECASE)
DEVICE_LINE = re.compile(r"^\s*(Vulkan\d+)\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE)
OFFLOADED = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.IGNORECASE)
PLAIN_PROMPT = (
    "In about 130 words, explain why the Moon goes through phases. "
    "Include how the Sun lights the Moon and how its orbit changes what we see."
)
CONTEXT = 8192
MICROBATCH = 256
DEFAULT_MAX_TOKENS = 2048
GPU_OFFLOAD_LOG_GRACE_SECONDS = 3
WORKLOADS = ("plain_chat", "recorded_web")


class OnCueError(RuntimeError):
    """A problem setting up or running the requested workload."""


class DeviceUnavailable(OnCueError):
    """The requested GPU cannot be selected."""


@dataclass
class Turn:
    content: str = ""
    reasoning: str = ""
    calls: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    usage: dict = field(default_factory=dict)
    finish: str | None = None
    first_generated_ms: float | None = None
    first_text_ms: float | None = None
    wall_ms: float | None = None

    def add(self, packet, elapsed_ms):
        if packet.get("error"):
            raise OnCueError(f"Generation failed: {packet['error']}")
        self.timings.update(packet.get("timings") or {})
        self.usage.update(packet.get("usage") or {})
        for choice in packet.get("choices") or []:
            delta = choice.get("delta") or {}
            text = delta.get("content") or ""
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
            calls = delta.get("tool_calls") or []
            if (text or reasoning or calls) and self.first_generated_ms is None:
                self.first_generated_ms = elapsed_ms
            if text and self.first_text_ms is None:
                self.first_text_ms = elapsed_ms
            self.content += text
            self.reasoning += reasoning
            self.finish = choice.get("finish_reason") or self.finish
            for part in calls:
                call = self.calls.setdefault(part["index"], {"id": "", "name": "", "args": ""})
                if part.get("id"):
                    call["id"] = part["id"]
                function = part.get("function") or {}
                if function.get("name"):
                    call["name"] = function["name"]
                call["args"] += function.get("arguments") or ""

    def measurements(self):
        return {
            "wall_ms": self.wall_ms,
            "time_to_first_generated_delta_ms": self.first_generated_ms,
            "time_to_first_text_ms": self.first_text_ms,
            "prompt_tokens": self.timings.get("prompt_n"),
            "cached_tokens": self.timings.get("cache_n"),
            "decode_tokens": self.timings.get("predicted_n"),
            "completion_tokens": self.usage.get("completion_tokens"),
            "prefill_ms": self.timings.get("prompt_ms"),
            "decode_ms": self.timings.get("predicted_ms"),
            "finish_reason": self.finish,
        }


def run_probe(command):
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=20, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise OnCueError(f"Could not run {Path(command[0]).name}: {error}") from error
    return result.returncode, result.stdout + "\n" + result.stderr


def vulkan_adapters():
    executable = shutil.which("vulkaninfo")
    if executable is None:
        return None
    status, output = run_probe([executable, "--summary"])
    if status != 0:
        return None
    return re.findall(r"^\s*deviceName\s*=\s*(.+)$", output, re.MULTILINE)


def select_gpu(executable):
    if not executable.is_file():
        adapters = vulkan_adapters()
        if adapters is not None and not any(TARGET.search(name) for name in adapters):
            raise DeviceUnavailable(f"RX 6700 XT is absent from Vulkan. Visible: {', '.join(adapters) or 'none'}.")
        raise OnCueError("The pinned Vulkan runtime is missing. Run oncue.py prepare.")
    status, output = run_probe([str(executable), "--list-devices"])
    devices = DEVICE_LINE.findall(output)
    if status != 0:
        raise OnCueError(f"llama-server could not list devices:\n{output.strip()[-1600:]}")
    matches = [(identifier, name.strip()) for identifier, name in devices if TARGET.search(name)]
    if len(matches) != 1:
        visible = ", ".join(f"{identifier}: {name.strip()}" for identifier, name in devices)
        raise DeviceUnavailable(
            f"Expected one Vulkan RX 6700 XT and found {len(matches)}. Visible: {visible or 'none'}."
        )
    return matches[0]


@contextmanager
def exclusive_inference(root):
    if os.name != "nt":
        raise OnCueError("This version targets Windows x64.")
    import msvcrt

    state_dir = root / ".oncue"
    state_dir.mkdir(exist_ok=True)
    with (state_dir / "inference.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise OnCueError("Another OnCue inference session is already running.") from error
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


class Server:
    def __init__(self, executable, model, device, log_path, *, max_tokens=DEFAULT_MAX_TOKENS):
        self.executable = executable
        self.model = model
        self.device = device
        self.log_path = log_path
        self.max_tokens = max_tokens
        self.process = None
        self.key = secrets.token_hex(24)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]

    def __enter__(self):
        command = [
            str(self.executable), "--model", str(self.model), "--host", "127.0.0.1",
            "--port", str(self.port), "--device", self.device, "--split-mode", "none",
            "--n-gpu-layers", "all", "--fit", "off", "--ctx-size", str(CONTEXT),
            "--batch-size", str(MICROBATCH), "--ubatch-size", str(MICROBATCH),
            "--parallel", "1", "--no-cont-batching", "--cache-ram", "0",
            "--ctx-checkpoints", "0", "--jinja", "--no-ui", "--sse-ping-interval", "-1",
            # Build b12774 emits the layer offload summary at verbosity 4.
            "--log-verbosity", "4",
        ]
        self.log_path.parent.mkdir(exist_ok=True)
        environment = {name: value for name, value in os.environ.items() if not name.upper().startswith("LLAMA_ARG_")}
        with self.log_path.open("wb") as log:
            self.process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, cwd=self.executable.parent,
                env={**environment, "LLAMA_API_KEY": self.key},
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        return self

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)

    def connection(self, timeout=180):
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)

    def headers(self):
        return {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}

    def _confirm_gpu_offload(self, deadline):
        while True:
            log = self.log_path.read_text(encoding="utf-8", errors="replace")
            match = OFFLOADED.search(log)
            if match:
                loaded, total = map(int, match.groups())
                if loaded > 0 and loaded == total:
                    return
                raise OnCueError(
                    f"llama-server reported {loaded}/{total} layers offloaded to {self.device}. "
                    f"OnCue requires full layer offload. See {self.log_path}."
                )
            if time.monotonic() >= deadline or self.process.poll() is not None:
                raise OnCueError(
                    f"llama-server was ready, but its GPU layer offload summary was missing. "
                    f"See {self.log_path}."
                )
            time.sleep(0.1)

    def wait_ready(self):
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline and self.process.poll() is None:
            connection = self.connection(timeout=2)
            try:
                connection.request("GET", "/props", headers=self.headers())
                response = connection.getresponse()
                if response.status == 200:
                    props = json.load(response)
                    if props.get("total_slots") != 1:
                        raise OnCueError("The inference server did not confirm exactly one slot.")
                    log_deadline = min(deadline, time.monotonic() + GPU_OFFLOAD_LOG_GRACE_SECONDS)
                    self._confirm_gpu_offload(log_deadline)
                    return
            except (OSError, http.client.HTTPException):
                pass
            finally:
                connection.close()
            time.sleep(0.1)
        tail = self.log_path.read_text(encoding="utf-8", errors="replace").strip()[-1800:]
        raise OnCueError(f"llama-server did not become ready. See {self.log_path}.\n{tail}")

    def complete(self, messages, tools, reuse):
        request = {
            "messages": messages, "stream": True, "stream_options": {"include_usage": True},
            "cache_prompt": reuse, "temperature": 0.1, "top_k": 50,
            "repeat_penalty": 1.1, "seed": 42, "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": bool(tools)},
        }
        if tools:
            request.update(tools=tools, tool_choice="auto", parallel_tool_calls=False)
        connection = self.connection()
        started = time.perf_counter()
        turn = Turn()
        try:
            connection.request(
                "POST", "/v1/chat/completions", json.dumps(request).encode(), self.headers(),
            )
            response = connection.getresponse()
            if response.status != 200:
                raise OnCueError(f"Inference HTTP {response.status}: {response.read(4096).decode(errors='replace')}")
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if not payload:
                    continue
                if payload == b"[DONE]":
                    turn.wall_ms = (time.perf_counter() - started) * 1000
                    if turn.finish is None:
                        raise OnCueError("Inference completed without a finish reason.")
                    return turn
                turn.add(json.loads(payload), (time.perf_counter() - started) * 1000)
        finally:
            connection.close()
        raise OnCueError("Inference stream ended before its completion marker.")


def phase_rate(rounds, count, duration):
    if any(part[count] is None or part[duration] is None for part in rounds):
        return None
    elapsed = sum(part[duration] for part in rounds)
    return sum(part[count] for part in rounds) * 1000 / elapsed if elapsed > 0 else None


def run_request(server, prompt, replay=None):
    messages = [{"role": "user", "content": prompt}]
    rounds = []
    tool_ms = 0.0
    begin = time.perf_counter()
    for _ in range(3 if replay else 1):
        round_started = time.perf_counter()
        turn = server.complete(messages, replay.tools if replay else None, bool(rounds))
        measurements = turn.measurements()
        rounds.append(measurements)
        if turn.finish == "length":
            generated = measurements["completion_tokens"]
            if generated is None:
                generated = measurements["decode_tokens"]
            detail = f" after {generated} generated tokens" if generated is not None else ""
            raise OnCueError(
                f"Round {len(rounds)} reached a token limit{detail}. "
                "Try a higher --max-tokens value or a shorter prompt."
            )
        if not turn.calls:
            answer = turn.content.strip()
            if not answer:
                raise OnCueError("The model returned no visible answer.")
            if replay:
                replay.verify(answer)
            final_text_ms = turn.first_text_ms
            overall_ms = (time.perf_counter() - begin) * 1000
            if final_text_ms is not None:
                final_text_ms += (round_started - begin) * 1000
            return {
                "wall_ms": overall_ms, "first_model_delta_ms": rounds[0]["time_to_first_generated_delta_ms"],
                "time_to_final_answer_text_ms": final_text_ms, "tool_wall_ms": tool_ms,
                "prefill_tokens_per_second": phase_rate(rounds, "prompt_tokens", "prefill_ms"),
                "decode_tokens_per_second": phase_rate(rounds, "decode_tokens", "decode_ms"),
                "rounds": rounds, "tool_trace": replay.trace if replay else [], "answer": answer,
            }
        if not replay or len(turn.calls) != 1 or len(rounds) == 3:
            raise OnCueError("Expected one tool call per round, with a maximum of two tool calls.")
        call = next(iter(turn.calls.values()))
        if not call["id"] or not call["name"]:
            raise OnCueError("The tool call has no ID or function name.")
        arguments = json.loads(call["args"])
        started = time.perf_counter()
        result = replay.execute(call["name"], arguments)
        tool_ms += (time.perf_counter() - started) * 1000
        assistant = {
            "role": "assistant", "content": turn.content, "tool_calls": [{
                "id": call["id"], "type": "function",
                "function": {"name": call["name"], "arguments": call["args"]},
            }],
        }
        if turn.reasoning:
            assistant["reasoning_content"] = turn.reasoning
        messages.extend([
            assistant, {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)},
        ])
    raise OnCueError("The request did not finish.")


def run_case(root, executable, model, device, workload, repetitions, *, max_tokens=DEFAULT_MAX_TOKENS):
    trials = []
    log_path = root / ".oncue" / f"{workload}.log"
    started = time.perf_counter()
    result = {"log": str(log_path), "trials": trials, "memory": {}}
    memory = None
    try:
        with Server(executable, model, device, log_path, max_tokens=max_tokens) as server:
            with MemoryMonitor(server.process.pid) as memory:
                server.wait_ready()
                result["startup_ms"] = (time.perf_counter() - started) * 1000
                memory.set_phase("request")
                for _ in range(repetitions):
                    replay = Replay() if workload == "recorded_web" else None
                    trials.append(run_request(server, replay.prompt if replay else PLAIN_PROMPT, replay))
        result["status"] = "complete"
    except (OnCueError, ValueError, OSError, http.client.HTTPException, subprocess.SubprocessError) as error:
        result.update(status="failed", error=str(error))
    finally:
        if memory is not None:
            result["memory"] = memory.report()
    metrics = (
        "wall_ms", "first_model_delta_ms", "time_to_final_answer_text_ms",
        "prefill_tokens_per_second", "decode_tokens_per_second", "tool_wall_ms",
    )
    result["medians"] = {}
    for metric in metrics:
        values = [trial[metric] for trial in trials if trial[metric] is not None]
        result["medians"][metric] = statistics.median(values) if values else None
    if result["status"] == "complete":
        missing = [metric for metric in metrics if any(trial[metric] is None for trial in trials)]
        for key in ("peak_process_working_set_bytes", "peak_process_dedicated_gpu_bytes"):
            if result["memory"].get(key) is None:
                missing.append(key)
        result["missing_measurements"] = missing
    return result


def save_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(result, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def benchmark(root, executable, model, repetitions, output, *, max_tokens=DEFAULT_MAX_TOKENS):
    result = {
        "status": "blocked", "target": "AMD Radeon RX 6700 XT",
        "runtime_release": RUNTIME_TAG, "model_sha256": MODEL_SHA256,
        "config": {
            "context": CONTEXT, "prefill_microbatch": MICROBATCH, "sequences": 1,
            "repetitions": repetitions, "max_tokens_per_round": max_tokens,
        },
        "workloads": {},
    }
    try:
        device, name = select_gpu(executable)
        result["device"] = {"selector": device, "name": name}
        with exclusive_inference(root):
            verify_model(model)
            for workload in WORKLOADS:
                result["workloads"][workload] = run_case(
                    root, executable, model, device, workload, repetitions, max_tokens=max_tokens,
                )
        workloads = result["workloads"].values()
        if any(workload["status"] == "failed" for workload in workloads):
            result["status"] = "failed"
        elif any(workload["missing_measurements"] for workload in workloads):
            result["status"] = "partial"
        else:
            result["status"] = "complete"
    except (RuntimeError, OSError) as error:
        result["reason"] = str(error)
    save_json(output, result)
    print(f"Benchmark {result['status']}. Report: {output}")
    if result.get("reason"):
        print(result["reason"], file=sys.stderr)
    for name, workload in result["workloads"].items():
        if workload["status"] != "complete":
            print(f"{name}: {workload['error']}", file=sys.stderr)
            continue
        speed = workload["medians"]["decode_tokens_per_second"]
        memory = workload["memory"].get("peak_process_dedicated_gpu_bytes")
        working_set = workload["memory"].get("peak_process_working_set_bytes")
        display_speed = f"{speed:.1f} tok/s" if speed is not None else "unavailable"
        display_memory = f"{memory / 1048576:.1f} MiB" if memory is not None else "unavailable"
        display_working_set = f"{working_set / 1048576:.1f} MiB" if working_set is not None else "unavailable"
        print(f"{name}: median decode {display_speed}, peak GPU {display_memory}, peak RAM {display_working_set}")
    return 0 if result["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Detect the RX 6700 XT and check the pinned assets.")
    commands.add_parser("prepare", help="Download and verify the pinned Vulkan runtime and model.")
    chat = commands.add_parser("chat", help="Run one plain-text request.")
    chat.add_argument("prompt")
    bench = commands.add_parser("benchmark", help="Run both single-request workloads and save JSON.")
    bench.add_argument("--repetitions", type=int, default=3)
    bench.add_argument("--output", type=Path, default=ROOT / "benchmark-results.json")
    for command in (chat, bench):
        command.add_argument(
            "--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
            help=f"Maximum generated tokens per model round (default: {DEFAULT_MAX_TOKENS}).",
        )
    options = parser.parse_args()
    if options.command == "benchmark" and options.repetitions < 1:
        bench.error("--repetitions must be positive")
    if options.command in ("chat", "benchmark") and options.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    try:
        executable, model = default_assets(ROOT)
        if options.command == "prepare":
            executable, model = prepare_assets(ROOT)
            print(f"Runtime: {executable}\nModel: {model}")
            return 0
        if options.command == "doctor":
            print(f"Pinned runtime {RUNTIME_TAG}: {'present' if executable.is_file() else 'missing'}")
            print(f"Pinned LFM3 model: {'present' if model.is_file() else 'missing'}")
            selector, name = select_gpu(executable)
            print(f"Selected device: {selector} {name}")
            return 0 if model.is_file() else 1
        if options.command == "benchmark":
            return benchmark(
                ROOT, executable, model, options.repetitions, options.output.resolve(),
                max_tokens=options.max_tokens,
            )
        selector, _ = select_gpu(executable)
        if not model.is_file():
            raise OnCueError("The pinned LFM3 model is missing. Run oncue.py prepare.")
        with exclusive_inference(ROOT):
            with Server(
                executable, model, selector, ROOT / ".oncue" / "chat.log", max_tokens=options.max_tokens,
            ) as server:
                server.wait_ready()
                reply = run_request(server, options.prompt)
                speed = reply["decode_tokens_per_second"]
                display_speed = f"{speed:.1f} tokens/s" if speed is not None else "unavailable"
                print(f"{reply['answer']}\n\nGeneration speed {display_speed}")
        return 0
    except (RuntimeError, OSError, ValueError, http.client.HTTPException) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
