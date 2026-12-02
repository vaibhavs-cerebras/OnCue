from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from oncue import (
    DeviceUnavailable, OnCueError, Server, Turn, benchmark, exclusive_inference,
    run_case, run_request, select_gpu,
)
from oncue_replay import Replay


SOURCE = (
    "https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/"
    "amd-radeon-rx-6700-xt.html"
)


def text_turn(content):
    return Turn(content=content, finish="stop", wall_ms=20, first_generated_ms=8, first_text_ms=10,
                timings={"prompt_n": 20, "prompt_ms": 10, "predicted_n": 12, "predicted_ms": 15})


def tool_turn(name, arguments):
    turn = text_turn("")
    turn.reasoning = "Choose the recorded tool."
    turn.finish = "tool_calls"
    turn.first_text_ms = None
    turn.calls = {0: {"name": name, "id": f"call_{name}", "args": json.dumps(arguments)}}
    return turn


class HarnessTests(TestCase):
    def test_server_launch_enables_offload_summary(self):
        with TemporaryDirectory() as temporary, patch("oncue.subprocess.Popen") as launch:
            root = Path(temporary)
            server = Server(root / "server.exe", root / "model.gguf", "Vulkan0", root / "chat.log")
            server.__enter__()
        arguments = launch.call_args.args[0]
        self.assertEqual(arguments[arguments.index("--log-verbosity") + 1], "4")

    def test_ready_server_accepts_delayed_offload_summary(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            server = Server(root / "server.exe", root / "model.gguf", "Vulkan0", root / "chat.log")
            server.process = Mock()
            server.process.poll.return_value = None
            response = BytesIO(b'{"total_slots": 1}')
            response.status = 200
            connection = Mock()
            connection.getresponse.return_value = response
            server.connection = Mock(return_value=connection)

            with patch.object(Path, "read_text", side_effect=[
                "model loaded", "load_tensors: offloaded 25/25 layers to GPU",
            ]) as read_log, patch("oncue.time.sleep"):
                server.wait_ready()

        self.assertEqual(read_log.call_count, 2)
        connection.close.assert_called_once()

    def test_server_rejects_partial_gpu_offload(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            server = Server(root / "server.exe", root / "model.gguf", "Vulkan0", root / "chat.log")
            server.log_path.write_text("load_tensors: offloaded 24/25 layers to GPU", encoding="utf-8")
            with self.assertRaisesRegex(OnCueError, "24/25 layers offloaded to Vulkan0"):
                server._confirm_gpu_offload(0)

    def test_assembles_native_tool_call_from_stream_fragments(self):
        turn = Turn()
        turn.add({"choices": [{"delta": {"reasoning_content": "Read first"}}]}, 2)
        turn.add({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "call_1", "function": {"name": "web_search", "arguments": '{"que'}},
        ]}}]}, 3)
        turn.add({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": 'ry": "RX 6700 XT"}'}},
        ]}, "finish_reason": "tool_calls"}], "timings": {"predicted_n": 20}}, 5)
        self.assertEqual(json.loads(turn.calls[0]["args"]), {"query": "RX 6700 XT"})
        self.assertEqual(turn.finish, "tool_calls")
        self.assertEqual(turn.reasoning, "Read first")
        self.assertEqual(turn.first_generated_ms, 2)
        self.assertEqual(turn.measurements()["decode_tokens"], 20)

    def test_plain_chat_has_no_tools_and_reports_rates(self):
        server = Mock()
        server.complete.return_value = text_turn("The Moon reflects sunlight.")
        result = run_request(server, "Explain lunar phases.")
        server.complete.assert_called_once_with([{"role": "user", "content": "Explain lunar phases."}], None, False)
        self.assertEqual(result["tool_trace"], [])
        self.assertEqual(result["decode_tokens_per_second"], 800)

    def test_replay_validates_calls_and_preserves_reasoning(self):
        replay = Replay()
        captured = []

        def complete(messages, tools, reuse):
            captured.append((list(messages), tools, reuse))
            return next(turns)

        turns = iter([
            tool_turn("web_search", {"query": "AMD 6700 XT"}),
            tool_turn("web_fetch", {"url": SOURCE}),
            text_turn(f"Up to 384 GB/s. [AMD]({SOURCE})"),
        ])
        result = run_request(Mock(complete=complete), replay.prompt, replay)
        self.assertEqual([call["name"] for call in result["tool_trace"]], ["web_search", "web_fetch"])
        self.assertEqual([entry[2] for entry in captured], [False, True, True])
        self.assertEqual(captured[1][0][1]["reasoning_content"], "Choose the recorded tool.")
        self.assertEqual(captured[1][0][2]["tool_call_id"], "call_web_search")
        self.assertIn("384 GB/s", captured[2][0][-1]["content"])

    def test_replay_rejects_an_answer_without_fetch(self):
        with self.assertRaisesRegex(ValueError, "successful search and fetch"):
            run_request(Mock(complete=Mock(return_value=text_turn(f"384 GB/s {SOURCE}"))), Replay.prompt, Replay())

    def test_device_selection_refuses_other_adapters(self):
        with patch("oncue.run_probe", return_value=(0, "  Vulkan0: Intel(R) UHD Graphics")), \
             patch.object(Path, "is_file", return_value=True):
            with self.assertRaisesRegex(DeviceUnavailable, "Intel"):
                select_gpu(Path("llama-server.exe"))

    def test_inference_lock_excludes_another_process(self):
        child = (
            "import sys\nfrom pathlib import Path\nfrom oncue import OnCueError, exclusive_inference\n"
            "try:\n    with exclusive_inference(Path(sys.argv[1])):\n        pass\n"
            "except OnCueError:\n    sys.exit(3)\n"
        )
        with TemporaryDirectory() as temporary:
            command = [sys.executable, "-B", "-c", child, temporary]
            with exclusive_inference(Path(temporary)):
                self.assertEqual(subprocess.run(command, timeout=10).returncode, 3)
            self.assertEqual(subprocess.run(command, timeout=10).returncode, 0)

    def test_benchmark_reports_a_missing_measurement(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "report.json"
            result = {
                "status": "complete", "medians": {"decode_tokens_per_second": 20},
                "memory": {"peak_process_working_set_bytes": 1024},
                "missing_measurements": ["peak_process_dedicated_gpu_bytes"],
            }
            with patch("oncue.select_gpu", return_value=("Vulkan0", "AMD Radeon RX 6700 XT")), \
                 patch("oncue.verify_model"), patch("oncue.run_case", return_value=result) as cases, \
                 patch("builtins.print"):
                code = benchmark(root, root / "server.exe", root / "model.gguf", 1, output, max_tokens=3072)
                self.assertEqual(code, 1)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["config"]["max_tokens_per_round"], 3072)
            self.assertEqual(set(report["workloads"]), {"plain_chat", "recorded_web"})
            self.assertEqual(cases.call_count, 2)
            self.assertEqual([call.kwargs["max_tokens"] for call in cases.call_args_list], [3072, 3072])

    def test_runtime_launch_failure_is_captured_per_workload(self):
        with TemporaryDirectory() as temporary, patch("oncue.Server", side_effect=OSError("launch failed")):
            root = Path(temporary)
            result = run_case(root, root / "server.exe", root / "model.gguf", "Vulkan0", "plain_chat", 1)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["error"], "launch failed")
