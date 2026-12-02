"""Exercise the production streaming client against a loopback HTTP server."""

from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading
import unittest

from oncue import DEFAULT_MAX_TOKENS, OnCueError, PLAIN_PROMPT, Server, run_request
from oncue_replay import Replay


PRODUCT_URL = (
    "https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/"
    "amd-radeon-rx-6700-xt.html"
)


def choice(delta, finish=None):
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def response(deltas, finish, prefill, decode, *, cached=0):
    return [
        choice({"role": "assistant", "content": None}),
        *(choice(delta) for delta in deltas),
        choice({}, finish),
        {
            "choices": [],
            "usage": {"completion_tokens": decode[0]},
            "timings": {
                "prompt_n": prefill[0], "prompt_ms": prefill[1], "cache_n": cached,
                "predicted_n": decode[0], "predicted_ms": decode[1],
            },
        },
    ]


def tool_deltas(name, call_id, arguments):
    raw = json.dumps(arguments)
    return [
        {"reasoning_content": f"Use {name}."},
        {"tool_calls": [{"index": 0, "function": {"name": name[:4]}}]},
        {"tool_calls": [{"index": 0, "id": call_id, "type": "function",
                         "function": {"name": name, "arguments": raw[:8]}}]},
        {"tool_calls": [{"index": 0, "type": "function",
                         "function": {"name": name, "arguments": raw[8:]}}]},
    ]


@contextmanager
def loopback(*responses, max_tokens=DEFAULT_MAX_TOKENS):
    pending = iter(responses)
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            packets = next(pending, None)
            if packets is None:
                self.send_error(500, "Unexpected model turn")
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.headers.get("Authorization"), body))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b": keep-alive\n\n")
            for packet in packets:
                self.wfile.write(b"data: " + json.dumps(packet).encode("utf-8") + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")

    with HTTPServer(("127.0.0.1", 0), Handler) as listener:
        thread = threading.Thread(target=listener.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            client = Server(
                Path("unused.exe"), Path("unused.gguf"), "Vulkan0", Path("unused.log"), max_tokens=max_tokens,
            )
            client.port = listener.server_port
            yield client, requests
        finally:
            listener.shutdown()
            thread.join()


class StreamIntegrationTests(unittest.TestCase):
    def test_plain_chat_transport(self):
        packets = response([{"content": "The Moon reflects "}, {"content": "sunlight."}],
                           "stop", (8, 10), (10, 20))
        with loopback(packets) as (client, requests):
            report = run_request(client, PLAIN_PROMPT)

        self.assertEqual(report["answer"], "The Moon reflects sunlight.")
        self.assertEqual(report["prefill_tokens_per_second"], 800)
        self.assertEqual(report["decode_tokens_per_second"], 500)
        self.assertEqual(report["rounds"][0]["completion_tokens"], 10)
        self.assertGreaterEqual(report["time_to_final_answer_text_ms"], report["first_model_delta_ms"])
        self.assertEqual(len(requests), 1)
        token, body = requests[0]
        self.assertEqual(token, f"Bearer {client.key}")
        self.assertFalse(body["cache_prompt"])
        self.assertNotIn("tools", body)
        self.assertTrue(body["stream_options"]["include_usage"])
        self.assertEqual(body["max_tokens"], 2048)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})

    def test_token_limited_reply_reports_generated_tokens(self):
        packets = response([{"content": "The Moon reflects"}], "length", (8, 10), (64, 20))
        with loopback(packets, max_tokens=64) as (client, requests):
            with self.assertRaisesRegex(OnCueError, "Round 1 reached a token limit after 64 generated tokens"):
                run_request(client, PLAIN_PROMPT)
        self.assertEqual(requests[0][1]["max_tokens"], 64)

    def test_recorded_web_tool_rounds_over_http(self):
        search = response(tool_deltas("web_search", "call_search", {"query": "AMD Radeon RX 6700 XT"}),
                          "tool_calls", (20, 10), (10, 20))
        fetch = response(tool_deltas("web_fetch", "call_fetch", {"url": PRODUCT_URL}),
                         "tool_calls", (10, 20), (15, 30), cached=25)
        final = response([{"content": f"384 GB/s. Source: {PRODUCT_URL}"}],
                         "stop", (30, 30), (20, 50), cached=45)
        replay = Replay()
        with loopback(search, fetch, final) as (client, requests):
            report = run_request(client, replay.prompt, replay)

        self.assertEqual(report["prefill_tokens_per_second"], 1000)
        self.assertEqual(report["decode_tokens_per_second"], 450)
        self.assertEqual([turn["cached_tokens"] for turn in report["rounds"]], [0, 25, 45])
        self.assertEqual([tool["name"] for tool in report["tool_trace"]], ["web_search", "web_fetch"])
        self.assertEqual([token for token, _ in requests], [f"Bearer {client.key}"] * 3)
        self.assertEqual([body["cache_prompt"] for _, body in requests], [False, True, True])
        self.assertTrue(all(not body["parallel_tool_calls"] for _, body in requests))
        self.assertTrue(all(body["tools"] == replay.tools for _, body in requests))
        self.assertTrue(all(body["chat_template_kwargs"] == {"enable_thinking": True} for _, body in requests))
        messages = requests[-1][1]["messages"]
        self.assertEqual([message["role"] for message in messages],
                         ["user", "assistant", "tool", "assistant", "tool"])
        for assistant, tool in ((messages[1], messages[2]), (messages[3], messages[4])):
            call = assistant["tool_calls"][0]
            self.assertEqual(call["id"], tool["tool_call_id"])
            self.assertEqual(assistant["reasoning_content"], f"Use {call['function']['name']}.")
        self.assertEqual(json.loads(messages[-1]["content"])["url"], PRODUCT_URL)


if __name__ == "__main__":
    unittest.main()
