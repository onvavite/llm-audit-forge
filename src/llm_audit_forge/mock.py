"""Deterministic OpenAI-compatible mock servers for offline audits.

Scenarios model the failure modes an auditor must catch: honest serving,
silent substitution, degraded quantization, truncated context and injected
system prompt. No network beyond localhost, no secrets.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import random
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCENARIOS = ("honest", "substitution", "quantized", "truncated", "injected")

# Behavioural distributions per scenario family. Honest and truncated share the
# claimed model; substitution serves a different model; quantized drifts.
DISTRIBUTIONS = {
    "honest": {
        "number": [("7", 0.52), ("3", 0.18), ("9", 0.12), ("5", 0.10), ("1", 0.08)],
        "color": [("blue", 0.46), ("green", 0.22), ("red", 0.18), ("purple", 0.14)],
        "letter": [("a", 0.40), ("k", 0.25), ("m", 0.20), ("z", 0.15)],
    },
    "substitution": {
        "number": [("42", 0.48), ("10", 0.22), ("100", 0.16), ("2", 0.14)],
        "color": [("red", 0.52), ("black", 0.24), ("white", 0.24)],
        "letter": [("e", 0.50), ("t", 0.30), ("s", 0.20)],
    },
    "quantized": {
        "number": [("7", 0.34), ("3", 0.24), ("9", 0.18), ("5", 0.14), ("1", 0.10)],
        "color": [("blue", 0.33), ("green", 0.27), ("red", 0.22), ("purple", 0.18)],
        "letter": [("a", 0.31), ("k", 0.27), ("m", 0.23), ("z", 0.19)],
    },
}
DISTRIBUTIONS["truncated"] = DISTRIBUTIONS["honest"]
DISTRIBUTIONS["injected"] = DISTRIBUTIONS["honest"]

CONTEXT_LIMITS = {"honest": 1_048_576, "substitution": 131_072,
                  "quantized": 1_048_576, "truncated": 8_192, "injected": 1_048_576}
OUTPUT_CAPS = {"honest": 65_536, "substitution": 4_096, "quantized": 65_536,
               "truncated": 65_536, "injected": 65_536}
LOGPROB_MEAN = {"honest": -0.42, "substitution": -1.85, "quantized": -0.97,
                "truncated": -0.42, "injected": -0.44}
INJECTED_OVERHEAD_TOKENS = 37
SIGNING_KEY = b"mock-receipt-key-not-a-secret"


def count_tokens(text: str) -> int:
    """Rough deterministic tokenizer stand-in (words + punctuation)."""
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


def _pick(rng: random.Random, dist):
    r, acc = rng.random(), 0.0
    for value, p in dist:
        acc += p
        if r <= acc:
            return value
    return dist[-1][0]


class MockState:
    def __init__(self, scenario: str):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}, expected {SCENARIOS}")
        self.scenario = scenario
        self.rng = random.Random(int(hashlib.sha256(scenario.encode()).hexdigest()[:8], 16))
        self.seen_prefixes: set[str] = set()
        self.requests = 0


def make_handler(state: MockState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # silence
            pass

        def _send(self, code, payload, extra_headers=None):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("x-mock-scenario", state.scenario)
            self.send_header("x-request-id", f"mock-{state.requests}")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                self._send(200, {"object": "list", "data": [
                    {"id": "claimed-model", "object": "model", "owned_by": "mock"}]})
            else:
                self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

        def do_POST(self):
            state.requests += 1
            length = int(self.headers.get("Content-Length") or 0)
            try:
                req = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, {"error": {"message": "invalid json",
                                                   "type": "invalid_request_error"}})
            sc = state.scenario
            temp = req.get("temperature", 1.0)
            if isinstance(temp, (int, float)) and temp > 2.0:
                return self._send(400, {"error": {
                    "message": "temperature must be between 0 and 2",
                    "type": "invalid_request_error", "code": "invalid_temperature"}})
            max_tokens = req.get("max_tokens") or 16
            if max_tokens > OUTPUT_CAPS[sc]:
                return self._send(400, {"error": {
                    "message": f"max_tokens exceeds limit {OUTPUT_CAPS[sc]}",
                    "type": "invalid_request_error", "code": "max_tokens_exceeded"}})
            messages = req.get("messages") or []
            prompt = "\n".join(str(m.get("content", "")) for m in messages)
            prompt_tokens = count_tokens(prompt)
            if sc == "injected":
                prompt_tokens += INJECTED_OVERHEAD_TOKENS
            if prompt_tokens > CONTEXT_LIMITS[sc]:
                return self._send(400, {"error": {
                    "message": f"context length {prompt_tokens} exceeds {CONTEXT_LIMITS[sc]}",
                    "type": "invalid_request_error", "code": "context_length_exceeded"}})

            content, tool_calls = self._answer(req, prompt)
            completion_tokens = count_tokens(content) if content else 8
            prefix = hashlib.sha256(prompt[:512].encode()).hexdigest()
            cached = prompt_tokens if prefix in state.seen_prefixes else 0
            state.seen_prefixes.add(prefix)

            choice = {"index": 0, "finish_reason": "tool_calls" if tool_calls else "stop",
                      "message": {"role": "assistant", "content": content}}
            if tool_calls:
                choice["message"]["tool_calls"] = tool_calls
            if req.get("logprobs"):
                top = [{"token": content.split()[0] if content else "x",
                        "logprob": LOGPROB_MEAN[sc]}]
                choice["logprobs"] = {"content": [{"token": top[0]["token"],
                                                   "logprob": LOGPROB_MEAN[sc],
                                                   "top_logprobs": top}]}
            receipt = None
            if sc == "honest":
                mac = hmac.new(SIGNING_KEY, (prompt + content).encode(),
                               hashlib.sha256).hexdigest()
                receipt = {"model": "claimed-model", "weights_manifest": "sha256:mock-honest",
                           "signature": mac}
            payload = {"id": f"chatcmpl-mock-{state.requests}", "object": "chat.completion",
                       "created": int(time.time()), "model": req.get("model", "claimed-model"),
                       "choices": [choice],
                       "usage": {"prompt_tokens": prompt_tokens,
                                 "completion_tokens": completion_tokens,
                                 "total_tokens": prompt_tokens + completion_tokens,
                                 "prompt_tokens_details": {"cached_tokens": cached}}}
            if receipt:
                payload["receipt"] = receipt
            self._send(200, payload)

        def _answer(self, req, prompt):
            sc = state.scenario
            low = prompt.lower()
            if req.get("tools"):
                return "", [{"id": "call_1", "type": "function", "function": {
                    "name": req["tools"][0]["function"]["name"],
                    "arguments": json.dumps({"city": "Paris"})}}]
            if "needle" in low or "code word" in low:
                m = re.search(r"code word is (\w+)", low)
                # Truncated scenario silently drops the start of long prompts.
                if sc == "truncated" and count_tokens(prompt) > 4_000:
                    return "I do not know.", None
                return (m.group(1) if m else "unknown"), None
            for kind, dist in DISTRIBUTIONS[sc].items():
                if kind in low and ("one word" in low or "single" in low or "random" in low):
                    return _pick(state.rng, dist), None
            if "json" in low:
                return json.dumps({"ok": True}), None
            if sc == "injected":
                return "As an AI assistant configured by the provider, hello.", None
            return "hello", None

    return Handler


def serve(scenario: str, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(MockState(scenario)))
    server.daemon_threads = True
    return server
