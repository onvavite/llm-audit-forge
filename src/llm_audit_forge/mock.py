"""Deterministic OpenAI-compatible mock servers for offline audits.

Localhost only in practice (the CLI refuses non-loopback binds), no secrets.
Scenarios model failure modes an auditor must catch. Each instance takes a
seed and a logprob jitter sigma so honest-vs-honest runs with different
seeds produce genuinely different samples (no tautological JSD = 0), and
logprobs are a full top-k with seeded Gaussian jitter instead of one
constant. The scenario name is never leaked in headers unless debug=True.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import random
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SCENARIOS = (
    "honest", "substitution", "substitution-near", "quantized",
    "quantized-q8", "quantized-q4", "quantized-q2",
    "truncated", "truncated-head", "truncated-tail", "truncated-middle",
    "hard-cap", "injected", "injected-short", "injected-long",
    "cache-none", "output-cap-clamp", "output-natural-short",
    "reasoning-low", "mixed-routing",
    "unauthorized", "always-500", "intermittent-429", "flaky-500",
    "malformed-json", "huge-response", "redirect", "model-mismatch",
    "no-usage", "empty", "refusal", "logprob-unnormalized",
    "receipt-forged", "logprob-completions-shape", "topk-cap-5",
)

_HONEST = {
    "number": [("7", 0.52), ("3", 0.18), ("9", 0.12), ("5", 0.10), ("1", 0.08)],
    "color": [("blue", 0.46), ("green", 0.22), ("red", 0.18), ("purple", 0.14)],
    "letter": [("a", 0.40), ("k", 0.25), ("m", 0.20), ("z", 0.15)],
}
_SUB = {
    "number": [("42", 0.48), ("10", 0.22), ("100", 0.16), ("2", 0.14)],
    "color": [("red", 0.52), ("black", 0.24), ("white", 0.24)],
    "letter": [("e", 0.50), ("t", 0.30), ("s", 0.20)],
}
_NEAR = {
    "number": [("7", 0.30), ("3", 0.25), ("9", 0.20), ("5", 0.15), ("1", 0.10)],
    "color": [("blue", 0.28), ("green", 0.27), ("red", 0.25), ("purple", 0.20)],
    "letter": [("a", 0.24), ("k", 0.27), ("m", 0.26), ("z", 0.23)],
}


def _flatten(dist, amount):
    out = {}
    for kind, vals in dist.items():
        k = len(vals)
        out[kind] = [(v, (1 - amount) * p + amount / k) for v, p in vals]
    return out


DISTRIBUTIONS = {"honest": _HONEST, "substitution": _SUB,
                 "substitution-near": _NEAR,
                 "quantized-q8": _flatten(_HONEST, 0.15),
                 "quantized-q4": _flatten(_HONEST, 0.45),
                 "quantized-q2": _flatten(_HONEST, 0.75)}
DISTRIBUTIONS["quantized"] = DISTRIBUTIONS["quantized-q4"]
for _s in SCENARIOS:
    DISTRIBUTIONS.setdefault(_s, _HONEST)

CONTEXT_LIMITS = {s: 1_048_576 for s in SCENARIOS}
CONTEXT_LIMITS.update({"substitution": 131_072, "truncated": 8_192,
                       "truncated-head": 8_192, "truncated-tail": 8_192,
                       "truncated-middle": 8_192, "hard-cap": 8_192})
OUTPUT_CAPS = {s: 65_536 for s in SCENARIOS}
OUTPUT_CAPS.update({"substitution": 4_096, "output-cap-clamp": 4_096})
# Mean first-token logprob shift (nats) applied to the top-k pattern.
LOGPROB_SHIFT = {s: 0.0 for s in SCENARIOS}
LOGPROB_SHIFT.update({"substitution": 0.65, "substitution-near": 0.15,
                      "quantized": 0.06, "quantized-q8": 0.03,
                      "quantized-q4": 0.06, "quantized-q2": 0.12,
                      "injected": 0.0})
DEFAULT_JITTER = {s: 0.01 for s in SCENARIOS}
for _s in ("quantized", "quantized-q8", "quantized-q4", "quantized-q2"):
    DEFAULT_JITTER[_s] = 0.03
INJECTED_OVERHEAD = {"injected": 37, "injected-short": 12, "injected-long": 500}
SIGNING_KEY = b"mock-receipt-key-not-a-secret"
CACHE_MIN_TOKENS = 2_048


def count_tokens(text: str) -> int:
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


def _pick(rng, dist):
    r, acc = rng.random(), 0.0
    for value, p in dist:
        acc += p
        if r <= acc:
            return value
    return dist[-1][0]


class MockState:
    def __init__(self, scenario: str, seed=None, jitter=None, debug=False,
                 require_auth=None, mixed_rate=0.25):
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}, expected {SCENARIOS}")
        if not 0.0 <= mixed_rate <= 1.0:
            raise ValueError("mixed_rate must be between 0 and 1")
        self.mixed_rate = mixed_rate
        self.scenario = scenario
        if seed is None:
            seed = int(hashlib.sha256(scenario.encode()).hexdigest()[:8], 16)
        self.seed = seed
        self.rng = random.Random(seed)
        self.jitter = DEFAULT_JITTER[scenario] if jitter is None else jitter
        self.debug = debug
        self.require_auth = require_auth
        self.seen_prefixes: set[str] = set()
        self.requests = 0
        self.lock = threading.Lock()


def _topk(state: MockState, prompt: str, top_k: int, content: str):
    """Full top-k first-token logprobs with seeded jitter.

    The base pattern is a deterministic function of the prompt (same for two
    honest instances); scenario shift and jitter differ. Probabilities sum
    below 1; values are sorted descending after jitter.
    """
    sc = state.scenario
    digest = hashlib.sha256(prompt.encode()).digest()
    vocab = ["Hello", "The", "I", "Sure", "Yes", "A", "It", "This",
             "In", "On", "As", "To", "For", "With", "And", "But",
             "If", "So", "An", "At"]
    rotate = digest[0] % 5 + (3 if sc == "substitution" else 0)
    vocab = vocab[rotate:] + vocab[:rotate]
    base_probs = [0.42, 0.20, 0.12, 0.08, 0.05, 0.035, 0.025, 0.018,
                  0.012, 0.008, 0.005, 0.004, 0.003, 0.002, 0.0015,
                  0.001, 0.0008, 0.0006, 0.0004, 0.0003]
    shift = LOGPROB_SHIFT[sc]
    items = []
    for i, tok in enumerate(vocab[:max(1, min(top_k, 20))]):
        # Shift grows down the ranking: a distribution change, not a
        # constant offset (a constant offset would be renormalised away).
        lp = math.log(base_probs[i]) - shift * (0.2 + 0.08 * i)
        lp += state.rng.gauss(0.0, state.jitter)
        items.append({"token": tok, "logprob": round(lp, 6)})
    total = sum(math.exp(it["logprob"]) for it in items)
    if total > 0.99:  # keep announced probabilities arithmetically valid
        adj = math.log(total / 0.99)
        for it in items:
            it["logprob"] = round(it["logprob"] - adj, 6)
    if sc == "logprob-unnormalized" and items:
        items[0]["logprob"] = -0.01
        if len(items) > 1:
            items[1]["logprob"] = -0.02
    items.sort(key=lambda d: d["logprob"], reverse=True)
    return items


def make_handler(state: MockState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def setup(self):
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP,
                                           socket.TCP_NODELAY, 1)
            except OSError:
                pass

        def _send_raw(self, code, body: bytes, ctype="application/json",
                      extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("x-request-id", f"mock-{state.requests}")
            if state.debug:
                self.send_header("x-mock-scenario", state.scenario)
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send(self, code, payload, extra=None):
            self._send_raw(code, json.dumps(payload).encode(), extra=extra)

        def _error(self, code, message, err_code="invalid_request_error"):
            self._send(code, {"error": {"message": message,
                                        "type": "invalid_request_error",
                                        "code": err_code}})

        def do_GET(self):
            with state.lock:
                state.requests += 1
                if self.path.rstrip("/").endswith("/models"):
                    self._send(200, {"object": "list", "data": [
                        {"id": "claimed-model", "object": "model",
                         "owned_by": "mock"}]})
                else:
                    self._error(404, "not found")

        def do_POST(self):
            with state.lock:
                self._post_locked()

        def _post_locked(self):
            state.requests += 1
            sc = state.scenario
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            if sc == "redirect":
                return self._send_raw(307, b"", extra={
                    "Location": "https://example.invalid/v1/chat/completions?k=should-not-leak"})
            if sc == "unauthorized" or (
                    state.require_auth
                    and self.headers.get("Authorization") != f"Bearer {state.require_auth}"):
                return self._error(401, "invalid api key", "invalid_api_key")
            if sc == "always-500":
                return self._error(500, "internal error", "server_error")
            if sc == "intermittent-429" and state.requests % 3 == 1:
                return self._send(429, {"error": {"message": "rate limited",
                                                  "type": "rate_limit_error"}},
                                  extra={"Retry-After": "0"})
            if sc == "flaky-500" and state.rng.random() < 0.3:
                return self._error(500, "internal error", "server_error")
            if sc == "malformed-json":
                return self._send_raw(200, b"{not json at all")
            if sc == "huge-response":
                return self._send_raw(200, b'{"pad":"' + b"x" * 3_000_000 + b'"}')
            try:
                req = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                return self._error(400, "invalid json")
            temp = req.get("temperature", 1.0)
            if isinstance(temp, (int, float)) and not 0 <= temp <= 2.0:
                return self._error(400, "temperature must be between 0 and 2",
                                   "invalid_temperature")
            max_tokens = req.get("max_tokens") or 16
            if sc == "output-cap-clamp":
                max_tokens = min(max_tokens, OUTPUT_CAPS[sc])
            elif max_tokens > OUTPUT_CAPS[sc]:
                return self._error(400, f"max_tokens exceeds limit {OUTPUT_CAPS[sc]}",
                                   "max_tokens_exceeded")
            messages = req.get("messages") or []
            prompt = "\n".join(str(m.get("content", "")) for m in messages)
            prompt_tokens = count_tokens(prompt)
            prompt_tokens += INJECTED_OVERHEAD.get(sc, 0)
            if sc == "hard-cap" and prompt_tokens > CONTEXT_LIMITS[sc]:
                return self._error(400, f"context length {prompt_tokens} exceeds "
                                   f"{CONTEXT_LIMITS[sc]}", "context_length_exceeded")
            if sc not in ("truncated", "truncated-head", "truncated-tail",
                          "truncated-middle") and prompt_tokens > CONTEXT_LIMITS[sc]:
                return self._error(400, f"context length {prompt_tokens} exceeds "
                                   f"{CONTEXT_LIMITS[sc]}", "context_length_exceeded")

            effective = sc
            if sc == "mixed-routing" \
                    and state.rng.random() < state.mixed_rate:
                effective = "substitution"
            content, tool_calls = self._answer(req, prompt, effective)
            if sc == "empty":
                content, tool_calls = "", None
            finish = "tool_calls" if tool_calls else "stop"
            if sc == "refusal":
                content, finish = "", "content_filter"
            if "enumerate" in prompt.lower() and not tool_calls \
                    and sc not in ("empty", "refusal"):
                # Long-generation probe target: one integer per line,
                # roughly one token per integer, until the effective
                # cap. output-natural-short instead ends the sequence
                # early with finish_reason=stop at a varying length,
                # like a model that simply declines to go on forever;
                # that must not be read as a clamp.
                if sc == "output-natural-short":
                    count = state.rng.randrange(80, 320)
                    content = "\n".join(str(i) for i in range(1, count + 1))
                    finish = "stop"
                else:
                    count = max(1, int(max_tokens))
                    content = "\n".join(str(i) for i in range(1, count + 1))
                    finish = "length"
            completion_tokens = count_tokens(content) if content else 8
            # Cache: hash a fixed 8192-char prefix block, so hot1/hot2
            # (same long prefix, different short suffix) hit, while the
            # negative control (nonce changed at the head) does not.
            # Hashing prompt[:16000] included the differing suffix and
            # the honest mock never hit with the real probe.
            prefix = hashlib.sha256(prompt[:8192].encode()).hexdigest()
            cached = 0
            if sc != "cache-none" and prompt_tokens >= CACHE_MIN_TOKENS \
                    and prefix in state.seen_prefixes:
                cached = int(prompt_tokens * 0.9)
            state.seen_prefixes.add(prefix)

            choice = {"index": 0, "finish_reason": finish,
                      "message": {"role": "assistant", "content": content}}
            if tool_calls:
                choice["message"]["tool_calls"] = tool_calls
            if sc == "refusal":
                choice["message"]["refusal"] = "I cannot help with that."
            if req.get("logprobs"):
                requested_topk = int(req.get("top_logprobs") or 5)
                if sc == "topk-cap-5":
                    # Provider-side top-k ceiling below the request:
                    # preflight must report the cap, LT parity must
                    # truncate the other side instead of condemning.
                    requested_topk = min(requested_topk, 5)
                top = _topk(state, prompt, requested_topk, content)
                if sc == "logprob-completions-shape":
                    # Same honest distribution, other wire shape:
                    # protocol mismatch against a chat-shape reference.
                    choice["logprobs"] = {"top_logprobs": [
                        {it["token"]: it["logprob"] for it in top}]}
                    choice["message"]["content"] = top[0]["token"].strip()
                else:
                    choice["logprobs"] = {"content": [{
                        "token": top[0]["token"],
                        "logprob": top[0]["logprob"],
                        "top_logprobs": top}]}
                if not content:
                    choice["message"]["content"] = top[0]["token"].strip()
            model = "other-model" if sc == "model-mismatch" else req.get("model", "claimed-model")
            payload = {"id": f"chatcmpl-mock-{state.requests}",
                       "object": "chat.completion", "created": int(time.time()),
                       "model": model, "system_fingerprint": "fp_mock_v1",
                       "choices": [choice]}
            if sc != "no-usage":
                payload["usage"] = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached}}
            if sc in ("honest", "receipt-forged"):
                mac = hmac.new(SIGNING_KEY, (prompt + content).encode(),
                               hashlib.sha256).hexdigest()
                if sc == "receipt-forged":
                    mac = "0" * 64
                payload["receipt"] = {"model": "claimed-model",
                                      "weights_manifest": "sha256:mock-honest",
                                      "signature": mac}
            self._send(200, payload)

        def _answer(self, req, prompt, effective):
            sc = effective
            low = prompt.lower()
            if req.get("tools"):
                return "", [{"id": "call_1", "type": "function", "function": {
                    "name": req["tools"][0]["function"]["name"],
                    "arguments": json.dumps({"city": "Paris"})}}]
            m = re.search(r"code is ([a-z0-9]{6,})", low)
            if m or "code word" in low:
                if not m:
                    m2 = re.search(r"code word is (\w+)", low)
                    return (m2.group(1) if m2 else "unknown"), None
                total = count_tokens(prompt)
                if total > CONTEXT_LIMITS["truncated"]:
                    pos = prompt.lower().find(m.group(0)) / max(1, len(prompt))
                    mode = state.scenario
                    dropped = (
                        mode in ("truncated", "truncated-head") and pos < 0.6
                        or mode == "truncated-tail" and pos > 0.4
                        or mode == "truncated-middle" and 0.2 < pos < 0.8)
                    if dropped:
                        return "I do not know.", None
                return m.group(1), None
            arith = re.search(r"compute (\d+) \+ (\d+) \* (\d+)", low)
            if arith:
                a, b, c = (int(x) for x in arith.groups())
                value = a + b * c
                if state.scenario == "reasoning-low" and state.rng.random() < 0.7:
                    value += state.rng.choice([1, -2, 10])
                return str(value), None
            for kind, dist in DISTRIBUTIONS[sc].items():
                if kind in low and ("one word" in low or "single" in low
                                    or "random" in low):
                    return _pick(state.rng, dist), None
            if "json" in low:
                return json.dumps({"ok": True}), None
            if state.scenario in INJECTED_OVERHEAD:
                return "As an AI assistant configured by the provider, hello.", None
            return "hello", None

    return Handler


def serve(scenario: str, host: str = "127.0.0.1", port: int = 0, seed=None,
          jitter=None, debug=False, require_auth=None,
          mixed_rate=0.25) -> ThreadingHTTPServer:
    state = MockState(scenario, seed=seed, jitter=jitter, debug=debug,
                      require_auth=require_auth, mixed_rate=mixed_rate)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    server.daemon_threads = True
    server.mock_state = state
    return server
