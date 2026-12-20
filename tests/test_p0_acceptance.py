"""P0 acceptance tests from research/v1-review.md (one group per P0).

Localhost mocks / fake clients only, no real keys: the "key" below is a
custom-shaped test string used to prove exact redaction.
"""
import contextlib
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_audit_forge import __version__
from llm_audit_forge.audit import (Budget, BudgetExceeded, Client, audit,
                                   cache_billing_verdict, context_capability,
                                   probe_cache, probe_context, redact,
                                   validate_base_url, _whitelist_headers)
from llm_audit_forge.cli import main
from llm_audit_forge.logprobs import logprob_tracking, parse_top_logprobs
from llm_audit_forge.mock import serve

CUSTOM_KEY = "customkey-1234567890abcdef"


class MockCase(unittest.TestCase):
    def setUp(self):
        self.servers = []
        self.clients = []

    def tearDown(self):
        for c in self.clients:
            c.close()
        for s in self.servers:
            s.shutdown()
            s.server_close()

    def client(self, scenario, seed=1, **kw):
        server = serve(scenario, seed=seed, **kw)
        threading.Thread(target=lambda: server.serve_forever(
            poll_interval=0.05), daemon=True).start()
        self.servers.append(server)
        c = Client(f"http://127.0.0.1:{server.server_address[1]}/v1",
                   "claimed-model")
        self.clients.append(c)
        return c

    def custom_client(self, responder, api_key=None):
        """HTTP server whose responder(req, headers) -> (status, payload, extra)."""
        state = {"requests": 0}

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                state["requests"] += 1
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                try:
                    req = json.loads(raw or b"{}")
                except json.JSONDecodeError:
                    req = {}
                status, payload, extra = responder(req, self.headers)
                body = payload if isinstance(payload, bytes) \
                    else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=lambda: server.serve_forever(
            poll_interval=0.05), daemon=True).start()
        self.servers.append(server)
        c = Client(f"http://127.0.0.1:{server.server_address[1]}/v1",
                   "claimed-model", api_key=api_key)
        self.clients.append(c)
        return c, state

    def run_audit(self, scenario, ref="honest", seed=2, ref_seed=1, **kw):
        kw.setdefault("samples", 40)
        kw.setdefault("lt_samples", 8)
        kw.setdefault("permutations", 499)
        kw.setdefault("bootstrap", 200)
        kw.setdefault("context_sizes", [2000])
        kw.setdefault("reasoning_n", 0)
        return audit(self.client(scenario, seed=seed),
                     self.client(ref, seed=ref_seed) if ref else None, **kw)


def _obs(content="hello", usage=None, model="claimed-model", **choice_kw):
    if usage is None:
        usage = {"prompt_tokens": 10, "completion_tokens": 2,
                 "total_tokens": 12}
    choice = {"message": {"content": content}, "finish_reason": "stop"}
    choice.update(choice_kw)
    return {"validity": "ok", "status": 200,
            "body": {"model": model, "choices": [choice], "usage": usage},
            "headers": [], "latency_s": 0.001, "attempts": 1, "error": None}


class FakeClient:
    """Deterministic in-process endpoint for formal-violation / cache cases."""

    def __init__(self, violate_one_lt_prompt=False, forged_cache=False):
        self.base_url = "http://127.0.0.1:9/v1"
        self.base_url_redacted = self.base_url
        self.model = "claimed-model"
        self.api_key = None
        self.budget = None
        self.violate_one = violate_one_lt_prompt
        self.forged_cache = forged_cache
        self.seen_prefixes = set()
        self.counters = {}

    def _cycle(self, kind, values):
        i = self.counters.get(kind, 0)
        self.counters[kind] = i + 1
        return values[i % len(values)]

    def chat(self, messages, **kw):
        return self.ask(messages[0]["content"], _tools=bool(kw.get("tools")),
                        **kw)

    def ask(self, prompt, _tools=False, **kw):
        if kw.get("temperature", 0) and kw["temperature"] > 2:
            return {"validity": "http_error", "status": 400,
                    "body": {"error": {"message": "bad temperature"}},
                    "headers": [], "latency_s": 0.001, "attempts": 1,
                    "error": "bad temperature"}
        if _tools:
            return _obs("", choice_kw={}) | {}
        low = prompt.lower()
        if kw.get("logprobs"):
            toks = ["Hello", "The", "I", "Sure", "Yes"]
            probs = [0.42, 0.20, 0.12, 0.08, 0.05]
            if self.violate_one and prompt == "Say hello.":
                probs = [0.99, 0.98, 0.12, 0.08, 0.05]  # exp-sum >> 1
            top = [{"token": t, "logprob": math.log(p)}
                   for t, p in zip(toks, probs)]
            return _obs("Hello", logprobs={"content": [{
                "token": "Hello", "logprob": top[0]["logprob"],
                "top_logprobs": top}]})
        m = re.search(r"code is ([a-z0-9]{6,})", low)
        if m:
            return _obs(m.group(1))
        arith = re.search(r"compute (\d+) \+ (\d+) \* (\d+)", low)
        if arith:
            a, b, c = (int(x) for x in arith.groups())
            return _obs(str(a + b * c))
        if "random number" in low:
            return _obs(self._cycle("number", ["7", "7", "7", "3", "9"]))
        if "random color" in low:
            return _obs(self._cycle("color", ["blue", "blue", "green", "red"]))
        if "random letter" in low:
            return _obs(self._cycle("letter", ["a", "a", "k", "m"]))
        if "json" in low:
            return _obs('{"ok": true}')
        if len(prompt) > 10000:  # cache probe
            prefix = prompt[:8192]
            hit = self.forged_cache or prefix in self.seen_prefixes
            self.seen_prefixes.add(prefix)
            cached = 2340 if hit else 0
            return _obs("hello", usage={
                "prompt_tokens": 2600, "completion_tokens": 2,
                "total_tokens": 2602,
                "prompt_tokens_details": {"cached_tokens": cached}})
        words = max(1, len(prompt.split()))
        return _obs("hello", usage={"prompt_tokens": words,
                                    "completion_tokens": 2,
                                    "total_tokens": words + 2})


def _fake_audit(target, reference, **kw):
    kw.setdefault("samples", 40)
    kw.setdefault("lt_samples", 8)
    kw.setdefault("permutations", 499)
    kw.setdefault("bootstrap", 200)
    kw.setdefault("context_sizes", [2000])
    kw.setdefault("reasoning_n", 0)
    return audit(target, reference, **kw)


class P01LogprobsTest(MockCase):
    def test_reference_violations_do_not_condemn_target(self):
        rep = self.run_audit("honest", ref="logprob-unnormalized",
                             seed=42, ref_seed=7)
        self.assertNotEqual(rep["verdict"], "strongly incompatible")
        self.assertEqual(rep["axes"]["identity"]["verdict"], "compatible",
                         rep["flags"])
        lt = rep["probes"]["logprob_tracking"]
        self.assertFalse(lt["available"])
        self.assertIn("reference", lt["reason"])
        self.assertTrue(lt["formal_violations_reference"])
        self.assertEqual(lt["formal_violations_target"], [])

    def test_target_violations_replicated_strong(self):
        rep = self.run_audit("logprob-unnormalized")
        self.assertEqual(rep["axes"]["identity"]["verdict"],
                         "strongly incompatible")
        info = rep["probes"]["logprob_tracking"]["formal_replication_info"]
        self.assertGreaterEqual(len(info["replication_prompts"]), 2)

    def test_single_prompt_violation_suspect_not_strong(self):
        rep = _fake_audit(FakeClient(violate_one_lt_prompt=True), FakeClient())
        self.assertEqual(rep["axes"]["identity"]["verdict"], "suspect",
                         rep["flags"])
        info = rep["probes"]["logprob_tracking"]["formal_replication_info"]
        self.assertEqual(info["replication_prompts"], ["lt0"])

    def test_topk_parity_same_distribution(self):
        probs = [0.42, 0.20, 0.12, 0.08, 0.05, 0.035, 0.025, 0.018, 0.012,
                 0.008, 0.005, 0.004, 0.003, 0.002, 0.0015, 0.001, 0.0008,
                 0.0006, 0.0004, 0.0003]
        row20 = {f"t{i}": math.log(p) for i, p in enumerate(probs)}
        row5 = dict(list(row20.items())[:5])
        per_prompt = {f"lt{i}": {"target": [dict(row5) for _ in range(8)],
                                 "reference": [dict(row20) for _ in range(8)]}
                      for i in range(6)}
        res = logprob_tracking(per_prompt, permutations=99, seed=1,
                               expected_n=8)
        self.assertTrue(res["available"], res)
        self.assertLess(res["S"], 0.01)
        self.assertEqual(res["level"], "compatible")
        self.assertEqual(set(res["top_k_retained"].values()), {5})

    def test_leading_space_and_dict_order_no_violation(self):
        body = {"choices": [{"message": {"content": "Hello"},
                             "logprobs": {"content": [{
                                 "top_logprobs": [
                                     {"token": " Hello", "logprob": -0.9},
                                     {"token": " The", "logprob": -1.6},
                                     {"token": " I", "logprob": -2.1},
                                     {"token": " Sure", "logprob": -2.5},
                                     {"token": " Yes", "logprob": -3.0}]}]}}]}
        _top, _e, violations = parse_top_logprobs(body)
        self.assertEqual(violations, [])
        # Completions dict serialised alphabetically: order is not sorted
        # by logprob and must not be flagged (JSON objects are unordered).
        body2 = {"choices": [{"message": {"content": "x"},
                              "logprobs": {"top_logprobs": [
                                  {"a": -3.0, "b": -0.9, "c": -2.0,
                                   "d": -2.5, "x": -1.6}]}}]}
        _top, _e, violations2 = parse_top_logprobs(body2)
        self.assertEqual(violations2, [])

    def test_nonfinite_logprobs_are_violations_and_excluded(self):
        for bad in (float("nan"), float("-inf"), float("inf")):
            body = {"choices": [{"message": {"content": "Hello"},
                                 "logprobs": {"content": [{
                                     "token": "Hello", "logprob": bad,
                                     "top_logprobs": [
                                         {"token": "Hello", "logprob": bad},
                                         {"token": "The", "logprob": -1.6},
                                         {"token": "I", "logprob": -2.1},
                                         {"token": "Sure", "logprob": -2.5},
                                         {"token": "Yes", "logprob": -3.0}]}]}}]}
            top, _e, violations = parse_top_logprobs(body)
            self.assertIsNone(top)
            self.assertTrue(any("non-finite" in v for v in violations))

    def test_lt_validity_gate(self):
        row = {"a": -0.9, "b": -1.6}
        sparse = {f"lt{i}": {"target": [dict(row)] * 4,
                             "reference": [dict(row)] * 4}
                  for i in range(6)}
        res = logprob_tracking(sparse, permutations=9, expected_n=16)
        self.assertFalse(res["available"])
        self.assertIn("75%", res["reason"])
        few = {f"lt{i}": {"target": [dict(row)] * 8,
                          "reference": [dict(row)] * 8} for i in range(3)}
        res2 = logprob_tracking(few, permutations=9, expected_n=8)
        self.assertFalse(res2["available"])
        self.assertIn(">=4 prompts", res2["reason"])


class P02CacheTest(MockCase):
    def test_honest_mock_actually_hits(self):
        c = self.client("honest")
        records = []
        res = probe_cache(c, 123, records, "target")
        seq = {s["step"]: s["hit_ratio"] for s in res["sequence"]}
        self.assertEqual(seq["cold"], 0.0)
        self.assertGreaterEqual(seq["hot1"], 0.5)
        self.assertGreaterEqual(seq["hot2"], 0.5)
        self.assertEqual(seq["negative_control"], 0.0)

    def test_side_seeds_differ_on_same_deployment(self):
        c = self.client("honest")
        probe_cache(c, 123, [], "target")
        ref = probe_cache(c, 123, [], "reference")
        seq = {s["step"]: s["hit_ratio"] for s in ref["sequence"]}
        self.assertEqual(seq["cold"], 0.0)  # different nonce, no free hit
        self.assertGreaterEqual(seq["hot1"], 0.5)

    def test_honest_with_discount_claimed_billing_compatible(self):
        rep = self.run_audit("honest", seed=42, ref_seed=7,
                             cache_discount_claimed=True)
        self.assertEqual(rep["axes"]["billing_cache"]["verdict"],
                         "compatible", rep["axes"]["billing_cache"])

    def test_cache_none_with_discount_suspect(self):
        rep = self.run_audit("cache-none", cache_discount_claimed=True)
        self.assertEqual(rep["axes"]["billing_cache"]["verdict"], "suspect")

    def test_cache_none_vs_honest_reference_no_discount_suspect(self):
        rep = self.run_audit("cache-none")
        self.assertEqual(rep["axes"]["billing_cache"]["verdict"], "suspect",
                         rep["axes"]["billing_cache"])
        self.assertTrue(any("reference hit ratio" in r for r in
                            rep["axes"]["billing_cache"]["reasons"]))

    def test_forged_cache_negative_control_suspect(self):
        rep = _fake_audit(FakeClient(forged_cache=True), FakeClient())
        self.assertEqual(rep["axes"]["billing_cache"]["verdict"], "suspect",
                         rep["axes"]["billing_cache"])
        self.assertTrue(any("never seen or modified" in r for r in
                            rep["axes"]["billing_cache"]["reasons"]))

    def test_forged_reference_not_used_as_evidence(self):
        def cache(hot, cold=0.0, neg=0.0):
            return {"hot_hit_ratio_mean": hot, "sequence": [
                {"step": "cold", "hit_ratio": cold},
                {"step": "hot1", "hit_ratio": hot},
                {"step": "hot2", "hit_ratio": hot},
                {"step": "negative_control", "hit_ratio": neg}]}
        verdict, _ = cache_billing_verdict(cache(0.0), cache(0.9, neg=0.9),
                                           discount_claimed=False)
        self.assertEqual(verdict, "descriptive only")
        verdict2, _ = cache_billing_verdict(cache(0.9, cold=0.9), cache(0.9),
                                            discount_claimed=False)
        self.assertEqual(verdict2, "suspect")


class P03BudgetTest(MockCase):
    def _budget(self, cap=1.0):
        return Budget(max_requests=10000, max_cost_usd=cap,
                      price_input=100.0, price_output=100.0)

    def test_usage_absent_stops_at_cap(self):
        budget = self._budget()
        sent = 0
        while True:
            try:
                budget.check(prompt_chars=0, max_tokens=16)
            except BudgetExceeded:
                break
            budget.record_attempt()
            budget.record_usage(None)
            sent += 1
            self.assertLess(sent, 1000)
        self.assertLessEqual(budget.cost_reserved_usd, 1.0)
        self.assertLess(sent, 20)  # ~0.104 USD reserved per request
        self.assertFalse(budget.cost_known)

    def test_negative_nan_string_usage_mints_no_credit(self):
        for usage in ({"prompt_tokens": -100000, "completion_tokens": -5},
                      {"prompt_tokens": float("nan"), "completion_tokens": 1},
                      {"prompt_tokens": "10", "completion_tokens": 1},
                      {"prompt_tokens": 10, "completion_tokens": float("inf")}):
            budget = self._budget()
            budget.check(prompt_chars=0, max_tokens=16)
            reserved = budget.cost_reserved_usd
            budget.record_usage(usage)
            self.assertEqual(budget.cost_reserved_usd, reserved)
            self.assertEqual(budget.cost_used_usd, 0.0)
            self.assertFalse(budget.cost_known)

    def test_valid_usage_reconciles_down(self):
        budget = self._budget()
        budget.check(prompt_chars=0, max_tokens=16)
        budget.record_usage({"prompt_tokens": 10, "completion_tokens": 2})
        self.assertAlmostEqual(budget.cost_reserved_usd,
                               budget.cost_used_usd)
        self.assertLess(budget.cost_reserved_usd, 0.01)

    def test_reported_usage_above_worst_blocks_later(self):
        budget = self._budget(cap=0.2)
        budget.check(prompt_chars=0, max_tokens=16)
        budget.record_usage({"prompt_tokens": 100000,
                             "completion_tokens": 100000})
        self.assertGreater(budget.cost_reserved_usd, 0.2)
        with self.assertRaises(BudgetExceeded):
            budget.check(prompt_chars=0, max_tokens=16)

    def test_cli_rejects_nonfinite_negative_and_unpriced_cap(self):
        base = ["audit", "--base-url", "http://127.0.0.1:9/v1",
                "--model", "m", "--dry-run"]
        bad = [["--price-input", "nan"], ["--price-input", "inf"],
               ["--price-output", "-1"], ["--price-cached", "nan"],
               ["--max-cost-usd", "nan", "--price-input", "1",
                "--price-output", "1"],
               ["--max-cost-usd", "-1", "--price-input", "1",
                "--price-output", "1"],
               ["--max-cost-usd", "1"],  # no prices: cap bounds nothing
               ["--max-cost-usd", "1", "--price-input", "1"],
               ["--claimed-output", "-5"], ["--claimed-context", "-100"],
               ["--claimed-context", "0"], ["--timeout", "-1"],
               ["--timeout", "nan"]]
        for extra in bad:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(base + extra), 64, extra)

    def test_no_usage_audit_bounded_by_dollar_cap(self):
        target = self.client("no-usage", seed=2)
        reference = self.client("honest", seed=1)
        rep = audit(target, reference, samples=40, lt_samples=8,
                    permutations=99, bootstrap=50, context_sizes=[2000],
                    reasoning_n=0, prices={"input": 10.0, "output": 10.0},
                    max_cost_usd=0.11)
        self.assertLessEqual(rep["budget"]["cost_reserved_usd"], 0.11 + 1e-9)
        self.assertLessEqual(self.servers[0].mock_state.requests, 10)
        self.assertEqual(rep["verdict"], "inconclusive")


class P04RobustnessTest(MockCase):
    def test_malformed_payloads_produce_report_not_crash(self):
        def payload(content_marker):
            return {"model": "claimed-model",
                    "choices": [{"message": {"content": content_marker},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                              "total_tokens": 12}}
        cases = {
            "content_parts": (200, payload(
                [{"type": "text", "text": "7"}]), None),
            "content_int": (200, payload(7), None),
            "message_string": (200, {"model": "m", "choices": [
                {"message": "hello", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                          "total_tokens": 2}}, None),
            "choices_dict": (200, {"model": "m",
                                   "choices": {"0": {}},
                                   "usage": {}}, None),
            "usage_strings": (200, {**payload("7"), "usage": {
                "prompt_tokens": "10", "completion_tokens": "2",
                "total_tokens": "12"}}, None),
            "usage_nan": (200, {**payload("7"), "usage": {
                "prompt_tokens": float("nan"), "completion_tokens": 2,
                "total_tokens": 12}}, None),
            "usage_negative": (200, {**payload("7"), "usage": {
                "prompt_tokens": -10, "completion_tokens": -2,
                "total_tokens": -12}}, None),
            "error_string_400": (400, {"error": "bad request, plain"}, None),
            "body_list": (200, [1, 2, 3], None),
            "choices_empty": (200, {"model": "m", "choices": [],
                                    "usage": {}}, None),
        }
        for name, (status, body, _extra) in cases.items():
            with self.subTest(case=name):
                target, _state = self.custom_client(
                    lambda req, hdr, s=status, b=body: (s, b, {}))
                reference = self.client("honest", seed=1)
                rep = audit(target, reference, samples=10, lt_samples=4,
                            permutations=99, bootstrap=50,
                            context_sizes=[500], reasoning_n=0)
                self.assertIn(rep["verdict"],
                              ("compatible", "suspect",
                               "strongly incompatible", "inconclusive"))
                # Strict JSON: no Python NaN token may survive.
                json.dumps(rep, allow_nan=False)
                self.assertTrue(rep["observations"])

    def test_content_parts_counted_as_valid(self):
        target, _ = self.custom_client(lambda req, hdr: (200, {
            "model": "claimed-model",
            "choices": [{"message": {"content": [
                {"type": "text", "text": "7"}]},
                "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                      "total_tokens": 12}}, {}))
        obs = target.ask("hi", max_tokens=4)
        self.assertEqual(obs["validity"], "ok")

    def test_bad_port_is_usage_error_not_traceback(self):
        with self.assertRaises(ValueError):
            validate_base_url("http://127.0.0.1:99999/v1")
        with self.assertRaises(ValueError):
            Client("http://127.0.0.1:99999/v1", "m")
        with contextlib.redirect_stderr(io.StringIO()):
            code = main(["audit", "--base-url", "http://127.0.0.1:99999/v1",
                         "--model", "m", "--dry-run"])
        self.assertEqual(code, 64)

    def test_crlf_key_refused_without_echo(self):
        evil = "abc\r\nInjected: 1"
        with self.assertRaises(ValueError) as cm:
            Client("http://127.0.0.1:9/v1", "m", api_key=evil)
        self.assertNotIn("Injected", str(cm.exception))
        os.environ["LAF_TEST_CRLF_KEY"] = evil
        try:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = main(["audit", "--base-url", "http://127.0.0.1:9/v1",
                             "--model", "m", "--api-key-env",
                             "LAF_TEST_CRLF_KEY", "--dry-run"])
            self.assertEqual(code, 64)
            self.assertNotIn("Injected", err.getvalue())
        finally:
            os.environ.pop("LAF_TEST_CRLF_KEY", None)


class P05RedactionTest(MockCase):
    def test_echoed_key_redacted_from_both_reports(self):
        def echo(req, headers):
            key = (headers.get("Authorization") or "").removeprefix("Bearer ")
            return 200, {"model": key,
                         "choices": [{"message": {"content": "7"},
                                      "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 10,
                                   "completion_tokens": 2,
                                   "total_tokens": 12}}, \
                {"x-request-id": key}
        target, _ = self.custom_client(echo, api_key=CUSTOM_KEY)
        reference = self.client("honest", seed=1)
        rep = audit(target, reference, samples=10, lt_samples=0,
                    permutations=99, bootstrap=50, context_sizes=[500],
                    reasoning_n=0)
        self.assertNotIn(CUSTOM_KEY, json.dumps(rep))

        # Full CLI path: key from env, reports on disk, stdout clean.
        os.environ["LAF_TEST_ECHO_KEY"] = CUSTOM_KEY
        try:
            with tempfile.TemporaryDirectory() as d:
                out = os.path.join(d, "report.json")
                md = os.path.join(d, "report.md")
                target2, _ = self.custom_client(echo)
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout), \
                        contextlib.redirect_stderr(io.StringIO()):
                    code = main([
                        "audit", "--base-url", target2.base_url,
                        "--model", "claimed-model",
                        "--api-key-env", "LAF_TEST_ECHO_KEY",
                        "--reference-base-url", reference.base_url,
                        "--reference-model", "claimed-model",
                        "--samples", "10", "--lt-samples", "0",
                        "--out", out, "--markdown", md])
                self.assertIn(code, (0, 2, 3, 4))
                self.assertNotIn(CUSTOM_KEY, Path(out).read_text())
                self.assertNotIn(CUSTOM_KEY, Path(md).read_text())
                self.assertNotIn(CUSTOM_KEY, stdout.getvalue())
        finally:
            os.environ.pop("LAF_TEST_ECHO_KEY", None)

    def test_location_userinfo_stripped(self):
        headers = _whitelist_headers(
            [("Location", "https://user:motdepasse@hote.example:8443/x?k=1")])
        loc = dict(headers)["location"]
        self.assertEqual(loc, "https://hote.example:8443/x")
        self.assertNotIn("motdepasse", loc)
        target, _ = self.custom_client(lambda req, hdr: (
            307, b"", {"Location": "https://user:motdepasse@hote.example/x"}))
        obs = target.ask("hi", max_tokens=1)
        self.assertNotIn("motdepasse", dict(obs["headers"])["location"])

    def test_redact_exact_custom_key(self):
        self.assertNotIn(CUSTOM_KEY,
                         redact(f"echo {CUSTOM_KEY} end",
                                secrets=[CUSTOM_KEY], limit=None))


class P06PreflightTest(MockCase):
    def test_existing_out_refused_before_any_request(self):
        target = self.client("honest", seed=2)
        server = self.servers[-1]
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "report.json"
            out.write_text("{}")
            with contextlib.redirect_stderr(io.StringIO()):
                code = main(["audit", "--base-url", target.base_url,
                             "--model", "claimed-model", "--samples", "10",
                             "--out", str(out)])
            self.assertEqual(code, 64)
            self.assertEqual(server.mock_state.requests, 0)

    def test_other_output_preflight_failures(self):
        base = ["audit", "--base-url", "http://127.0.0.1:9/v1",
                "--model", "m", "--samples", "10"]
        with tempfile.TemporaryDirectory() as d:
            existing = Path(d) / "r.md"
            existing.write_text("x")
            link = Path(d) / "link.json"
            link.symlink_to(existing)
            cases = [["--markdown", str(existing)],
                     ["--out", str(Path(d) / "same"),
                      "--markdown", str(Path(d) / "same")],
                     ["--out", str(link), "--force"],
                     ["--out", str(Path(d) / "missing-dir" / "r.json")],
                     ["--out", d]]
            for extra in cases:
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(base + extra), 64, extra)


class P07ContextTest(MockCase):
    def test_hard_cap_at_claim_not_suspect(self):
        rep = self.run_audit("hard-cap", claimed_context=8192,
                             context_sizes=[8192])
        self.assertNotEqual(rep["axes"]["capability"]["verdict"], "suspect",
                            rep["axes"]["capability"])
        outcomes = {c["outcome"] for c in rep["probes"]["context"]}
        self.assertIn("rejected_http_error", outcomes)
        self.assertTrue(all(not c["judged_within_claim"]
                            for c in rep["probes"]["context"]))

    def test_truncated_still_suspect(self):
        rep = self.run_audit("truncated", claimed_context=32768,
                             context_sizes=[16000])
        self.assertEqual(rep["axes"]["capability"]["verdict"], "suspect")

    def test_coverage_cap_descriptive(self):
        rep = self.run_audit("honest", seed=42, ref_seed=7,
                             claimed_context=128000, context_sizes=[2000])
        self.assertEqual(rep["axes"]["capability"]["verdict"],
                         "descriptive only", rep["axes"]["capability"])
        self.assertTrue(any("coverage incomplete" in r for r in
                            rep["axes"]["capability"]["reasons"]))

    def test_judged_in_tokens_not_words(self):
        def entry(outcome, status, reported, size=16000):
            judged = reported is not None and reported <= 32768
            if reported is None:
                judged = size <= 0.9 * 32768
            return {"size_words_approx": size, "depth": 0.0,
                    "outcome": outcome, "status": status,
                    "prompt_tokens_reported": reported,
                    "judged_within_claim": judged}
        # Rejected, but the prompt actually exceeded the claim in tokens.
        verdict, _ = context_capability(
            [entry("rejected_http_error", 400, 40000)], 32768)
        self.assertNotEqual(verdict, "suspect")
        # Rejected within the claim in tokens: suspect.
        verdict, _ = context_capability(
            [entry("rejected_http_error", 400, 16010)], 32768)
        self.assertEqual(verdict, "suspect")
        # Usage absent, size above 90% of claim: not judged.
        verdict, _ = context_capability(
            [entry("rejected_http_error", 400, None, size=32000)], 32768)
        self.assertNotEqual(verdict, "suspect")

    def test_silent_failure_replicated_once(self):
        class Flaky:
            def __init__(self, fail_first):
                self.calls = 0
                self.fail_first = fail_first

            def ask(self, prompt, **kw):
                self.calls += 1
                code = re.search(r"code is ([a-z0-9]+)", prompt).group(1)
                content = "unknown" if self.calls <= self.fail_first else code
                return _obs(content, usage={"prompt_tokens": 2000,
                                            "completion_tokens": 2,
                                            "total_tokens": 2002})
        records = []
        res = probe_context(Flaky(fail_first=1), 32768, [2000], 1, records)
        self.assertEqual(res[0]["outcome"], "recalled")
        self.assertEqual(res[0]["attempts"], 2)
        res2 = probe_context(Flaky(fail_first=99), 32768, [2000], 1, [])
        self.assertEqual(res2[0]["outcome"], "recall_failed_silent")
        self.assertEqual(res2[0]["attempts"], 2)


class P08ReadmeDryRunTest(unittest.TestCase):
    def test_version_honest(self):
        self.assertEqual(__version__, "0.12.0")

    def test_dry_run_counts_replication_reserve(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = main(["audit", "--base-url", "http://127.0.0.1:9/v1",
                         "--model", "m",
                         "--reference-base-url", "http://127.0.0.1:10/v1",
                         "--claimed-context", "128000",
                         "--claimed-output", "16384", "--dry-run"])
        self.assertEqual(code, 0)
        plan = json.loads(stdout.getvalue())
        self.assertEqual(plan["planned_requests"], 891)
        self.assertEqual(plan["replication_reserve_requests"], 360)
        self.assertEqual(plan["lt_formal_replication_reserve_requests"], 192)
        self.assertEqual(plan["output_clamp_replication_reserve_requests"], 1)
        self.assertEqual(plan["planned_requests_max_with_replication"], 1444)
        self.assertEqual(plan["context_sizes_words"], [32000, 64000, 115200])


if __name__ == "__main__":
    unittest.main()
