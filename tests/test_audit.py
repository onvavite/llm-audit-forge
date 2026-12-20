import json
import os
import stat
import sys
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_audit_forge.audit import (Budget, Client, audit, jsd, redact,
                                   validate_base_url)
from llm_audit_forge.cli import EXIT_CODES, _write_atomic, main
from llm_audit_forge.logprobs import logprob_tracking, parse_top_logprobs
from llm_audit_forge.mock import serve
from llm_audit_forge.stats import (holm_adjust, normalize_answer,
                                   permutation_jsd, simulate_jsd,
                                   wilson_interval)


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
        port = server.server_address[1]
        c = Client(f"http://127.0.0.1:{port}/v1", "claimed-model")
        self.clients.append(c)
        return c

    def run_audit(self, scenario, ref="honest", seed=2, ref_seed=1, **kw):
        kw.setdefault("samples", 40)
        kw.setdefault("lt_samples", 8)
        kw.setdefault("permutations", 499)
        kw.setdefault("bootstrap", 200)
        kw.setdefault("context_sizes", [2000])
        kw.setdefault("reasoning_n", 0)
        return audit(self.client(scenario, seed=seed),
                     self.client(ref, seed=ref_seed) if ref else None, **kw)


class StatsTest(unittest.TestCase):
    def test_jsd_bounds(self):
        self.assertEqual(jsd(Counter({"a": 10}), Counter({"a": 10})), 0.0)
        self.assertAlmostEqual(jsd(Counter({"a": 10}), Counter({"b": 10})), 1.0)

    def test_normalization_ontology(self):
        self.assertEqual(normalize_answer("number", "The answer is Seven."), "7")
        self.assertEqual(normalize_answer("number", "quarante-deux"), "42")
        self.assertEqual(normalize_answer("color", "La couleur est bleu!"), "blue")
        self.assertEqual(normalize_answer("letter", "Letter: K."), "k")
        self.assertEqual(normalize_answer("color", "something else entirely"),
                         "other")

    def test_permutation_p_never_zero(self):
        res = permutation_jsd(["a"] * 50, ["b"] * 50, permutations=99, seed=1)
        self.assertGreater(res["p_value"], 0)
        self.assertLessEqual(res["p_value"], 0.02)

    def test_holm_and_wilson(self):
        adj = holm_adjust([0.01, 0.04, 0.03])
        self.assertAlmostEqual(adj[0], 0.03)
        self.assertTrue(all(0 <= a <= 1 for a in adj))
        lo, hi = wilson_interval(0, 200)
        self.assertEqual(lo, 0.0)
        self.assertLess(hi, 0.03)

    def test_simulation_reproducible_small(self):
        a = simulate_jsd(0.0, 100, runs=20, permutations=49, seed=7)
        b = simulate_jsd(0.0, 100, runs=20, permutations=49, seed=7)
        self.assertEqual(a, b)


class UrlSecurityTest(unittest.TestCase):
    def test_http_remote_refused(self):
        with self.assertRaises(ValueError):
            validate_base_url("http://provider.example/v1")

    def test_http_loopback_ok_and_allow_http(self):
        self.assertTrue(validate_base_url("http://127.0.0.1:8765/v1"))
        self.assertTrue(validate_base_url("http://provider.example/v1",
                                          allow_http=True))

    def test_userinfo_and_query_refused(self):
        with self.assertRaises(ValueError):
            validate_base_url("https://user:pass@provider.example/v1")
        with self.assertRaises(ValueError):
            validate_base_url("https://provider.example/v1?api_key=abc")

    def test_redact_secrets(self):
        out = redact("failed with Bearer abcdefgh12345678 and sk-abcdefgh1234")
        self.assertNotIn("abcdefgh12345678", out)
        self.assertNotIn("sk-abcdefgh", out)


class TransportTest(MockCase):
    def test_redirect_not_followed_no_auth_leak(self):
        c = self.client("redirect")
        c.api_key = "test-key-not-a-secret"
        obs = c.ask("hi", max_tokens=1)
        self.assertEqual(obs["status"], 307)
        self.assertEqual(obs["validity"], "http_error")
        loc = dict(obs["headers"]).get("location", "")
        self.assertNotIn("should-not-leak", loc)

    def test_malformed_json_is_observation_not_crash(self):
        obs = self.client("malformed-json").ask("hi", max_tokens=1)
        self.assertEqual(obs["validity"], "malformed")

    def test_huge_response_bounded(self):
        obs = self.client("huge-response").ask("hi", max_tokens=1)
        self.assertEqual(obs["validity"], "malformed")

    def test_no_scenario_header_leak(self):
        obs = self.client("honest").ask("hi", max_tokens=1)
        self.assertNotIn("x-mock-scenario", dict(obs["headers"]))

    def test_retry_on_429_then_success(self):
        obs = self.client("intermittent-429").ask("hi", max_tokens=1)
        self.assertEqual(obs["validity"], "ok")
        self.assertGreaterEqual(obs["attempts"], 1)

    def test_budget_request_cap(self):
        budget = Budget(max_requests=2)
        c = self.client("honest")
        c.budget = budget
        c.ask("hi", max_tokens=1)
        c.ask("hi", max_tokens=1)
        obs = c.ask("hi", max_tokens=1)
        self.assertEqual(obs["validity"], "budget_exceeded")
        self.assertEqual(budget.requests_used, 2)


class VerdictTest(MockCase):
    def test_honest_different_seeds_compatible(self):
        rep = self.run_audit("honest", seed=42, ref_seed=7)
        self.assertEqual(rep["verdict"], "compatible", rep["flags"])
        self.assertNotIn("score", rep)
        self.assertEqual(rep["axes"]["identity"]["verdict"], "compatible")

    def test_substitution_strong_after_replication(self):
        # Since 0.12.0 the sequential e-process strong gate stops
        # fingerprint collection early (anytime alpha 0.0001 plus
        # JSD >= 0.12), which replaces the replication lot for this
        # scenario; the verdict is unchanged, requests are fewer.
        rep = self.run_audit("substitution")
        self.assertEqual(rep["verdict"], "strongly incompatible", rep["flags"])
        eproc = rep["probes"]["sequential_eprocess"]
        self.assertTrue(eproc["stopped_early"])
        self.assertGreaterEqual(eproc["peak_wealth"], 10000)

    def test_quantized_suspect_via_lt(self):
        rep = self.run_audit("quantized")
        self.assertEqual(rep["axes"]["identity"]["verdict"], "suspect",
                         rep["flags"])
        self.assertGreater(rep["probes"]["logprob_tracking"]["S"], 0.02)

    def test_substitution_near_at_least_suspect(self):
        rep = self.run_audit("substitution-near")
        self.assertIn(rep["axes"]["identity"]["verdict"],
                      ("suspect", "strongly incompatible"))

    def test_no_reference_inconclusive_never_compatible(self):
        rep = self.run_audit("honest", ref=None)
        self.assertEqual(rep["verdict"], "inconclusive")
        self.assertEqual(rep["axes"]["identity"]["verdict"], "descriptive only")
        self.assertIsNone(rep["triage_index_secondary"])

    def test_both_unauthorized_inconclusive(self):
        rep = self.run_audit("unauthorized", ref="unauthorized")
        self.assertEqual(rep["verdict"], "inconclusive")
        self.assertEqual(rep["axes"]["identity"]["verdict"], "inconclusive")

    def test_reference_failing_inconclusive_not_incompatible(self):
        rep = self.run_audit("honest", ref="always-500")
        self.assertEqual(rep["verdict"], "inconclusive")
        self.assertNotEqual(rep["axes"]["identity"]["verdict"],
                            "strongly incompatible")

    def test_empty_responses_inconclusive(self):
        rep = self.run_audit("empty")
        self.assertEqual(rep["verdict"], "inconclusive")

    def test_refusal_not_counted_as_distribution(self):
        rep = self.run_audit("refusal")
        self.assertEqual(rep["verdict"], "inconclusive")

    def test_injected_overhead_suspect(self):
        rep = self.run_audit("injected")
        self.assertEqual(rep["axes"]["identity"]["verdict"], "suspect")
        self.assertAlmostEqual(
            rep["probes"]["tokenizer"]["intercept_tokens"], 37, delta=2)

    def test_tokenizer_none_is_not_match(self):
        rep = self.run_audit("no-usage", ref="no-usage")
        self.assertEqual(rep["probes"]["tokenizer"]["verdict"], "inconclusive")

    def test_model_mismatch_flagged(self):
        rep = self.run_audit("model-mismatch")
        self.assertEqual(rep["axes"]["identity"]["verdict"], "suspect")

    def test_receipt_unverified_no_evidence_upgrade(self):
        rep = self.run_audit("honest", seed=3)
        self.assertTrue(rep["probes"]["receipt"]["present"])
        self.assertFalse(rep["probes"]["receipt"]["verified"])
        self.assertNotIn("receipt", rep["evidence_level"])
        self.assertEqual(rep["axes"]["provenance"]["verdict"], "inconclusive")

    def test_forged_receipt_same_treatment(self):
        rep = self.run_audit("receipt-forged")
        self.assertNotIn("receipt", rep["evidence_level"])

    def test_logprob_unnormalized_formal_violation(self):
        rep = self.run_audit("logprob-unnormalized")
        self.assertTrue(rep["probes"]["logprob_tracking"]["formal_violations"])
        self.assertEqual(rep["axes"]["identity"]["verdict"],
                         "strongly incompatible")

    def test_truncated_context_vs_claim(self):
        rep = self.run_audit("truncated", claimed_context=32768,
                             context_sizes=[16000])
        self.assertEqual(rep["axes"]["capability"]["verdict"], "suspect")
        outcomes = {c["outcome"] for c in rep["probes"]["context"]}
        self.assertIn("recall_failed_silent", outcomes)

    def test_hard_cap_distinguished_from_silent(self):
        rep = self.run_audit("hard-cap", claimed_context=32768,
                             context_sizes=[16000])
        outcomes = {c["outcome"] for c in rep["probes"]["context"]}
        self.assertIn("rejected_http_error", outcomes)

    def test_small_claimed_context_no_flag(self):
        rep = self.run_audit("truncated", claimed_context=4000,
                             context_sizes=[2000])
        self.assertNotEqual(rep["axes"]["capability"]["verdict"], "suspect")

    def test_no_claimed_context_descriptive(self):
        rep = self.run_audit("truncated", context_sizes=[16000])
        self.assertEqual(rep["axes"]["capability"]["verdict"],
                         "descriptive only")

    def test_cache_none_flagged_only_when_discount_claimed(self):
        rep = self.run_audit("cache-none", cache_discount_claimed=True)
        self.assertEqual(rep["axes"]["billing_cache"]["verdict"], "suspect")
        rep2 = self.run_audit("cache-none", ref="cache-none")
        self.assertNotEqual(rep2["axes"]["billing_cache"]["verdict"], "suspect")

    def test_reasoning_low_flagged(self):
        rep = self.run_audit("reasoning-low", reasoning_n=30)
        self.assertEqual(rep["axes"]["capability"]["verdict"], "suspect",
                         rep["axes"]["capability"]["reasons"])

    def test_limits_probe_disabled_without_claim(self):
        rep = self.run_audit("honest", seed=5)
        self.assertEqual(rep["probes"]["limits"]["verdict"],
                         "descriptive only")

    def test_limits_probe_bounded_by_budget(self):
        rep = self.run_audit("honest", seed=5, claimed_output=65536,
                             prices={"input": 1.0, "output": 100.0},
                             max_cost_usd=0.001)
        self.assertEqual(rep["probes"]["limits"]["verdict"], "inconclusive")
        self.assertIn("not sent", rep["probes"]["limits"]["reason"])

    def test_request_cap_respected_in_audit(self):
        rep = self.run_audit("honest", seed=5, max_requests=50)
        self.assertLessEqual(rep["budget"]["requests_used"], 50)
        self.assertEqual(rep["verdict"], "inconclusive")

    def test_mixed_routing_detected_or_bounded(self):
        # 25% mixed routing at samples=100: suspect (review measured
        # 6/6 suspect at this size; at samples=60 it is borderline).
        # Per-request observations are preserved for mixture analysis.
        rep = self.run_audit("mixed-routing", samples=100)
        self.assertIn(rep["axes"]["identity"]["verdict"],
                      ("suspect", "strongly incompatible"))
        fp_obs = [o for o in rep["observations"]
                  if o["probe"].startswith("fingerprint:")]
        self.assertGreater(len(fp_obs), 500)


class LogprobUnitTest(unittest.TestCase):
    def test_parse_chat_shape_and_violations(self):
        body = {"choices": [{"message": {"content": "Hello"},
                             "logprobs": {"content": [{
                                 "token": "Hello", "logprob": -0.01,
                                 "top_logprobs": [
                                     {"token": "Hello", "logprob": -0.01},
                                     {"token": "The", "logprob": -0.02},
                                     {"token": "I", "logprob": -3.0},
                                     {"token": "A", "logprob": -4.0},
                                     {"token": "It", "logprob": -5.0}]}]}}]}
        top, emitted, violations = parse_top_logprobs(body)
        self.assertEqual(emitted, "Hello")
        self.assertTrue(any("sum of exp" in v for v in violations))

    def test_parse_completions_shape(self):
        body = {"choices": [{"message": {"content": "x"},
                             "logprobs": {"top_logprobs": [
                                 {"x": -0.5, "y": -1.5}]}}]}
        top, _, violations = parse_top_logprobs(body)
        self.assertEqual(top, {"x": -0.5, "y": -1.5})

    def test_lt_unavailable_without_data(self):
        res = logprob_tracking({"p": {"target": [], "reference": []}})
        self.assertFalse(res["available"])


class CliTest(MockCase):
    def test_exit_codes_distinct(self):
        self.assertEqual(EXIT_CODES, {"compatible": 0, "suspect": 2,
                                      "strongly incompatible": 3,
                                      "inconclusive": 4})

    def test_missing_key_env_usage_64(self):
        os.environ.pop("LAF_MISSING_KEY_XYZ", None)
        code = main(["audit", "--base-url", "http://127.0.0.1:9/v1",
                     "--model", "m", "--api-key-env", "LAF_MISSING_KEY_XYZ"])
        self.assertEqual(code, 64)

    def test_bad_samples_usage_64(self):
        code = main(["audit", "--base-url", "http://127.0.0.1:9/v1",
                     "--model", "m", "--samples", "5"])
        self.assertEqual(code, 64)

    def test_http_remote_usage_64(self):
        code = main(["audit", "--base-url", "http://provider.example/v1",
                     "--model", "m"])
        self.assertEqual(code, 64)

    def test_dry_run_no_calls(self):
        code = main(["audit", "--base-url", "http://127.0.0.1:9/v1",
                     "--model", "m", "--dry-run"])
        self.assertEqual(code, 0)

    def test_atomic_write_0600_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "report.json")
            _write_atomic(path, "{}", force=False)
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            with self.assertRaises(ValueError):
                _write_atomic(path, "{}", force=False)
            link = os.path.join(d, "link.json")
            os.symlink(path, link)
            with self.assertRaises(ValueError):
                _write_atomic(link, "{}", force=True)


if __name__ == "__main__":
    unittest.main()
