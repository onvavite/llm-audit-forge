"""Lot A3 integration tests (20 Dec 2026 upstream executions).

Sources, executed in isolation before integration, no upstream code
copied: Mohamed7415/fpverify bcd60d9 (MIT, 55/55 tests, e-process
FAIL in 41 mock requests), ToseaAI/llm-fingerprint-detector 94dc446
(MIT, 44/44 tests; generic-key fallback, literal CLI key and
match-despite-protocol-mismatch observed), timothee-chauvin/
track-llm-apis f2d1115 (no licence, ideas only: positive seed, top-k
ceiling preflight, template invariant, tolerance-checked equivalence).
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import threading
import unittest
from collections import Counter
from unittest import mock as umock

from llm_audit_forge.audit import (FINGERPRINT_PROMPTS, Client, audit,
                                   collect_fingerprint, collect_logprobs)
from llm_audit_forge.cli import _check_generic_key_env, _key, main
from llm_audit_forge.logprobs import logprob_shape
from llm_audit_forge.mock import serve
from llm_audit_forge.stats import (FingerprintEProcess, jsd_counts,
                                   jsd_probs, simulate_eprocess)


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

    def run_audit(self, scenario, ref="honest", seed=2, ref_seed=1, **kw):
        kw.setdefault("samples", 60)
        kw.setdefault("lt_samples", 12)
        kw.setdefault("permutations", 499)
        kw.setdefault("bootstrap", 200)
        kw.setdefault("context_sizes", [2000])
        kw.setdefault("reasoning_n", 10)
        return audit(self.client(scenario, seed=seed),
                     self.client(ref, seed=ref_seed) if ref else None, **kw)


def recompute_wealth(pair_sequence, betting_fraction=0.5, smoothing=1.0,
                     odds_clip=20.0):
    """Independent recomputation from report fields only."""
    counts = {}
    wealth = peak = 1.0
    for prompt, target_label, reference_label in pair_sequence:
        sides = counts.setdefault(prompt, {"target": Counter(),
                                           "reference": Counter()})
        if target_label == reference_label:
            e_value = 1.0
        else:
            def odds(label):
                raw = (sides["target"].get(label, 0) + smoothing) / \
                    (sides["reference"].get(label, 0) + smoothing)
                return min(odds_clip, max(1.0 / odds_clip, raw))
            ot, orr = odds(target_label), odds(reference_label)
            e_value = 1.0 - betting_fraction + betting_fraction * \
                2.0 * ot / (ot + orr)
        wealth *= e_value
        peak = max(peak, wealth)
        sides["target"][target_label] += 1
        sides["reference"][reference_label] += 1
    return wealth, peak


class EProcessUnitTest(unittest.TestCase):
    def test_pair_evariable_averages_to_one_under_null(self):
        # Conditional on the unordered pair, the two assignments must
        # average to exactly 1 for any predictable odds: this is the
        # anytime-validity mechanism, checked to 1e-12.
        proc = FingerprintEProcess()
        for t, r in [("a", "b")] * 5 + [("a", "a")] * 3:
            proc.update("number", t, r)
        wealth_before = proc.wealth
        clone_a = FingerprintEProcess()
        clone_b = FingerprintEProcess()
        for target in (clone_a, clone_b):
            for t, r in [("a", "b")] * 5 + [("a", "a")] * 3:
                target.update("number", t, r)
        e_ab = clone_a.update("number", "a", "b")
        e_ba = clone_b.update("number", "b", "a")
        self.assertAlmostEqual((e_ab + e_ba) / 2.0, 1.0, places=12)
        self.assertEqual(proc.wealth, wealth_before)

    def test_disjoint_labels_cross_strong_gate(self):
        proc = FingerprintEProcess()
        for kind in FINGERPRINT_PROMPTS:
            for _ in range(30):
                proc.update(kind, "target-only", "reference-only")
        self.assertTrue(proc.strong_gate_met())
        self.assertIn("10000", proc.crossing_pair)
        wealth, peak = recompute_wealth(proc.pair_sequence)
        self.assertAlmostEqual(math.log10(wealth),
                               math.log10(proc.wealth), places=9)
        self.assertAlmostEqual(math.log10(peak),
                               math.log10(proc.peak_wealth), places=9)

    def test_same_labels_never_grow_wealth(self):
        proc = FingerprintEProcess()
        for kind in FINGERPRINT_PROMPTS:
            for _ in range(60):
                proc.update(kind, "7", "7")
        self.assertEqual(proc.wealth, 1.0)
        self.assertFalse(proc.suspect_gate_met())

    def test_simulation_calibration_and_power(self):
        aa = simulate_eprocess(0.0, runs=200, seed=20261220)
        # Ville bound is alpha=0.01 for wealth 100; 0/200 measured.
        self.assertEqual(aa["crossings"]["100"]["count"], 0)
        self.assertEqual(aa["suspect_gate"]["count"], 0)
        power = simulate_eprocess(0.10, runs=200, seed=20261223)
        self.assertGreater(power["crossings"]["100"]["rate"], 0.9)
        self.assertGreater(power["suspect_gate"]["rate"], 0.8)
        self.assertIsNotNone(power["median_pairs_to_cross_100"])


class EProcessMockTest(MockCase):
    def test_substitution_stops_early_and_stays_strong(self):
        rep = self.run_audit("substitution")
        eproc = rep["probes"]["sequential_eprocess"]
        self.assertEqual(rep["verdict"], "strongly incompatible",
                         rep["flags"])
        self.assertTrue(eproc["stopped_early"])
        self.assertGreaterEqual(eproc["peak_wealth"], 10000)
        self.assertGreaterEqual(min(eproc["pairs_per_prompt"].values()), 30)
        self.assertLess(eproc["pairs"], 180)  # full lot would be 180
        fp_records = [r for r in rep["observations"]
                      if r["probe"].startswith("fingerprint:")]
        self.assertLess(len(fp_records), 360)
        # Report is recalculable by independent code.
        wealth, peak = recompute_wealth(
            eproc["pair_sequence"],
            betting_fraction=eproc["betting_fraction"],
            smoothing=eproc["smoothing"], odds_clip=eproc["odds_clip"])
        self.assertAlmostEqual(math.log10(wealth),
                               math.log10(eproc["wealth"]), places=9)
        self.assertAlmostEqual(math.log10(peak),
                               math.log10(eproc["peak_wealth"]), places=9)
        # observed_counts cover all valid labels.
        for kind in FINGERPRINT_PROMPTS:
            for side in ("target", "reference"):
                self.assertEqual(
                    sum(eproc["observed_counts"][kind][side].values()),
                    sum(rep["probes"]["fingerprint_distributions"]
                        [side][kind].values()))

    def test_honest_no_eprocess_accusation(self):
        rep = self.run_audit("honest", seed=42, ref_seed=7)
        eproc = rep["probes"]["sequential_eprocess"]
        self.assertEqual(rep["verdict"], "compatible", rep["flags"])
        self.assertFalse(eproc["stopped_early"])
        self.assertFalse(eproc["suspect_gate_met"])
        self.assertEqual(eproc["pairs"], 180)
        self.assertEqual(eproc["alpha"], 0.01)
        self.assertEqual(eproc["threshold"], 100.0)


class ProtocolGuardTest(MockCase):
    def test_shape_detection(self):
        chat = {"choices": [{"logprobs": {"content": [
            {"token": "Hello", "top_logprobs": []}]}}]}
        completions = {"choices": [{"logprobs": {
            "top_logprobs": [{"Hello": -0.1}]}}]}
        self.assertEqual(logprob_shape(chat), "chat")
        self.assertEqual(logprob_shape(completions), "completions")
        self.assertIsNone(logprob_shape({"choices": [{}]}))
        self.assertIsNone(logprob_shape(None))

    def test_protocol_mismatch_blocks_compatible(self):
        rep = self.run_audit("logprob-completions-shape",
                             seed=42, ref_seed=7)
        protocol = rep["probes"]["protocol"]
        self.assertTrue(protocol["protocol_mismatch"])
        self.assertEqual(protocol["dominant_logprob_shape"],
                         {"target": "completions", "reference": "chat"})
        self.assertFalse(rep["probes"]["logprob_tracking"]["available"])
        self.assertEqual(rep["axes"]["identity"]["verdict"],
                         "inconclusive")
        self.assertNotEqual(rep["verdict"], "compatible")

    def test_topk_cap_reported_not_condemned(self):
        rep = self.run_audit("topk-cap-5", seed=42, ref_seed=7)
        protocol = rep["probes"]["protocol"]
        self.assertEqual(protocol["top_logprobs_requested"], 20)
        self.assertEqual(protocol["observed_topk_median"],
                         {"target": 5.0, "reference": 20.0})
        self.assertFalse(protocol["protocol_mismatch"])
        lt = rep["probes"]["logprob_tracking"]
        self.assertTrue(lt["available"], lt)
        self.assertEqual(set(lt["top_k_retained"].values()), {5})
        self.assertEqual(rep["axes"]["identity"]["verdict"], "compatible")


class KeyGuardTest(unittest.TestCase):
    def test_no_generic_fallback(self):
        with umock.patch.dict(os.environ,
                              {"OPENAI_API_KEY": "dummy-not-real"}):
            self.assertIsNone(_key(None))
            self.assertIsNone(_key(""))

    def test_literal_key_refused_without_echo(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            code = main(["audit", "--base-url", "https://example.com/v1",
                         "--model", "m", "--api-key", "dummy-literal",
                         "--dry-run"])
        self.assertEqual(code, 64)
        self.assertNotIn("dummy-literal", out.getvalue() + err.getvalue())
        self.assertIn("--api-key-env", err.getvalue())

    def test_generic_key_env_refused_for_third_party_host(self):
        with self.assertRaises(ValueError):
            _check_generic_key_env("OPENAI_API_KEY",
                                   "https://provider.example/v1", False)
        # Matching host, loopback mock and explicit override all pass.
        _check_generic_key_env("OPENAI_API_KEY",
                               "https://api.openai.com/v1", False)
        _check_generic_key_env("OPENAI_API_KEY",
                               "http://127.0.0.1:8765/v1", False)
        _check_generic_key_env("OPENAI_API_KEY",
                               "https://provider.example/v1", True)
        _check_generic_key_env("TARGET_KEY",
                               "https://provider.example/v1", False)

    def test_generic_key_env_cli_dry_run(self):
        env = {"OPENAI_API_KEY": "dummy-not-real"}
        with umock.patch.dict(os.environ, env):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(err):
                code = main(["audit", "--base-url",
                             "https://provider.example/v1", "--model", "m",
                             "--api-key-env", "OPENAI_API_KEY",
                             "--dry-run"])
            self.assertEqual(code, 64)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(err):
                code = main(["audit", "--base-url",
                             "https://provider.example/v1", "--model", "m",
                             "--api-key-env", "OPENAI_API_KEY",
                             "--allow-generic-key-env", "--dry-run"])
            self.assertEqual(code, 0, err.getvalue())


class TrackIdeasTest(unittest.TestCase):
    def test_positive_seed_and_topk_validation_cli(self):
        for extra in (["--seed", "0"], ["--seed", "-3"],
                      ["--top-logprobs", "21"], ["--top-logprobs", "1"]):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(err):
                code = main(["audit", "--base-url",
                             "https://provider.example/v1", "--model", "m",
                             "--dry-run"] + extra)
            self.assertEqual(code, 64, extra)

    def test_positive_seed_validation_audit_api(self):
        target = Client("http://127.0.0.1:9/v1", "m")
        with self.assertRaises(ValueError):
            audit(target, None, seed=0)
        with self.assertRaises(ValueError):
            audit(target, None, seed=1, top_logprobs=21)

    def test_template_invariant_same_prompts_both_sides(self):
        # Same prompt strings and sampling parameters to both sides,
        # LT at exactly 1 output token: the mock-level transposition
        # of the chat-template invariant, no tokenizer download.
        class FakeClient:
            def __init__(self):
                self.calls = []

            def ask(self, prompt, **kw):
                self.calls.append((prompt, kw))
                return {"validity": "ok", "status": 200, "latency_s": 0,
                        "attempts": 1, "headers": [], "error": None,
                        "body": {"model": "m", "choices": [{
                            "message": {"content": "7"},
                            "finish_reason": "stop",
                            "logprobs": {"content": [{
                                "token": "Hello", "logprob": -0.1,
                                "top_logprobs": [
                                    {"token": "Hello", "logprob": -0.1},
                                    {"token": "Hi", "logprob": -1.0}]}]}}],
                            "usage": {"prompt_tokens": 5,
                                      "completion_tokens": 1}}}

        target, reference = FakeClient(), FakeClient()
        collect_fingerprint(target, reference, 5, 123, [])
        self.assertEqual(Counter(p for p, _ in target.calls),
                         Counter(p for p, _ in reference.calls))
        self.assertEqual({p for p, _ in target.calls},
                         set(FINGERPRINT_PROMPTS.values()))
        self.assertTrue(all(kw["temperature"] == 1.0
                            and kw["max_tokens"] == 16
                            for _, kw in target.calls + reference.calls))
        target2, reference2 = FakeClient(), FakeClient()
        collect_logprobs(target2, reference2, 3, 123, [])
        self.assertEqual(Counter(p for p, _ in target2.calls),
                         Counter(p for p, _ in reference2.calls))
        self.assertTrue(all(kw["max_tokens"] == 1
                            and kw["top_logprobs"] == 20
                            for _, kw in target2.calls + reference2.calls))

    def test_distribution_tolerance_equivalence(self):
        base = (0.40, 0.25, 0.20, 0.15)
        self.assertLess(jsd_probs(base, base), 1e-12)
        a = Counter({"a": 40, "b": 25, "c": 20, "d": 15})
        scaled = Counter({k: v * 10 for k, v in a.items()})
        self.assertAlmostEqual(jsd_counts(a, scaled), 0.0, places=12)


if __name__ == "__main__":
    unittest.main()
