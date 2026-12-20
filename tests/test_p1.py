"""P1 acceptance tests: LT power simulation, output-clamp probe,
mixed-routing lower bound, receipt descriptive limits."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_audit_forge.audit import (Client, audit, collect_fingerprint,
                                   output_clamp_assessment, receipt_summary)
from llm_audit_forge.logprobs import simulate_logprob_power
from llm_audit_forge.mock import serve
from llm_audit_forge.stats import mixture_lower_bound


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
        kw.setdefault("samples", 40)
        kw.setdefault("lt_samples", 8)
        kw.setdefault("permutations", 499)
        kw.setdefault("bootstrap", 200)
        kw.setdefault("context_sizes", [2000])
        kw.setdefault("reasoning_n", 0)
        return audit(self.client(scenario, seed=seed),
                     self.client(ref, seed=ref_seed) if ref else None, **kw)


class LogprobPowerSimulationTest(unittest.TestCase):
    def test_reproducible_same_seed(self):
        a = simulate_logprob_power(delta=0.06, runs=10, permutations=99,
                                   seed=7)
        b = simulate_logprob_power(delta=0.06, runs=10, permutations=99,
                                   seed=7)
        self.assertEqual(a, b)

    def test_aa_no_suspect_at_moderate_jitter(self):
        r = simulate_logprob_power(delta=0.0, runs=40, permutations=199,
                                   seed=11, jitter_sigma=0.05)
        self.assertEqual(r["suspect_or_strong_signals"], 0)
        self.assertEqual(r["true_S_no_jitter"], 0.0)

    def test_power_watch_then_suspect_by_effect_size(self):
        # Renormalized delta=0.06 has true S below the 0.05 suspect
        # gate: watch, not suspect, however many prompts. Delta=0.09
        # crosses the gate and is suspect.
        watch = simulate_logprob_power(delta=0.06, runs=30,
                                       permutations=199, seed=12)
        self.assertLess(watch["true_S_no_jitter"], 0.05)
        self.assertEqual(watch["suspect_or_strong_signals"], 0)
        self.assertGreaterEqual(watch["watch_or_above_rate"], 0.9)
        suspect = simulate_logprob_power(delta=0.09, runs=30,
                                         permutations=199, seed=13)
        self.assertGreater(suspect["true_S_no_jitter"], 0.05)
        self.assertGreaterEqual(suspect["suspect_or_strong_rate"], 0.9)

    def test_unrenormalized_inflates_true_s(self):
        renorm = simulate_logprob_power(delta=0.06, runs=2,
                                        permutations=19, seed=1)
        raw = simulate_logprob_power(delta=0.06, runs=2, permutations=19,
                                     seed=1, renormalize=False)
        self.assertGreater(raw["true_S_no_jitter"],
                           renorm["true_S_no_jitter"])


def trial(finish, observed, validity="ok", integer_lines=1000,
          degenerate=False):
    return {"validity": validity, "status": 200,
            "finish_reason": finish,
            "requested_max_tokens": 8192,
            "completion_tokens_reported": observed,
            "content_tokens_estimated": observed,
            "observed_tokens": observed,
            "observed_tokens_source": "reported",
            "content_chars": observed * 4, "lines": integer_lines,
            "unique_line_ratio": 0.001 if degenerate else 1.0,
            "integer_lines": integer_lines,
            "last_integer": integer_lines,
            "degenerate_repetition": degenerate}


class OutputClampAssessmentTest(unittest.TestCase):
    def test_length_early_replicated_is_suspect(self):
        verdict, _ = output_clamp_assessment(
            [trial("length", 4096), trial("length", 4096)], 8192, 8192)
        self.assertEqual(verdict, "suspect")

    def test_single_length_early_is_inconclusive_not_accusation(self):
        verdict, _ = output_clamp_assessment(
            [trial("length", 4096), trial("length", 8192)], 8192, 8192)
        self.assertEqual(verdict, "inconclusive")

    def test_naturally_short_stop_never_suspect(self):
        # Varying short stops: a model declining to enumerate forever.
        verdict, _ = output_clamp_assessment(
            [trial("stop", 173, integer_lines=173),
             trial("stop", 291, integer_lines=291)], 8192, 8192)
        self.assertEqual(verdict, "descriptive only")
        verdict, _ = output_clamp_assessment(
            [trial("stop", 42, integer_lines=0)], 8192, 8192)
        self.assertEqual(verdict, "descriptive only")

    def test_silent_clamp_identical_stops_suspect(self):
        verdict, _ = output_clamp_assessment(
            [trial("stop", 4096), trial("stop", 4100)], 8192, 8192)
        self.assertEqual(verdict, "suspect")
        # Identical but small stops stay descriptive.
        verdict, _ = output_clamp_assessment(
            [trial("stop", 200, integer_lines=200),
             trial("stop", 200, integer_lines=200)], 8192, 8192)
        self.assertEqual(verdict, "descriptive only")

    def test_reached_claim_compatible_partial_coverage_descriptive(self):
        verdict, _ = output_clamp_assessment(
            [trial("length", 8192)], 8192, 8192)
        self.assertEqual(verdict, "compatible")
        verdict, reason = output_clamp_assessment(
            [trial("length", 8192)], 16384, 8192)
        self.assertEqual(verdict, "descriptive only")
        self.assertIn("not tested", reason)

    def test_degenerate_repetition_not_clamp_evidence(self):
        verdict, _ = output_clamp_assessment(
            [trial("length", 4096, degenerate=True),
             trial("length", 4096, degenerate=True)], 8192, 8192)
        self.assertEqual(verdict, "inconclusive")


class OutputClampMockTest(MockCase):
    def test_clamp_mock_suspect_on_capability_axis(self):
        rep = self.run_audit("output-cap-clamp", claimed_output=8192)
        self.assertEqual(rep["probes"]["limits"]["verdict"], "suspect")
        self.assertEqual(rep["axes"]["capability"]["verdict"], "suspect")
        trials = rep["probes"]["limits"]["output_generation"]["trials"]
        self.assertEqual([t["observed_tokens"] for t in trials],
                         [4096, 4096])
        self.assertTrue(all(t["finish_reason"] == "length"
                            for t in trials))

    def test_honest_mock_reaches_claimed_output(self):
        rep = self.run_audit("honest", seed=42, ref_seed=7,
                             claimed_output=8192)
        self.assertEqual(rep["probes"]["limits"]["verdict"], "compatible")
        self.assertNotEqual(rep["axes"]["capability"]["verdict"], "suspect")

    def test_natural_short_mock_not_accused(self):
        rep = self.run_audit("output-natural-short", claimed_output=8192)
        self.assertEqual(rep["probes"]["limits"]["verdict"],
                         "descriptive only")
        self.assertNotEqual(rep["axes"]["capability"]["verdict"], "suspect")


class MixedRoutingEstimatorTest(MockCase):
    def test_mock_rates_0_25_50_100(self):
        estimates = {}
        for rate in (0.0, 0.25, 0.5, 1.0):
            target = self.client("mixed-routing", seed=5, mixed_rate=rate)
            reference = self.client("honest", seed=6)
            labels, _counts = collect_fingerprint(target, reference, 80,
                                                  123, [])
            result = mixture_lower_bound(labels["target"],
                                         labels["reference"], seed=9)
            estimates[rate] = result
        self.assertLess(estimates[0.0][
            "incompatible_proportion_lower_bound"], 0.08)
        self.assertEqual(estimates[0.0]["conservative_lower_bound"], 0.0)
        est25 = estimates[0.25]["incompatible_proportion_lower_bound"]
        self.assertTrue(0.08 < est25 < 0.35, est25)
        self.assertGreater(estimates[0.5][
            "incompatible_proportion_lower_bound"], est25)
        self.assertGreater(estimates[1.0][
            "incompatible_proportion_lower_bound"], 0.7)
        for result in estimates.values():
            lo, hi = result["lower_bound_ci95"]
            self.assertLessEqual(lo, result[
                "incompatible_proportion_lower_bound"])
            self.assertLessEqual(result[
                "incompatible_proportion_lower_bound"], hi)

    def test_audit_reports_mixed_lower_bound(self):
        rep = self.run_audit("mixed-routing", samples=100)
        mixed = rep["probes"]["mixed_routing"]
        self.assertTrue(mixed["available"])
        self.assertGreater(mixed["conservative_lower_bound"], 0.05)
        self.assertTrue(any("mixed-routing lower bound" in r
                            for r in rep["axes"]["identity"]["reasons"]))

    def test_honest_audit_mixed_bound_near_zero(self):
        rep = self.run_audit("honest", seed=42, ref_seed=7)
        mixed = rep["probes"]["mixed_routing"]
        self.assertTrue(mixed["available"])
        self.assertLess(mixed["incompatible_proportion_lower_bound"], 0.1)
        self.assertEqual(rep["axes"]["identity"]["verdict"], "compatible")


class ReceiptLimitsTest(MockCase):
    def test_receipt_summary_missing_binding_fields(self):
        summary = receipt_summary({"model": "m",
                                   "weights_manifest": "sha256:x",
                                   "signature": "ab" * 32})
        self.assertTrue(summary["present"])
        self.assertFalse(summary["verified"])
        for field in ("algorithm", "key_id", "nonce", "prompt_hash",
                      "response_hash", "timestamp"):
            self.assertIn(field, summary["binding_fields_missing"])

    def test_forged_and_honest_receipt_same_no_evidence(self):
        for scenario in ("honest", "receipt-forged"):
            rep = self.run_audit(scenario, seed=3)
            self.assertFalse(rep["probes"]["receipt"]["verified"])
            self.assertEqual(rep["axes"]["provenance"]["verdict"],
                             "inconclusive")
            self.assertNotIn("receipt", rep["evidence_level"])


if __name__ == "__main__":
    unittest.main()
