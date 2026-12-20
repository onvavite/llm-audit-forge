import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_audit_forge.audit import Client, audit, jsd  # noqa: E402
from llm_audit_forge.mock import serve  # noqa: E402
from collections import Counter  # noqa: E402


class MockAuditTest(unittest.TestCase):
    def setUp(self):
        self.servers = []

    def tearDown(self):
        for s in self.servers:
            s.shutdown()
            s.server_close()

    def client(self, scenario):
        server = serve(scenario)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.servers.append(server)
        port = server.server_address[1]
        return Client(f"http://127.0.0.1:{port}/v1", "claimed-model")

    def run_audit(self, scenario):
        return audit(self.client(scenario), self.client("honest"),
                     samples=60, context_sizes=(2_000, 16_000))

    def test_jsd_bounds(self):
        self.assertEqual(jsd(Counter({"a": 10}), Counter({"a": 10})), 0.0)
        self.assertAlmostEqual(jsd(Counter({"a": 10}), Counter({"b": 10})), 1.0)

    def test_honest_compatible(self):
        report = self.run_audit("honest")
        self.assertEqual(report["verdict"], "compatible", report["flags"])
        self.assertTrue(report["probes"]["receipt"]["present"])

    def test_substitution_flagged(self):
        report = self.run_audit("substitution")
        self.assertEqual(report["verdict"], "strongly incompatible", report["flags"])
        self.assertGreater(report["probes"]["fingerprint_jsd"]["mean"], 0.35)

    def test_quantized_drift_flagged(self):
        report = self.run_audit("quantized")
        self.assertTrue(any("drift" in f or "logprob" in f for f in report["flags"]),
                        report["flags"])
        self.assertLess(report["score"], 100)

    def test_truncated_context_flagged(self):
        report = self.run_audit("truncated")
        self.assertTrue(any("context" in f for f in report["flags"]), report["flags"])

    def test_injected_overhead_visible(self):
        honest = self.client("honest")
        injected = self.client("injected")
        from llm_audit_forge.audit import probe_tokenizer
        self.assertGreater(probe_tokenizer(injected)["english"],
                           probe_tokenizer(honest)["english"])


if __name__ == "__main__":
    unittest.main()
