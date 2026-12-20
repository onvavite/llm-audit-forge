"""Lot A integration tests.

Justified by the isolated execution of HoneyMeta/ccfingerprint
(MIT, commit a8913cf): 194/194 upstream tests passed, seeded tasks
were independently recomputed, offline re-scoring carried a
generator identifier, and median reasoning tokens separated the
healthy mock (2,667) from the degraded mock (6). Only the generator
identity, task-set hash, Wilson interval and descriptive token
medians are reimplemented here; no upstream code is copied.
"""
import re
import unittest

from llm_audit_forge.audit import (
    REASONING_GENERATOR_ID, probe_reasoning)


class StubClient:
    def __init__(self, reasoning_tokens, correct=True):
        self.reasoning_tokens = reasoning_tokens
        self.correct = correct
        self.prompts = []

    def ask(self, prompt, **kw):
        self.prompts.append(prompt)
        m = re.search(r"Compute (\d+) \+ (\d+) \* (\d+)", prompt)
        a, b, c = (int(x) for x in m.groups())
        value = a + b * c + (0 if self.correct else 1)
        usage = {"prompt_tokens": 12,
                 "completion_tokens": self.reasoning_tokens + 1,
                 "total_tokens": 13 + self.reasoning_tokens}
        if self.reasoning_tokens is not None:
            usage["completion_tokens_details"] = {
                "reasoning_tokens": self.reasoning_tokens}
        return {"validity": "ok", "status": 200, "latency_s": 0.01,
                "attempts": 1, "headers": [], "error": None,
                "body": {"model": "claimed-model", "usage": usage,
                         "choices": [{"finish_reason": "stop",
                                      "message": {"content": str(value)}}]}}


class TestReasoningV2(unittest.TestCase):
    def test_generator_identity_and_task_set_hash(self):
        records = []
        out = probe_reasoning(StubClient(128), StubClient(128),
                              20, 20261220, records)
        self.assertEqual(out["generator_id"], REASONING_GENERATOR_ID)
        self.assertEqual(len(out["generator_id"]), 16)
        self.assertEqual(len(out["task_set_sha256"]), 64)
        self.assertEqual(out["tasks"], 20)
        self.assertTrue(out["token_medians_descriptive_only"])
        # Same seed, same task set; different seed, different set.
        again = probe_reasoning(StubClient(1), StubClient(1),
                                20, 20261220, [])
        other = probe_reasoning(StubClient(1), StubClient(1),
                                20, 20261221, [])
        self.assertEqual(out["task_set_sha256"], again["task_set_sha256"])
        self.assertNotEqual(out["task_set_sha256"],
                            other["task_set_sha256"])

    def test_median_reasoning_tokens_and_wilson(self):
        out = probe_reasoning(StubClient(6, correct=False),
                              StubClient(2667), 20, 7, [])
        self.assertEqual(out["target"]["median_reasoning_tokens"], 6)
        self.assertEqual(out["reference"]["median_reasoning_tokens"], 2667)
        self.assertEqual(out["target"]["reasoning_tokens_reported"], 20)
        self.assertEqual(out["target"]["accuracy"], 0.0)
        self.assertEqual(out["reference"]["accuracy"], 1.0)
        lo, hi = out["reference"]["accuracy_wilson_95"]
        self.assertLess(lo, 1.0)
        self.assertEqual(hi, 1.0)

    def test_absent_reasoning_tokens_is_none_not_zero(self):
        class Bare(StubClient):
            def ask(self, prompt, **kw):
                obs = super().ask(prompt, **kw)
                obs["body"]["usage"] = {"prompt_tokens": 12,
                                        "completion_tokens": 1,
                                        "total_tokens": 13}
                return obs
        out = probe_reasoning(Bare(0), Bare(0), 5, 3, [])
        self.assertIsNone(out["target"]["median_reasoning_tokens"])
        self.assertEqual(out["target"]["reasoning_tokens_reported"], 0)
        self.assertEqual(out["target"]["median_completion_tokens"], 1)


if __name__ == "__main__":
    unittest.main()
