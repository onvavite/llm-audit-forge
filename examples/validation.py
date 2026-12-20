"""Reproducible validation: A/A false positives, JSD power, mock demos.

Usage:
  PYTHONPATH=src python3 examples/validation.py --out ../research/v1-validation.json

Simulations use fixed seeds; mock demos use localhost only, no keys.
The simulated decision rule is the core single-prompt fingerprint rule
(pooled permutation p <= 0.01 AND observed JSD > 0.02, B=99
permutations; the audit itself defaults to B=1999). These rates bound
only that fingerprint rule. They are NOT bounds for the global
verdict: the full audit adds LT, tokenizer, returned-model, context,
cache, reasoning and reliability axes, each of which can produce
suspect on its own, and LT can detect drift the fingerprint misses.
"""
from __future__ import annotations

import argparse
import json
import threading
import time

from llm_audit_forge import __version__
from llm_audit_forge.audit import Client, audit
from llm_audit_forge.mock import serve
from llm_audit_forge.stats import simulate_jsd

SEED = 20261220


def mock_client(scenario, seed, servers):
    server = serve(scenario, seed=seed)
    threading.Thread(target=lambda: server.serve_forever(
            poll_interval=0.05), daemon=True).start()
    servers.append(server)
    return Client(f"http://127.0.0.1:{server.server_address[1]}/v1",
                  "claimed-model")


def demo(scenario, seed=2, ref="honest", ref_seed=1, **kw):
    servers = []
    clients = []
    try:
        kw.setdefault("samples", 60)
        kw.setdefault("lt_samples", 12)
        kw.setdefault("permutations", 999)
        kw.setdefault("bootstrap", 300)
        kw.setdefault("context_sizes", [2000, 16000, 29491])  # up to 90% of claim
        kw.setdefault("reasoning_n", 20)
        kw.setdefault("claimed_context", 32768)
        kw.setdefault("expect_tools", True)
        kw.setdefault("expect_json", True)
        target = mock_client(scenario, seed, servers)
        clients.append(target)
        reference = mock_client(ref, ref_seed, servers) if ref else None
        if reference is not None:
            clients.append(reference)
        rep = audit(target, reference, **kw)
        lt = rep["probes"]["logprob_tracking"]
        fp = rep["probes"]["fingerprint"]
        return {
            "scenario": scenario, "reference": ref,
            "verdict": rep["verdict"],
            "axes": {k: v["verdict"] for k, v in rep["axes"].items()},
            "evidence_level": rep["evidence_level"],
            "fingerprint_global_jsd": (fp.get("global") or {}).get("jsd") if fp else None,
            "fingerprint_p": (fp.get("global") or {}).get("p_value") if fp else None,
            "lt_S": lt.get("S"), "lt_p": lt.get("p_value"),
            "lt_level": lt.get("level"),
            "flags": rep["flags"],
            "requests_used": rep["budget"]["requests_used"],
        }
    finally:
        for c in clients:
            c.close()
        for s in servers:
            s.shutdown()
            s.server_close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--skip-demos", action="store_true")
    args = parser.parse_args()
    started = time.time()
    simulations = {
        "aa_false_positive_n200": simulate_jsd(0.0, 200, runs=args.runs,
                                               permutations=99, seed=SEED),
        "aa_false_positive_n100": simulate_jsd(0.0, 100, runs=args.runs,
                                               permutations=99, seed=SEED + 1),
        "power_jsd0.10_n100": simulate_jsd(0.10, 100, runs=args.runs,
                                           permutations=99, seed=SEED + 2),
        "power_jsd0.05_n200": simulate_jsd(0.05, 200, runs=args.runs,
                                           permutations=99, seed=SEED + 3),
        "power_jsd0.02_n200": simulate_jsd(0.02, 200, runs=args.runs,
                                           permutations=99, seed=SEED + 4),
        "power_jsd0.02_n400": simulate_jsd(0.02, 400, runs=args.runs,
                                           permutations=99, seed=SEED + 5),
        "power_jsd0.05_n100": simulate_jsd(0.05, 100, runs=args.runs,
                                           permutations=99, seed=SEED + 6),
    }
    demos = []
    if not args.skip_demos:
        demos = [
            demo("honest", seed=42, ref_seed=7),
            demo("substitution"),
            demo("substitution-near"),
            demo("quantized"),
            demo("quantized-q8"),
            demo("truncated"),
            demo("injected"),
            demo("cache-none", cache_discount_claimed=True),
            demo("cache-none"),  # suspect via honest reference hit
            demo("honest", seed=42, ref_seed=7,
                 cache_discount_claimed=True),
            demo("honest", seed=42, ref="logprob-unnormalized", ref_seed=7),
            demo("reasoning-low"),
            demo("honest", ref=None),
            demo("unauthorized", ref="unauthorized"),
            demo("honest", ref="always-500"),
        ]
    result = {
        "tool_version": __version__,
        "seed": SEED,
        "simulated_rule": "single-prompt fingerprint rule only: pooled "
                          "permutation p<=0.01 AND observed JSD>0.02, "
                          "B=99 (audit default B=1999); not a bound for "
                          "the global verdict, other axes can suspect "
                          "and LT can detect what fingerprint misses",
        "base_distribution": [0.40, 0.25, 0.20, 0.15],
        "simulations": simulations,
        "mock_demos": demos,
        "elapsed_s": round(time.time() - started, 1),
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
