# ⚒️ LLM Audit Forge

![LLM Audit Forge](assets/banner.svg)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-0-green)
![License](https://img.shields.io/badge/license-MIT-purple)
![Evidence](https://img.shields.io/badge/evidence-bounded-orange)

**Is that API really serving the model it claims?** LLM Audit Forge audits any
OpenAI-compatible endpoint with many independent probes and returns a bounded
verdict: `compatible`, `suspect`, or `strongly incompatible`, with the evidence
level reached. It never invents proof of internal weights.

## ✦ Probes

- 🧬 Behavioural fingerprint: repeated one-token distributions, Jensen-Shannon
  divergence against a trusted reference endpoint
- 🔢 Tokenizer counts on pinned English, code, Unicode and CJK texts
- 📊 Logprobs when exposed: mean logprob versus reference
- 🪟 Real context: needle recall at several depths, truncation detection
- ✂️ Limits: huge `max_tokens`, invalid temperature, error message forensics
- 🛠️ Tool calling and strict JSON observation
- 💾 Cache and billing: repeated prefix, cached tokens, measured cost from
  declared prices
- 🚦 Latency under concurrency
- 🧾 Signed receipts and response headers when the provider supplies them

## 🚀 Quick start, fully offline

```bash
PYTHONPATH=src python3 -m llm_audit_forge.cli mock --scenario honest --port 8765 &
PYTHONPATH=src python3 -m llm_audit_forge.cli mock --scenario substitution --port 8766 &
PYTHONPATH=src python3 -m llm_audit_forge.cli audit \
  --base-url http://127.0.0.1:8766/v1 --model claimed-model \
  --reference-base-url http://127.0.0.1:8765/v1 --reference-model claimed-model \
  --samples 60 --out report.json --markdown report.md
```

Mock scenarios: `honest`, `substitution`, `quantized`, `truncated`, `injected`.

## 🔐 Auditing a real endpoint

Keys are read from environment variables only, never passed inline:

```bash
export TARGET_KEY=...        # set outside shell history where possible
export REFERENCE_KEY=...
PYTHONPATH=src python3 -m llm_audit_forge.cli audit \
  --base-url https://provider.example/v1 --model claimed-model \
  --api-key-env TARGET_KEY \
  --reference-base-url https://official.example/v1 --reference-model claimed-model \
  --reference-api-key-env REFERENCE_KEY \
  --price-input 0.098 --price-cached 0.002 --price-output 0.29
```

## 🧪 Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## ⚖️ What this cannot prove

Black-box evidence cannot prove internal weight format, hardware, data
retention, or identity at 100%. Exact proof needs provider cooperation:
signed receipts, TEE attestation, activation proofs, or exact referee replay
with the claimed open weights. This tool makes the statistical case as strong
and explicit as the evidence allows, and says where it stops.

## 🙏 Lineage

Ideas reimplemented from the public literature and open-source audit tools:
single-token fingerprinting, logprob tracking, tokenizer and infrastructure
probes, verifiable-inference receipts. No upstream code is vendored here; methods were reimplemented
from published descriptions with attribution to the ideas.
