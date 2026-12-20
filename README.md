# ⚒️ LLM Audit Forge

![LLM Audit Forge](assets/banner.svg)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-0-green)
![License](https://img.shields.io/badge/license-MIT-purple)
![Version](https://img.shields.io/badge/version-0.12.0-yellow)
![Evidence](https://img.shields.io/badge/evidence-bounded-orange)

**Is that API really serving the model it claims?** LLM Audit Forge audits an
OpenAI-compatible endpoint against a trusted reference and a claimed spec,
and returns **per-axis verdicts** - identity, capability, billing/cache,
provenance, reliability - each `compatible`, `suspect`,
`strongly incompatible`, `inconclusive`, or `descriptive only`. There is no
score-as-verdict. Without a reference, or when either side mostly fails,
identity is inconclusive, never compatible.

**Version 0.12.0, pre-1.0.** The P0 defects from the independent
adversarial review (reference-side logprob violations condemning the
target, a mock cache that never hit, a bypassable dollar cap, crashes
on atypical provider payloads, echoed-key leakage, output preflight,
context judged in words) are fixed with acceptance tests. The P1
items that need no GPU are implemented and measured: LT power
simulation, output-clamp detection, a mixed-routing lower-bound
estimator, and precise receipt/referee limits (documented, not
simulated). Lot A upstream execution (20 Dec 2026):
HoneyMeta/ccfingerprint (commit a8913cf, MIT) was executed in
isolation, 194/194 upstream tests passing; reasoning-v2 reimplements
only its generator identity, task-set hash, Wilson interval and
descriptive token medians. Lot A3 then executed the other three
repositories in isolation, no real provider, no paid call, no real
secret, 0 GPU: Mohamed7415/fpverify (commit bcd60d9, MIT, 55/55
tests; mock enroll 720 requests, honest PASS in 600 requests at JSD
0.084 bit, swap FAIL after 41 requests at e-process wealth 125.22,
threshold 100, alpha 0.01), ToseaAI/llm-fingerprint-detector
(commit 94dc446, MIT, 44/44 tests, 11 bundled references; same-model
mock meanJsd 0, different-model meanJsd 1, but a generic
OPENAI_API_KEY fallback to a supplied base URL, a literal --api-key
and a match verdict despite protocol mismatch were all observed),
and timothee-chauvin/track-llm-apis (commit f2d1115, no licence,
ideas only; 0 tests collectable without torch/CUDA/tokenizer
downloads). Version 0.12.0 integrates only what those executions
justified, reimplemented from scratch, no upstream code copied: a
paired-label betting e-process with early stopping at a strict
strong gate, recalculable observed counts and pair sequence,
protocol-mismatch and key-handling guards, positive-seed and top-k
ceiling preflight. Still missing before any 1.0.0 label: 1,000-run
and multi-seed specificity simulations and any real-provider
validation, so this is not labelled 1.0.0.

## ✦ Method

- 🧬 Behavioural fingerprint: 3 one-word prompts, target and reference
  interleaved in seeded random order, answers normalised onto a canonical
  ontology (number words EN/FR, colours, punctuation, preambles). Only
  valid observations count; coverage gates (≥30 valid and ≥90% valid per
  prompt) apply to **both** sides.
- 🎲 Sequential e-process: valid fingerprint labels are paired
  i-th target with i-th reference per prompt and bet on with
  predictable clipped odds (betting fraction 0.5). Wealth is a test
  martingale, anytime-valid against exact equality of the paired
  distributions (Ville: P(wealth ever reaches 1/alpha) <= alpha;
  alpha 0.01, threshold 100, reported as surveillance). Wealth alone
  never verdicts, because exact equality is stricter than practical
  compatibility and persistent benign drift is also rejected given
  enough pairs: suspect needs peak wealth >= 1,000 (anytime alpha
  0.001) plus weighted JSD > 0.02 on at least 2 prompts, and
  fingerprint collection stops early only at the strong gate (wealth
  >= 10,000, alpha 0.0001, weighted JSD >= 0.12, at least 30 pairs
  per prompt), which yields strongly incompatible with fewer
  requests, never a weaker verdict. The report carries
  observed_counts, paired_counts, the full pair_sequence and every
  parameter, so wealth recomputes exactly with independent code.
  Calibration and power are simulated below.
- 📐 Calibration in the run: pooled-label permutation test per prompt and a
  stratified global test (p = (1+count)/(B+1), never 0), bootstrap 95% CI,
  A/A split-half noise floor, Holm correction across identity families.
  A fingerprint strong verdict requires replication on a fresh lot;
  target formal logprob violations are suspect on the first lot and
  strong only when a fresh LT lot replicates them on ≥2 prompts.
  Reference-side formal violations make LT unavailable and never
  condemn the target.
- 📊 Logprob tracking: 6 prompts (2 seeded-random), first-token
  logprobs at a requested top-k (`--top-logprobs`, 2-20, default 20;
  set it to the provider ceiling instead of misreading a cap as
  degraded logprobs), union vocabulary with minimum imputation, statistic S in nats,
  stratified permutation p-value, A/A floor, formal arithmetic checks
  (positive logprob, exp-sum > 1.001, non-finite logprob, unsorted
  chat-list top-k, emitted token absent after leading-space
  normalisation). Both sides are truncated to the smaller median
  top-k size per prompt, so a top-5 provider is not condemned against
  a top-20 reference for the same distribution. LT requires ≥4 usable
  prompts and ≥75% valid rows per side, else it is unavailable.
  Reimplemented from Chauvin et al., arXiv:2512.03816; no upstream code.
- 🔢 Tokenizer slope/intercept decomposition: a constant overhead
  (injected prompt/template) is separated from a different tokenizer.
  Absent `usage` is inconclusive, never a match.
- 🪟 Context needle recall with a fresh nonce code at depths 0/50/95%,
  judged only against a claimed context you supply, in **reported
  prompt tokens** (words ≤90% of claim only when usage is absent),
  distinguishing silent recall failure (replicated once before it can
  count), HTTP 400 rejection, timeout, and auth/server failure.
  Default sizes are claim/4, claim/2 and 90% of claim; if the largest
  tested size is under 90% of the claim, context is capped at
  descriptive with the coverage stated, never compatible.
- ✂️ Output-limit probes bounded by the claim and by worst-case cost;
  disabled rather than sent blind. Acceptance of `claimed_output + 1`
  is descriptive only. The clamp probe really generates: an
  enumeration prompt at `max_tokens = min(claimed_output, 8192)`,
  replicated on a second prompt only when the first trial looks
  clamped. `finish_reason=length` far below the request on both
  trials is suspect on the capability axis; a naturally short
  `finish_reason=stop` answer is never suspect by itself (a silent
  clamp needs two mid-sequence stops at nearly identical token
  counts, at least 512); degenerate repetition is reported and never
  counts as clamp evidence. A clean run above the 8,192 probe cap is
  descriptive coverage, not compatible, exactly like incomplete
  context coverage. Tool calling is forced and its arguments
  validated; JSON must be exactly `{"ok": true}`.
- 🔀 Mixed-routing lower bound: from the fingerprint labels,
  `max(cross-fitted TV, unseen-label excess)` with a bootstrap
  interval and a permutation-null reference. Under a shared-mixture
  model with an unknown alternate distribution this bounds from below
  the proportion of target responses incompatible with the reference;
  the true routed share can be larger, up to 100%, if the alternate
  is close to the reference. It quantifies, it does not change any
  verdict on its own, and it uses fingerprint labels only (no LT
  mixture is fitted).
- 🧮 Reasoning-v2: seeded procedural tasks with independently
  recomputed answers, a generator identifier that changes when the
  task set or scoring changes, a SHA-256 task-set hash so two saved
  reports can prove they used identical problems, Wilson 95%
  accuracy intervals, and median reasoning/completion tokens when
  the provider reports them. Token medians are descriptive only and
  never change a verdict; absent reasoning-token reporting is
  `null`, never zero.
- 💾 Cache: long nonce prefix (different nonce per side),
  cold/hot/hot/negative-control sequence, multi-format cached-token
  reading. Absence of cache is flagged only if a cache discount is
  claimed or the reference demonstrably hits. A hit ratio ≥0.5 on the
  cold step or the negative control (modified prefix) is forged-cache
  evidence and flags suspect regardless of any announced discount.
  Rotate the audit seed between runs against the same endpoint, or a
  legitimately cached prefix from a previous run looks forged.
- 🧾 Receipts: a present but unverified receipt grants **no** evidence.
  The report records which fields were present and which binding
  fields were missing (algorithm, key id, nonce/challenge, prompt and
  response hashes, timestamp), and provenance stays inconclusive.
  Verification is not implemented and not simulated: it would need a
  defined protocol (signature scheme, canonical payload), a public
  key pinned out-of-band rather than supplied by the audited endpoint,
  and binding to this request. A symmetric MAC would not be
  third-party proof in any case, since every key holder can forge it.
  Referee replay is likewise not implemented: it needs the claimed
  open weights, the exact tokenizer/template, a deterministic runtime
  and a tolerance model for kernel nondeterminism, none of which a
  black-box audit of a closed endpoint can supply.
- 🔐 Transport: https required off-loopback, userinfo/query URLs and
  out-of-range ports refused, redirects never followed (Authorization
  cannot leak to another origin; `Location` is stripped of userinfo
  and query), 2 MiB response cap, header whitelist, bounded retries on
  429/5xx only, atomic 0600 report writing with output paths
  preflighted before any request is spent. Atypical provider payloads
  (content as list of parts, `error` as string, usage as strings or
  NaN, malformed choices) become observations, never crashes, and a
  report is always produced. Keys come from named environment variables
  only, with no fallback to OPENAI_API_KEY or any generic variable:
  a literal `--api-key` is refused (never echoed), and naming a
  generic provider variable for a non-matching host is refused
  unless `--allow-generic-key-env` is passed explicitly. A
  named-but-missing variable, a CR/LF key, a non-positive `--seed`,
  non-finite or negative numbers, and `--max-cost-usd` without both
  prices are usage errors (exit 64) before any call. The report
  records the protocol actually run (battery, fingerprint prompts
  and their hash, sampling parameters, requested top-k, observed
  top-k median and logprob wire shape per side); if the dominant
  logprob shape differs between sides (chat vs completions), LT is
  unavailable and identity is capped below compatible: a protocol
  mismatch never produces a match verdict, and never creates
  suspect evidence by itself. The real target/reference keys are
  exact-redacted from the report object and again from the serialised
  JSON and Markdown, in case a provider echoes one.
- 💸 Dollar cap by reservation: before each request the worst case
  (1 token per prompt character + 1,024 template margin + `max_tokens`
  output, at declared prices) is reserved against `--max-cost-usd`;
  valid reported usage reconciles its reservation down to actual,
  absent/negative/NaN/malformed usage keeps the reservation. Absent
  usage therefore cannot bypass the cap and negative usage cannot
  mint credit. A provider injecting more than the margin or reporting
  usage beyond `max_tokens` can cross the cap on that one request;
  the excess is recorded and later requests are refused.

Exit codes: `0` compatible, `2` suspect, `3` strongly incompatible,
`4` inconclusive, `64` usage error.

## 📏 Measured error rates (reproducible)

`examples/validation.py` (seed 20261220, 200 runs per point, B=99
permutations; the audit itself defaults to B=1999) simulates the core
single-prompt fingerprint rule - pooled permutation p ≤ 0.01 and
observed JSD > 0.02 - on a 4-category base distribution. These rates
bound **only that fingerprint rule**. They are not bounds for the
global verdict in either direction: the full audit adds LT, tokenizer,
returned-model, context, cache, reasoning and reliability axes, each
of which can produce `suspect` on its own (so global false positives
can exceed the table), and LT can detect drift the fingerprint misses
(so global power can exceed the table too).

| Case | Signals | Rate | Wilson 95% |
|---|---|---|---|
| A/A false positive, n=200/side | 0/200 | 0% | [0%, 1.9%] |
| A/A false positive, n=100/side | 7/200 | 3.5% | [1.7%, 7.0%] |
| Power, true JSD 0.10, n=100 | 195/200 | 97.5% | [94.3%, 98.9%] |
| Power, true JSD 0.05, n=100 | 141/200 | 70.5% | [63.8%, 76.4%] |
| Power, true JSD 0.05, n=200 | 190/200 | 95% | [91.0%, 97.3%] |
| Power, true JSD 0.02, n=200 | 104/200 | 52% | [45.1%, 58.8%] |
| Power, true JSD 0.02, n=400 | 114/200 | 57% | [50.1%, 63.7%] |

Read honestly: a true JSD of 0.02 (fine quantization territory) is **not**
reliably detected by fingerprinting even at n=400. That regime belongs to
logprob tracking, and even there the mock q8 scenario lands at "watch"
(S ≈ 0.03 nats), not suspect. "Compatible" means compatible on these
prompts at this power - never proof of identical weights.

LT power is simulated the same way (`simulate_logprob_power`,
seeds derived from 20261220, 200 runs per point, B=249 permutations; the audit defaults
to B=1999, whose suspect p-gate is stricter). Model, stated because
the numbers mean nothing without it: 6 prompts sharing one top-20 base
distribution, target tilted by delta nats down the ranking and
**renormalized** to the base total mass, iid Gaussian jitter sigma per
token, full top-20 both sides, no imputation. The decision rule is
the LT level rule itself (suspect needs S >= 0.05, p-gate, and at
least 2 prompts at S >= 0.05; watch needs S >= 0.02 and p < 0.01).

| Case (n = per prompt per side) | True S | Suspect+ | Watch+ |
|---|---|---|---|
| A/A, sigma 0.05, n=8 | 0 | 0/200 (0%) | 4/200 (2%) |
| A/A, sigma 0.05, n=16 | 0 | 0/200 (0%) | 0/200 (0%) |
| A/A, sigma 0.05, n=32 | 0 | 0/200 (0%) | 0/200 (0%) |
| A/A, sigma 0.20, n=16 | 0 | 3/200 (1.5%) | 3/200 (1.5%) |
| Power delta 0.03, sigma 0.05, n=16 | 0.019 | 0/200 (0%) | 200/200 (100%) |
| Power delta 0.06, sigma 0.05, n=8/16/32 | 0.039 | 0/200 each | 200/200 each |
| Power delta 0.09, sigma 0.05, n=16 | 0.058 | 200/200 (100%) | 200/200 |
| Power delta 0.12, sigma 0.05, n=16 | 0.077 | 200/200 (100%) | 200/200 |
| Power delta 0.09, sigma 0.10, n=16 | 0.058 | 200/200 (100%) | 200/200 |
| Power delta 0.06, sigma 0.20, n=16 | 0.039 | 109/200 (54.5%) | 109/200 |
| Delta 0.06 **not** renormalized, sigma 0.05, n=16 | 0.058 | 200/200 (100%) | 200/200 |

Read honestly: LT power in this model is a step function of effect
size, not of n. The suspect gate S >= 0.05 decides: a renormalized
delta of 0.06 (true S 0.039) is watch at n=8, 16 and 32 alike and
never suspect, while delta 0.09 (true S 0.058) is suspect essentially
always. More samples buy a cleaner A/A floor (watch false positives
2% at n=8, 0/200 at n=16, sigma 0.05), not suspect power below the
S gate. Large jitter is doubly bad: at sigma 0.20 the A/A suspect
false-positive rate is 1.5% (3/200, Wilson 95% [0.5%, 4.3%]) because
noise inflates S past the gate, and the apparent 54.5% suspect power
at delta 0.06 / sigma 0.20 is that same inflation, not sensitivity.
The unrenormalized row is a labelled sensitivity case: the local
mock shifts logprobs without renormalizing, which inflates S
(delta 0.06: true S 0.058 instead of 0.039) and is why mock
quantized-q4 lands suspect while the renormalized model of the same
delta lands watch. (Delta 0.03 reaches watch only because
jitter inflates median S to 0.024, above its true 0.019.) Real
providers differ in jitter, prompt
heterogeneity, top-k size and normalization, so these rates bound
this model, not any specific endpoint. Wilson intervals for every
point are in the validation JSON.

E-process calibration and power are simulated the same way
(`simulate_eprocess`, seeds derived from 20261220, 200 runs per
point): 3 prompts sharing one 4-category base distribution
(0.40/0.25/0.20/0.15), target shifted to the stated true JSD,
60 pairs per prompt (180 pairs), crossing means peak wealth reached
the threshold at any pair, which is the Ville event. Real prompts
differ per prompt and real serving can drift, so these rates bound
this model only.

| Case (180 pairs) | Wealth >= 100 | Wealth >= 1,000 | Wealth >= 10,000 | Suspect gate | Median pairs to 100 |
|---|---|---|---|---|---|
| A/A, true JSD 0 | 0/200 (0%) | 0/200 | 0/200 | 0/200 | - |
| True JSD 0.02 | 25/200 (12.5%) | 5/200 (2.5%) | 1/200 (0.5%) | 5/200 | 155 |
| True JSD 0.05 | 127/200 (63.5%) | 67/200 (33.5%) | 35/200 (17.5%) | 67/200 | 109 |
| True JSD 0.10 | 198/200 (99%) | 192/200 (96%) | 164/200 (82%) | 192/200 | 78 |

Read honestly: A/A crossing is 0/200 at every threshold in this
model (Wilson 95% upper bound 1.9%, consistent with alpha 0.01 at
wealth 100, not a proof of a lower rate). At true JSD 0.02, exactly
the effect floor, wealth 100 is crossed in 12.5% of runs, which is
why wealth 100 is surveillance only and the suspect gate sits at
1,000 with the JSD floor on top (2.5% there, in a model whose true
JSD equals the floor). The strong gate additionally requires
weighted JSD >= 0.12, so the JSD 0.10 row never stops early or
verdicts strong on the e-process alone, however large wealth grows.

Mock demos (21 demos, localhost, samples=60/prompt, LT n=12/prompt,
601 requests per full demo before any replication or early stop):
honest vs honest (different seeds) compatible at 601 requests,
e-process peak wealth 1.156 over 180 pairs, including with a cache
discount claimed (the honest mock really hits: hot hit ratio
≈0.90, cold and negative control 0); honest against a
logprob-unnormalized reference compatible with LT unavailable
(reference violations do not condemn the target); substitution
strongly incompatible in 442 requests, fingerprint collection
stopped early at 96 pairs with peak wealth 2.82e12 and global JSD
0.861, no replication lot needed; substitution-near and
quantized-q4 suspect via LT (quantized-q8 stays compatible at watch
level, S ≈ 0.03); truncated, injected, cache-none (with discount
claimed, and also without one via the honest reference hit) and
reasoning-low each suspect on exactly their own axis;
output-cap-clamp with claimed output 8,192 suspect on capability
only in 604 requests (enumeration stopped at 4,096 tokens,
finish_reason=length, twice), while honest with the same claim
reaches 8,192 (limits compatible, 603 requests) and
output-natural-short ends early with finish_reason=stop and is not
accused (limits descriptive, 603 requests); mixed-routing at
samples=100 strongly incompatible on identity in 820 requests,
stopped early at 284 pairs with peak wealth 127,012 and global JSD
0.122, mixed lower bound 0.202 for a true 25% share (in 0.11.0 this
demo was suspect with bound 0.210 after the full lot; the upgrade
is the e-process strong gate, alpha 0.0001 plus JSD >= 0.12, and
the bound is fitted on the early-stopped labels);
logprob-completions-shape against a chat-shape reference
inconclusive in 601 requests (protocol mismatch caps identity
below compatible, LT unavailable, no suspect evidence created);
topk-cap-5 compatible in 601 requests with observed top-k median
5 vs 20 reported and LT parity retained at 5; no-reference and
both-unauthorized inconclusive. Exact per-demo verdicts, axes,
S/JSD values, e-process wealth/pairs and request counts are in
`research/v1-validation.json` of the project repository.

## 🚀 Quick start, fully offline

```bash
PYTHONPATH=src python3 -m llm_audit_forge.cli mock --scenario honest --port 8765 --seed 1 &
PYTHONPATH=src python3 -m llm_audit_forge.cli mock --scenario substitution --port 8766 --seed 2 &
PYTHONPATH=src python3 -m llm_audit_forge.cli audit \
  --base-url http://127.0.0.1:8766/v1 --model claimed-model \
  --reference-base-url http://127.0.0.1:8765/v1 --reference-model claimed-model \
  --samples 60 --claimed-context 32768 --expect-tools --expect-json \
  --out report.json --markdown report.md
echo "exit=$?"   # 3 = strongly incompatible
```

Mock scenarios include `honest`, `substitution`, `substitution-near`,
`quantized-q8/q4/q2`, `truncated-head/tail/middle`, `hard-cap`,
`injected-short/long`, `cache-none`, `output-cap-clamp`, `output-natural-short`,
`reasoning-low`, `mixed-routing` (with `--mixed-rate` 0-1), and adversarial transport cases (`unauthorized`,
`always-500`, `intermittent-429`, `malformed-json`, `huge-response`,
`redirect`, `model-mismatch`, `no-usage`, `empty`, `refusal`,
`logprob-unnormalized`, `receipt-forged`,
`logprob-completions-shape`, `topk-cap-5`). Mocks take `--seed` and
`--jitter`, the CLI binds loopback only, and mocks never leak the scenario in headers
unless `--debug-headers` is passed.

## 🔐 Auditing a real endpoint

```bash
export TARGET_KEY=...        # set outside shell history where possible
export REFERENCE_KEY=...
PYTHONPATH=src python3 -m llm_audit_forge.cli audit \
  --base-url https://provider.example/v1 --model claimed-model \
  --api-key-env TARGET_KEY \
  --reference-base-url https://official.example/v1 --reference-model claimed-model \
  --reference-api-key-env REFERENCE_KEY \
  --samples 200 --claimed-context 128000 --claimed-output 16384 \
  --price-input 0.098 --price-cached 0.002 --price-output 0.29 \
  --max-requests 2000 --max-cost-usd 5 --dry-run   # plan first, no calls
```

A default audit (samples=100, LT n=16, claimed context and output,
reference given) is **891 requests**: 600 fingerprint + 192 LT + 32
tokenizer + 9 context + 8 cache + 40 reasoning + 10 other probes
(including the output enumeration generation). Fingerprint
replication, when triggered, adds 360 (1,251 total), while the
e-process strong gate can stop fingerprint collection early
(planned requests are a maximum; `--no-early-stop` disables it);
a formal-logprob
replication lot adds a further 192 and an output-clamp replication
1 more, all reported as reserves by `--dry-run`. Not all requests
are short: context probes reach 90% of the claimed context and cache
probes carry a ~2,600-word prefix. `--dry-run` prints the exact base
plan and both replication reserves before any call. Prices of 0 mean
**unknown**, not free; `--max-cost-usd` without strictly positive
input and output prices is refused (exit 64) rather than silently
bounding nothing.

## 🧪 Tests and validation

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v   # 123 tests, ~110 s
PYTHONPATH=src python3 examples/validation.py --out validation.json
```

## ⚖️ What this cannot prove

Black-box evidence cannot prove internal weight format, hardware, data
retention, intention, or identity at 100%. Exact proof needs provider
cooperation: verified signed receipts, TEE attestation, or exact referee
replay with the claimed open weights - none implemented here, and no
public provider deployed a receipt protocol at the time of writing.
Known blind spots: the e-process tests exact equality, not a
benign-drift tolerance, so its verdicts are gated by observed JSD
and a large persistent drift below JSD 0.12 can suspect but never
stop early or verdict strong on wealth alone; fine quantization
below JSD ≈ 0.02 without logprobs,
and renormalized logprob shifts with true S below the 0.05 suspect
gate (watch at best, at any n, in the simulation model); mixed
routing whose alternate is close to the reference (the lower bound
then understates the routed share, possibly to near zero, and no
upper bound below 100% exists without assumptions about the
alternate); a relay that recognises audit prompts and serves the real
model only to them (rotate seeds/prompts, audit unannounced); cache
billed at full price when no cost field or invoice is exposed
(capped at suspect); first-token logprobs say nothing about the end
of generation; an output cap clamped between the 8,192-token probe
size and a larger claimed output (clean probe = descriptive coverage
only), or a clamp that only triggers on non-enumeration content.
Receipt verification and referee replay are not implemented, for the
precise reasons in the method section; nothing in the report should
be read as cryptographic proof.

## 🙏 Lineage

Methods reimplemented from public literature: single-token fingerprinting,
logprob tracking (Chauvin et al., arXiv:2512.03816), tokenizer and
infrastructure probes, verifiable-inference receipts, and the seeded-task
generator identity plus descriptive reasoning-token medians observed by
executing HoneyMeta/ccfingerprint (MIT, commit a8913cf) in isolation.
The sequential e-process, recalculable counts and early stopping
follow the design observed by executing Mohamed7415/fpverify (MIT,
commit bcd60d9); the key-handling and protocol-mismatch guards
answer defects observed by executing ToseaAI/llm-fingerprint-detector
(MIT, commit 94dc446); positive-seed validation, top-k ceiling
preflight, the template invariant test and tolerance-checked
equivalence are ideas from timothee-chauvin/track-llm-apis (commit
f2d1115, no licence, ideas only). No upstream code is vendored or
copied; every integrated piece is an independent reimplementation.
Rejected after execution, deliberately: fpverify's unauthenticated
webui, silent generic-key fallback and implicit proxy trust (this
client uses direct http.client and ignores proxy environment),
Tosea's fixed JSD thresholds and bundled references as verdict
evidence, and track-llm-apis's torch/CUDA test path.
