# ⚒️ LLM Audit Forge

![LLM Audit Forge](assets/banner.svg)

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-0-green)
![License](https://img.shields.io/badge/license-MIT-purple)
![Version](https://img.shields.io/badge/version-0.11.0-yellow)
![Evidence](https://img.shields.io/badge/evidence-bounded-orange)

**Is that API really serving the model it claims?** LLM Audit Forge audits an
OpenAI-compatible endpoint against a trusted reference and a claimed spec,
and returns **per-axis verdicts** - identity, capability, billing/cache,
provenance, reliability - each `compatible`, `suspect`,
`strongly incompatible`, `inconclusive`, or `descriptive only`. There is no
score-as-verdict. Without a reference, or when either side mostly fails,
identity is inconclusive, never compatible.

**Version 0.11.0, pre-1.0.** The P0 defects from the independent
adversarial review (reference-side logprob violations condemning the
target, a mock cache that never hit, a bypassable dollar cap, crashes
on atypical provider payloads, echoed-key leakage, output preflight,
context judged in words) are fixed with acceptance tests. The P1
items that need no GPU are now implemented and measured: LT power
simulation, output-clamp detection, a mixed-routing lower-bound
estimator, and precise receipt/referee limits (documented, not
simulated). Lot A upstream execution (20 Dec 2026): HoneyMeta/ccfingerprint
(commit a8913cf, MIT) was installed and executed in isolation,
194/194 upstream tests passing, with seeded tasks independently
recomputed and median reasoning tokens separating its healthy mock
(2,667) from its degraded mock (6). Reasoning-v2 reimplements only
that generator identity, task-set hash, Wilson interval and
descriptive token medians. The other three lot A repositories
(ToseaAI/llm-fingerprint-detector, Mohamed7415/fpverify,
timothee-chauvin/track-llm-apis) were not executed in this pass:
a platform execution-risk check blocked their cloned content, so
nothing from them is claimed as tested or integrated. Still missing
before any 1.0.0 label: those three executions, 1,000-run and
multi-seed specificity simulations and any real-provider validation,
so this is not labelled 1.0.0.

## ✦ Method

- 🧬 Behavioural fingerprint: 3 one-word prompts, target and reference
  interleaved in seeded random order, answers normalised onto a canonical
  ontology (number words EN/FR, colours, punctuation, preambles). Only
  valid observations count; coverage gates (≥30 valid and ≥90% valid per
  prompt) apply to **both** sides.
- 📐 Calibration in the run: pooled-label permutation test per prompt and a
  stratified global test (p = (1+count)/(B+1), never 0), bootstrap 95% CI,
  A/A split-half noise floor, Holm correction across identity families.
  A fingerprint strong verdict requires replication on a fresh lot;
  target formal logprob violations are suspect on the first lot and
  strong only when a fresh LT lot replicates them on ≥2 prompts.
  Reference-side formal violations make LT unavailable and never
  condemn the target.
- 📊 Logprob tracking: 6 prompts (2 seeded-random), top-20 first-token
  logprobs, union vocabulary with minimum imputation, statistic S in nats,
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
  report is always produced. Keys come from environment variables
  only; a named-but-missing variable, a CR/LF key, non-finite or
  negative numbers, and `--max-cost-usd` without both prices are usage
  errors (exit 64) before any call. The real target/reference keys are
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

Mock demos (localhost, samples=60/prompt, LT n=12/prompt, 601 requests
per full demo before any replication): honest vs honest (different
seeds) compatible, including with a cache discount claimed (the honest
mock really hits: hot hit ratio ≈0.90, cold and negative control 0);
honest against a logprob-unnormalized reference compatible with LT
unavailable (reference violations do not condemn the target);
substitution strongly incompatible after replication;
substitution-near and quantized-q4 suspect via LT (quantized-q8 stays
compatible at watch level, S ≈ 0.03); truncated, injected, cache-none
(with discount claimed, and also without one via the honest reference
hit) and reasoning-low each suspect on exactly their own axis;
output-cap-clamp with claimed output 8,192 suspect on capability only
(enumeration stopped at 4,096 tokens, finish_reason=length, twice),
while honest with the same claim reaches 8,192 (limits compatible)
and output-natural-short ends early with finish_reason=stop and is
not accused (limits descriptive); mixed-routing at samples=100
suspect on identity with a mixed lower bound of
0.210 (95% interval
[0.156,
0.264] for a true 25% share);
no-reference and both-unauthorized inconclusive. Exact per-demo
verdicts, axes, S/JSD values and request counts are in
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
`logprob-unnormalized`, `receipt-forged`). Mocks take `--seed` and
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
replication, when triggered, adds 360 (1,251 total); a formal-logprob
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
PYTHONPATH=src python3 -m unittest discover -s tests -v   # 106 tests, ~100 s
PYTHONPATH=src python3 examples/validation.py --out validation.json
```

## ⚖️ What this cannot prove

Black-box evidence cannot prove internal weight format, hardware, data
retention, intention, or identity at 100%. Exact proof needs provider
cooperation: verified signed receipts, TEE attestation, or exact referee
replay with the claimed open weights - none implemented here, and no
public provider deployed a receipt protocol at the time of writing.
Known blind spots: fine quantization below JSD ≈ 0.02 without logprobs,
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
No upstream code is vendored or copied; some upstream projects had no
licence, so only published method descriptions were used for those.
