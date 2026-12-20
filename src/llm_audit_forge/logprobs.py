"""Logprob tracking (LT), reimplemented from the published method.

Chauvin et al., "Log Probability Tracking of LLM APIs", arXiv:2512.03816:
same short prompt many times per side, top-k logprobs of the first token,
union vocabulary, absent tokens imputed at the response minimum,
S = mean over vocabulary of |mean_A - mean_B| in nats, permutation p-value.
No upstream code is used (no licence was found for it); this is an
independent implementation with a +1-corrected p-value and stratified
multi-prompt permutation.
"""
from __future__ import annotations

import math
import random
import statistics

from .stats import wilson_interval


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _content_text(message):
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                for key in ("text", "content"):
                    if isinstance(part.get(key), str):
                        parts.append(part[key])
                        break
        return "".join(parts)
    return ""


def logprob_shape(body):
    """Which wire shape carries the top-k: "chat", "completions" or None.

    The two shapes are both parsed, but they are not the same protocol:
    an audit whose target answers in one shape and whose reference
    answers in the other did not run an identical protocol on both
    sides, so the audit caps identity below compatible in that case
    (a protocol mismatch must not produce a match verdict).
    """
    if not isinstance(body, dict):
        return None
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices \
            or not isinstance(choices[0], dict):
        return None
    lp = choices[0].get("logprobs")
    if not isinstance(lp, dict):
        return None
    content_lp = lp.get("content")
    if isinstance(content_lp, list) and content_lp \
            and isinstance(content_lp[0], dict) \
            and isinstance(content_lp[0].get("top_logprobs"), list):
        return "chat"
    raw = lp.get("top_logprobs")
    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        return "completions"
    return None


def parse_top_logprobs(body):
    """Extract first-token top-k as {token: logprob} from known shapes.

    Returns (dict_or_None, emitted_token_or_None, violations list).
    Formal violations are arithmetic impossibilities, reported with
    explicit tolerances for API rounding. Non-finite logprobs are a
    formal violation and the whole row is excluded (None) so it cannot
    contaminate S. The sortedness check applies only to the chat list
    shape: a JSON object (completions dict shape) has no guaranteed
    order. The emitted-token check normalises one leading space on both
    sides, so content "Hello" against top-k token " Hello" is not a
    violation.
    """
    violations = []
    if not isinstance(body, dict):
        return None, None, violations
    choices = body.get("choices")
    if not isinstance(choices, list) or not choices \
            or not isinstance(choices[0], dict):
        return None, None, violations
    choice = choices[0]
    emitted = None
    emitted_from_token_field = False
    content = _content_text(choice.get("message"))
    if content.split():
        emitted = content.split()[0]
    lp = choice.get("logprobs")
    if not isinstance(lp, dict):
        return None, emitted, violations
    top = None
    shape = None
    # Chat shape: logprobs.content[0].top_logprobs = [{token, logprob}, ...]
    content_lp = lp.get("content")
    if isinstance(content_lp, list) and content_lp \
            and isinstance(content_lp[0], dict):
        first = content_lp[0]
        if isinstance(first.get("token"), str) and first["token"]:
            emitted = first["token"]
            emitted_from_token_field = True
        items = first.get("top_logprobs")
        if isinstance(items, list):
            shape = "chat"
            top = {}
            for it in items:
                if not isinstance(it, dict):
                    continue
                tok, val = it.get("token"), it.get("logprob")
                if isinstance(tok, str) and _is_number(val):
                    if tok not in top or val > top[tok]:
                        top[tok] = float(val)
    if not top:
        # Completions shape: logprobs.top_logprobs[0] = {token: logprob}
        raw = lp.get("top_logprobs")
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            shape = "completions"
            top = {str(k): float(v) for k, v in raw[0].items()
                   if _is_number(v)}
    if not top:
        return None, emitted, violations
    vals = list(top.values())
    if any(not math.isfinite(v) for v in vals):
        violations.append("non-finite logprob (NaN or infinity)")
        return None, emitted, violations
    if any(v > 0.001 for v in vals):
        violations.append("positive logprob above 0.001")
    if sum(math.exp(min(v, 0.0)) for v in vals) > 1.001:
        violations.append("sum of exp(top-k logprobs) above 1.001")
    if shape == "chat" and vals != sorted(vals, reverse=True):
        violations.append("top-k not sorted descending")
    if emitted is not None and len(top) >= 5:
        def _norm(tok):
            return tok[1:] if tok.startswith(" ") else tok
        if emitted not in top and _norm(emitted) not in {_norm(t) for t in top}:
            violations.append("emitted token absent from announced top-k")
    return top, emitted, violations


def _imputed_rows(rows, vocab):
    out = []
    imputations = 0
    for row in rows:
        floor = min(row.values()) if row else 0.0
        vec = []
        for tok in vocab:
            if tok in row:
                vec.append(row[tok])
            else:
                vec.append(floor)
                imputations += 1
        out.append(vec)
    return out, imputations


def _s_statistic(a_rows, b_rows, vocab):
    a_vec, imp_a = _imputed_rows(a_rows, vocab)
    b_vec, imp_b = _imputed_rows(b_rows, vocab)
    if not a_vec or not b_vec or not vocab:
        return 0.0, 0.0
    total = 0.0
    for j in range(len(vocab)):
        ma = sum(r[j] for r in a_vec) / len(a_vec)
        mb = sum(r[j] for r in b_vec) / len(b_vec)
        total += abs(ma - mb)
    cells = (len(a_rows) + len(b_rows)) * len(vocab)
    return total / len(vocab), (imp_a + imp_b) / cells if cells else 0.0


def logprob_tracking(per_prompt, permutations=999, seed=0, expected_n=None):
    """Stratified LT over prompts.

    ``per_prompt``: {prompt_id: {"target": [ {token: logprob}, ... ],
                                  "reference": [ ... ]}}
    Global statistic: n-weighted mean of per-prompt S. Permutation shuffles
    side labels independently inside each prompt.

    Top-k parity: both sides are truncated per prompt to the smaller
    median top-k size before the vocabulary union, so a provider that
    caps top-k at 5 is not condemned against a top-20 reference for the
    same distribution. Validity gate: at least 4 usable prompts and,
    when ``expected_n`` (rows requested per prompt per side) is known,
    at least 75% valid rows per side; otherwise LT is unavailable.
    """
    rng = random.Random(seed)
    prompts = {}
    usable = []
    total_valid = {"target": 0, "reference": 0}
    for pid, sides in per_prompt.items():
        if not isinstance(sides, dict):
            sides = {}
        a = [r for r in (sides.get("target") or []) if isinstance(r, dict) and r]
        b = [r for r in (sides.get("reference") or [])
             if isinstance(r, dict) and r]
        total_valid["target"] += len(a)
        total_valid["reference"] += len(b)
        if len(a) < 4 or len(b) < 4:
            prompts[pid] = {"available": False, "n_target": len(a),
                            "n_reference": len(b)}
            continue
        med_a = int(statistics.median(len(r) for r in a))
        med_b = int(statistics.median(len(r) for r in b))
        k_retained = min(med_a, med_b)
        if k_retained < 2:
            prompts[pid] = {"available": False, "n_target": len(a),
                            "n_reference": len(b),
                            "top_k_median_target": med_a,
                            "top_k_median_reference": med_b,
                            "top_k_retained": k_retained}
            continue
        def _truncate(rows, k):
            return [dict(sorted(r.items(), key=lambda kv: kv[1],
                                 reverse=True)[:k]) for r in rows]
        a, b = _truncate(a, k_retained), _truncate(b, k_retained)
        vocab = sorted({t for row in a + b for t in row})
        if not vocab:
            prompts[pid] = {"available": False, "n_target": len(a),
                            "n_reference": len(b)}
            continue
        s, imp = _s_statistic(a, b, vocab)
        prompts[pid] = {"available": True, "S": s, "vocab": len(vocab),
                        "n_target": len(a), "n_reference": len(b),
                        "top_k_median_target": med_a,
                        "top_k_median_reference": med_b,
                        "top_k_retained": k_retained,
                        "imputation_fraction": imp}
        usable.append((pid, a, b, vocab, min(len(a), len(b))))
    if expected_n:
        expected_total = expected_n * max(1, len(per_prompt))
        fractions = {side: total_valid[side] / expected_total
                     for side in total_valid}
        if min(fractions.values()) < 0.75:
            return {"available": False,
                    "reason": "LT validity gate: valid top-k rows "
                              f"target {fractions['target']:.0%}, reference "
                              f"{fractions['reference']:.0%} of requested; "
                              "need >=75% per side",
                    "valid_row_fraction": fractions, "per_prompt": prompts}
    if len(usable) < 4:
        return {"available": False,
                "reason": f"LT validity gate: {len(usable)} usable prompts; "
                          "need >=4 prompts with >=4 valid top-k responses "
                          "on both sides",
                "prompts_usable": len(usable), "per_prompt": prompts}
    total_w = sum(u[4] for u in usable)
    # Precompute imputed matrices once; permutations then only re-sum rows.
    matrices = []
    for pid, a, b, vocab, w in usable:
        a_vec, _ = _imputed_rows(a, vocab)
        b_vec, _ = _imputed_rows(b, vocab)
        rows = a_vec + b_vec
        totals = [sum(r[j] for r in rows) for j in range(len(vocab))]
        matrices.append((rows, totals, len(a), len(b), w))

    def s_from_subset(rows, totals, na, nb, subset):
        sums = [0.0] * len(totals)
        for i in subset:
            row = rows[i]
            for j, v in enumerate(row):
                sums[j] += v
        return (sum(abs(sums[j] / na - (totals[j] - sums[j]) / nb)
                    for j in range(len(totals))) / len(totals))

    observed = sum(w * s_from_subset(rows, totals, na, nb, range(na))
                   for rows, totals, na, nb, w in matrices) / total_w
    ge = 0
    for _ in range(permutations):
        stat = 0.0
        for rows, totals, na, nb, w in matrices:
            idx = list(range(na + nb))
            rng.shuffle(idx)
            stat += w * s_from_subset(rows, totals, na, nb, idx[:na])
        if stat / total_w >= observed:
            ge += 1
    p_value = (1 + ge) / (permutations + 1)
    aa_vals = []
    for _ in range(100):
        stat, ok = 0.0, True
        for (pid, a, b, vocab, w), (rows, totals, na, nb, _w) in zip(usable, matrices):
            if nb < 8:
                ok = False
                break
            b_rows = rows[na:]
            b_totals = [sum(r[j] for r in b_rows) for j in range(len(vocab))]
            idx = list(range(nb))
            rng.shuffle(idx)
            half = nb // 2
            stat += w * s_from_subset(b_rows, b_totals, half, nb - half,
                                      idx[:half])
        if ok:
            aa_vals.append(stat / total_w)
    aa_vals.sort()
    aa = {"median": aa_vals[len(aa_vals) // 2] if aa_vals else None,
          "q95": aa_vals[int(0.95 * len(aa_vals))] if aa_vals else None,
          "splits": len(aa_vals),
          "note": "split-half reference; half-samples widen the null, "
                  "so this floor is conservative"}
    imp_frac = (sum(prompts[u[0]]["imputation_fraction"] * u[4] for u in usable)
                / total_w)
    signals = sum(1 for u in usable if prompts[u[0]]["S"] >= 0.05)
    # With B permutations the smallest attainable p is 1/(B+1); the suspect
    # threshold adapts so a small-B run is not structurally unable to signal.
    p_suspect = max(0.001, 2.0 / (permutations + 1))
    if observed >= 0.30 and p_value < 0.01:
        level = "strong"
    elif p_value <= p_suspect and observed >= 0.05 and signals >= 2:
        level = "suspect"
    elif p_value < 0.01 and observed >= 0.02:
        level = "watch"
    else:
        level = "compatible"
    return {"available": True, "S": observed, "p_value": p_value,
            "permutations": permutations, "level": level,
            "prompts_signalling": signals, "prompts_usable": len(usable),
            "imputation_fraction": imp_frac, "aa_floor": aa,
            "top_k_retained": {u[0]: prompts[u[0]]["top_k_retained"]
                               for u in usable},
            "per_prompt": prompts,
            "limits": "LT shows first-token logprob distributions differ on "
                      "these prompts; cause (weights, quantization, system "
                      "prompt, template, kernels, hardware) is undetermined."}


# --------------------------------------------------------------------------
# Power simulation (synthetic, seeded; no provider data)
# --------------------------------------------------------------------------

LT_SIM_BASE_PROBS = (0.42, 0.20, 0.12, 0.08, 0.05, 0.035, 0.025, 0.018,
                     0.012, 0.008, 0.005, 0.004, 0.003, 0.002, 0.0015,
                     0.001, 0.0008, 0.0006, 0.0004, 0.0003)


def _lt_sim_log_probs(delta, renormalize=True):
    """Base and shifted log-probabilities for the simulation model.

    The shift tilts mass away from the tail: log p_i moves by
    -delta * (0.2 + 0.08 i). With ``renormalize`` the shifted
    probabilities are rescaled to the base total mass, as a real
    normalized distribution would be; without it they simply drop,
    which inflates S (that is what the local mock does, so the
    unrenormalized variant is kept as a labelled sensitivity case,
    not as the headline model).
    """
    base = list(LT_SIM_BASE_PROBS)
    shifted = [p * math.exp(-delta * (0.2 + 0.08 * i))
               for i, p in enumerate(base)]
    if renormalize and delta:
        scale = sum(base) / sum(shifted)
        shifted = [p * scale for p in shifted]
    return ([math.log(p) for p in base],
            [math.log(p) for p in shifted])


def simulate_logprob_power(delta=0.0, n_per_prompt=16, prompts=6, runs=200,
                           permutations=499, seed=20261220,
                           jitter_sigma=0.05, renormalize=True):
    """Reproducible Monte-Carlo of the LT level rule.

    Data-generating model, stated plainly because the numbers mean
    nothing without it: every prompt shares the same top-20 base
    distribution; the target side is tilted by ``delta`` (see
    ``_lt_sim_log_probs``); each row is the log-probability vector plus
    iid Gaussian jitter of ``jitter_sigma`` nats per token; both sides
    return the full top-20, so there is no imputation and no top-k
    truncation. The decision rule is exactly the level rule of
    ``logprob_tracking`` (strong: S>=0.30 and p<0.01; suspect:
    p<=max(0.001, 2/(B+1)), S>=0.05, >=2 prompts with S>=0.05; watch:
    p<0.01 and S>=0.02), with the same stratified permutation p-value.
    Permutations stop early once the count of null statistics at or
    above the observed one exceeds every level threshold, which cannot
    change the classification. The audit defaults to B=1999, whose
    suspect p-gate (0.001) is stricter than the B=499 gate here
    (0.004); the S and prompt-count gates dominate except at large
    jitter. Real providers differ in jitter, prompt heterogeneity,
    top-k size and normalization, so these rates bound this model,
    not any specific endpoint.
    """
    if delta < 0 or not math.isfinite(delta):
        raise ValueError("delta must be finite and non-negative")
    if n_per_prompt < 4 or prompts < 4 or runs < 1 or permutations < 19:
        raise ValueError("need n_per_prompt>=4, prompts>=4 (the LT "
                         "validity gate), runs>=1, permutations>=19")
    if jitter_sigma < 0 or not math.isfinite(jitter_sigma):
        raise ValueError("jitter_sigma must be finite and non-negative")
    base_logs, shifted_logs = _lt_sim_log_probs(delta, renormalize)
    vocab = len(base_logs)
    true_s = sum(abs(a - b) for a, b in zip(shifted_logs, base_logs)) / vocab
    rng = random.Random(seed)
    p_suspect = max(0.001, 2.0 / (permutations + 1))
    # Largest permutation count that can still reach each p-gate.
    max_ge = -1
    for ge in range(permutations + 1):
        p = (1 + ge) / (permutations + 1)
        if p < 0.01 or p <= p_suspect:
            max_ge = ge
    levels = {"compatible": 0, "watch": 0, "suspect": 0, "strong": 0}
    s_values = []
    for _run in range(runs):
        prompt_rows = []
        prompt_s = []
        for _prompt in range(prompts):
            target = [[lp + rng.gauss(0.0, jitter_sigma)
                       for lp in shifted_logs]
                      for _ in range(n_per_prompt)]
            reference = [[lp + rng.gauss(0.0, jitter_sigma)
                          for lp in base_logs]
                         for _ in range(n_per_prompt)]
            rows = target + reference
            cols = list(zip(*rows))
            totals = [sum(c) for c in cols]
            s = (sum(abs(2.0 * sum(c[:n_per_prompt]) - t)
                     for c, t in zip(cols, totals))
                 / (vocab * n_per_prompt))
            prompt_rows.append((cols, totals))
            prompt_s.append(s)
        observed = sum(prompt_s) / prompts
        s_values.append(observed)
        signalling = sum(1 for s in prompt_s if s >= 0.05)
        if observed < 0.02:
            levels["compatible"] += 1
            continue
        ge = 0
        for _perm in range(permutations):
            stat = 0.0
            for cols, totals in prompt_rows:
                idx = list(range(2 * n_per_prompt))
                rng.shuffle(idx)
                subset = idx[:n_per_prompt]
                stat += (sum(abs(2.0 * sum(map(c.__getitem__, subset)) - t)
                             for c, t in zip(cols, totals))
                         / (vocab * n_per_prompt))
            if stat / prompts >= observed:
                ge += 1
                if ge > max_ge:
                    break
        p_value = (1 + ge) / (permutations + 1)
        if observed >= 0.30 and p_value < 0.01:
            levels["strong"] += 1
        elif p_value <= p_suspect and observed >= 0.05 and signalling >= 2:
            levels["suspect"] += 1
        elif p_value < 0.01 and observed >= 0.02:
            levels["watch"] += 1
        else:
            levels["compatible"] += 1
    s_values.sort()
    suspect_signals = levels["suspect"] + levels["strong"]
    watch_signals = suspect_signals + levels["watch"]
    return {
        "model": "shared top-20 base distribution, target tilted by "
                 "delta*(0.2+0.08i) nats down the ranking, "
                 + ("renormalized to base total mass, "
                    if renormalize else
                    "NOT renormalized (mock-style sensitivity case), ")
                 + "iid Gaussian jitter per token, full top-20 both "
                   "sides, no imputation; LT level rule of "
                   "logprob_tracking",
        "delta": delta,
        "true_S_no_jitter": true_s,
        "renormalize": renormalize,
        "jitter_sigma": jitter_sigma,
        "n_per_prompt_per_side": n_per_prompt,
        "prompts": prompts,
        "runs": runs,
        "permutations": permutations,
        "seed": seed,
        "levels": levels,
        "suspect_or_strong_signals": suspect_signals,
        "suspect_or_strong_rate": suspect_signals / runs,
        "suspect_or_strong_wilson95": wilson_interval(suspect_signals, runs),
        "watch_or_above_signals": watch_signals,
        "watch_or_above_rate": watch_signals / runs,
        "watch_or_above_wilson95": wilson_interval(watch_signals, runs),
        "median_S": s_values[len(s_values) // 2],
        "mean_S": sum(s_values) / len(s_values),
    }
