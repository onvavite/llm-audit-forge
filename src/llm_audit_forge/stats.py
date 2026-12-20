"""Statistics for calibrated fingerprint comparison. Stdlib only.

Methods reimplemented from published descriptions (permutation testing,
bootstrap intervals, Holm correction, Wilson interval). No upstream code.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter

NUMBER_WORDS = {}
_en = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
_fr = "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize dix-sept dix-huit dix-neuf vingt".split()
for _i, _w in enumerate(_en):
    NUMBER_WORDS[_w] = str(_i)
for _i, _w in enumerate(_fr):
    NUMBER_WORDS[_w] = str(_i)
NUMBER_WORDS.update({"zero": "0", "quarante-deux": "42", "forty-two": "42",
                     "cent": "100", "hundred": "100", "mille": "1000"})
COLORS = {"blue", "green", "red", "purple", "black", "white", "yellow", "orange",
          "pink", "brown", "gray", "grey", "bleu", "vert", "rouge", "violet",
          "noir", "blanc", "jaune", "rose", "marron", "gris"}
_COLOR_FR = {"bleu": "blue", "vert": "green", "rouge": "red", "violet": "purple",
             "noir": "black", "blanc": "white", "jaune": "yellow", "rose": "pink",
             "marron": "brown", "gris": "gray", "grey": "gray"}


def normalize_answer(kind: str, text: str) -> str:
    """Map a free-form one-word answer onto a canonical category.

    Preambles, punctuation, number words (EN/FR) and colour translations are
    folded so they do not inflate the category count k (and hence the null
    bias of empirical JSD). Anything unrecognised is the explicit category
    ``other`` -- counted, never silently dropped.
    """
    if not text:
        return "other"
    low = text.strip().lower()
    tokens = re.findall(r"[a-zà-ÿ]+(?:-[a-zà-ÿ]+)?|\d+", low)
    if kind == "number":
        for tok in tokens:
            if tok.isdigit():
                return str(int(tok))
            if tok in NUMBER_WORDS:
                return NUMBER_WORDS[tok]
        return "other"
    if kind == "color":
        for tok in tokens:
            if tok in COLORS:
                return _COLOR_FR.get(tok, tok)
        return "other"
    if kind == "letter":
        for tok in tokens:
            if len(tok) == 1 and tok.isalpha():
                return tok
        return "other"
    return tokens[0] if tokens else "other"


def jsd_counts(p: Counter, q: Counter) -> float:
    """Jensen-Shannon divergence in bits between two count distributions."""
    tp, tq = sum(p.values()), sum(q.values())
    if tp == 0 or tq == 0:
        return 0.0
    total = 0.0
    for k in set(p) | set(q):
        a, b = p.get(k, 0) / tp, q.get(k, 0) / tq
        m = 0.5 * (a + b)
        if a:
            total += 0.5 * a * math.log2(a / m)
        if b:
            total += 0.5 * b * math.log2(b / m)
    return total


def jsd_probs(p, q) -> float:
    total = 0.0
    for a, b in zip(p, q):
        m = 0.5 * (a + b)
        if a:
            total += 0.5 * a * math.log2(a / m)
        if b:
            total += 0.5 * b * math.log2(b / m)
    return total


def _quantile(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[idx]


def permutation_jsd(a_labels, b_labels, permutations=999, seed=0):
    """Pooled-label permutation test for one prompt.

    Returns dict with observed JSD, p = (1+count)/(B+1) (never 0), and the
    permutation-null median / 95th percentile.
    """
    rng = random.Random(seed)
    obs = jsd_counts(Counter(a_labels), Counter(b_labels))
    pooled = list(a_labels) + list(b_labels)
    na, nb = len(a_labels), len(b_labels)
    nulls, ge = [], 0
    for _ in range(permutations):
        rng.shuffle(pooled)
        val = jsd_counts(Counter(pooled[:na]), Counter(pooled[na:na + nb]))
        nulls.append(val)
        if val >= obs:
            ge += 1
    nulls.sort()
    return {"jsd": obs, "p_value": (1 + ge) / (permutations + 1),
            "null_median": _quantile(nulls, 0.5), "null_q95": _quantile(nulls, 0.95),
            "permutations": permutations}


def stratified_permutation_jsd(pairs, permutations=999, seed=0):
    """Global test: permute labels independently within each prompt.

    ``pairs`` is a list of (a_labels, b_labels). Statistic is the
    n-weighted mean JSD across prompts, so one divergent prompt is not
    averaged away silently (per-prompt results are reported separately).
    """
    rng = random.Random(seed)
    weights = [len(a) + len(b) for a, b in pairs]
    total_w = sum(weights) or 1

    def stat(groups):
        return sum(w * jsd_counts(Counter(a), Counter(b))
                   for w, (a, b) in zip(weights, groups)) / total_w

    obs = stat(pairs)
    pooled = [list(a) + list(b) for a, b in pairs]
    sizes = [(len(a), len(b)) for a, b in pairs]
    nulls, ge = [], 0
    for _ in range(permutations):
        groups = []
        for pool, (na, nb) in zip(pooled, sizes):
            rng.shuffle(pool)
            groups.append((pool[:na], pool[na:na + nb]))
        val = stat(groups)
        nulls.append(val)
        if val >= obs:
            ge += 1
    nulls.sort()
    return {"jsd": obs, "p_value": (1 + ge) / (permutations + 1),
            "null_median": _quantile(nulls, 0.5), "null_q95": _quantile(nulls, 0.95),
            "permutations": permutations}


def bootstrap_jsd_ci(a_labels, b_labels, draws=500, seed=0, level=0.95):
    rng = random.Random(seed)
    if not a_labels or not b_labels:
        return [0.0, 0.0]
    vals = []
    for _ in range(draws):
        a = Counter(rng.choice(a_labels) for _ in a_labels)
        b = Counter(rng.choice(b_labels) for _ in b_labels)
        vals.append(jsd_counts(a, b))
    vals.sort()
    lo = (1 - level) / 2
    return [_quantile(vals, lo), _quantile(vals, 1 - lo)]


def aa_floor(a_labels, b_labels, splits=200, seed=0):
    """A/A split-half noise floor measured inside the run.

    Each side is split in half repeatedly; JSD between halves is computed.
    Half-samples have roughly twice the null bias of full samples, so the
    reported ``scaled_q95`` divides by two as a first-order correction and
    is labelled as such. The permutation null remains the primary scale.
    """
    rng = random.Random(seed)
    vals = []
    for labels in (a_labels, b_labels):
        n = len(labels)
        if n < 8:
            continue
        pool = list(labels)
        for _ in range(splits // 2):
            rng.shuffle(pool)
            vals.append(jsd_counts(Counter(pool[:n // 2]), Counter(pool[n // 2:])))
    if not vals:
        return {"median": None, "q95": None, "scaled_q95": None, "splits": 0}
    vals.sort()
    q95 = _quantile(vals, 0.95)
    return {"median": _quantile(vals, 0.5), "q95": q95,
            "scaled_q95": q95 / 2.0, "splits": len(vals)}


def holm_adjust(p_values):
    """Holm step-down adjusted p-values, order preserved."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_values[idx])
        running = max(running, val)
        adjusted[idx] = running
    return adjusted


def wilson_interval(successes, n, z=1.959964):
    if n == 0:
        return [0.0, 1.0]
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _alt_distribution(base, target_jsd):
    """Shift mass between the two largest categories to hit a true JSD."""
    lo, hi = 0.0, min(base[0], 1 - base[1]) - 1e-9
    for _ in range(80):
        mid = (lo + hi) / 2
        alt = list(base)
        alt[0] -= mid
        alt[1] += mid
        if jsd_probs(base, alt) < target_jsd:
            lo = mid
        else:
            hi = mid
    alt = list(base)
    alt[0] -= lo
    alt[1] += lo
    return alt


def simulate_jsd(true_jsd, n, runs=200, permutations=99, seed=20261220,
                 base=(0.40, 0.25, 0.20, 0.15), alpha=0.01, effect_floor=0.02):
    """Reproducible Monte-Carlo of the core single-prompt decision rule.

    Rule simulated: pooled permutation p <= alpha AND observed JSD >
    effect_floor. This bounds only the single-prompt fingerprint rule,
    not the global verdict: other axes (LT, tokenizer, context, cache,
    reasoning, reliability) can each produce suspect, and LT can detect
    drift the fingerprint misses.
    """
    rng = random.Random(seed)
    cats = [chr(ord("a") + i) for i in range(len(base))]
    alt = list(base) if true_jsd == 0 else _alt_distribution(list(base), true_jsd)
    actual = jsd_probs(base, alt)
    signals = 0
    for run in range(runs):
        a = rng.choices(cats, weights=base, k=n)
        b = rng.choices(cats, weights=alt, k=n)
        res = permutation_jsd(a, b, permutations=permutations,
                              seed=rng.randrange(1 << 30))
        if res["p_value"] <= alpha and res["jsd"] > effect_floor:
            signals += 1
    return {"true_jsd_target": true_jsd, "true_jsd_actual": round(actual, 6),
            "n_per_side": n, "runs": runs, "permutations": permutations,
            "alpha": alpha, "effect_floor": effect_floor, "seed": seed,
            "signals": signals, "rate": signals / runs if runs else 0.0,
            "wilson95": wilson_interval(signals, runs)}
