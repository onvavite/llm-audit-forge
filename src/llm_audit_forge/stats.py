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


def tv_counts(p: Counter, q: Counter) -> float:
    """Total variation distance between two count distributions."""
    tp, tq = sum(p.values()), sum(q.values())
    if tp == 0 or tq == 0:
        return 0.0
    return 0.5 * sum(abs(p.get(k, 0) / tp - q.get(k, 0) / tq)
                     for k in set(p) | set(q))


def _mixture_components(groups, weights, rng, splits):
    """Cross-fitted TV and unseen-label excess for (target, reference)
    label groups. Both are lower-bound functionals for a mixture share:
    cross-fitted TV estimates sum_k sign_k (p_k - q_k) / 2 with signs
    chosen on an independent half (expectation at most the true TV,
    zero under equality); unseen excess is the target rate of labels
    absent from the reference sample minus the reference holdout rate
    of labels absent from the other reference half (the holdout uses a
    half-size reference, so the subtraction is conservative)."""
    total_w = sum(weights)
    cross_total = 0.0
    unseen_total = 0.0
    for (a, b), w in zip(groups, weights):
        ref_set = set(b)
        target_unseen = sum(1 for x in a if x not in ref_set) / len(a)
        cross_vals = []
        ref_unseen_vals = []
        for _ in range(splits):
            aa, bb = list(a), list(b)
            rng.shuffle(aa)
            rng.shuffle(bb)
            ha, hb = len(aa) // 2, len(bb) // 2
            if ha == 0 or hb == 0:
                continue
            first_half = set(bb[:hb])
            ref_unseen_vals.append(
                sum(1 for x in bb[hb:] if x not in first_half)
                / max(1, len(bb) - hb))
            for x1, y1, x2, y2 in ((aa[:ha], bb[:hb], aa[ha:], bb[hb:]),
                                   (aa[ha:], bb[hb:], aa[:ha], bb[:hb])):
                c1, c2 = Counter(x1), Counter(y1)
                d1, d2 = Counter(x2), Counter(y2)
                cats = set(c1) | set(c2) | set(d1) | set(d2)
                cross_vals.append(0.5 * sum(
                    (1 if c1.get(k, 0) / len(x1) >= c2.get(k, 0) / len(y1)
                     else -1)
                    * (d1.get(k, 0) / len(x2) - d2.get(k, 0) / len(y2))
                    for k in cats))
        cross = sum(cross_vals) / len(cross_vals) if cross_vals else 0.0
        ref_unseen = (sum(ref_unseen_vals) / len(ref_unseen_vals)
                      if ref_unseen_vals else 0.0)
        cross_total += w * cross
        unseen_total += w * (target_unseen - ref_unseen)
    return cross_total / total_w, unseen_total / total_w


def mixture_lower_bound(target_by_prompt, reference_by_prompt,
                        splits=100, bootstrap=200, bootstrap_splits=10,
                        permutations=99, seed=0):
    """Lower bound on a mixed-routing proportion, from fingerprint labels.

    Model per prompt: target = (1-pi) * reference + pi * alternate, with
    a shared pi and an *unknown* alternate distribution. Then
    TV(target, reference) = pi * TV(alternate, reference) <= pi, so any
    lower-bound functional of TV also bounds pi from below. The estimate
    is the larger of two such functionals (cross-fitted TV and
    unseen-label excess; see ``_mixture_components``), because each is
    strong where the other is weak: unseen labels catch a disjoint
    alternate, cross-fitted TV catches a same-support alternate.

    This is a lower bound, never an estimate of pi itself: pi can be
    anywhere from the bound to 1, and exceeds the bound whenever the
    alternate is close to the reference. No upper bound below 1 exists
    without assumptions about the alternate, and none is claimed. The
    interval is estimate +/- 1.96 bootstrap standard deviations,
    clipped to [0, 1]; a pooled-label permutation null q95 for the same
    estimator is reported as a detection reference.
    """
    rng = random.Random(seed)
    prompts = []
    for pid in sorted(set(target_by_prompt) & set(reference_by_prompt)):
        a = list(target_by_prompt[pid] or [])
        b = list(reference_by_prompt[pid] or [])
        if a and b:
            prompts.append((pid, a, b))
    if not prompts:
        return {"available": False,
                "reason": "no prompt with labels on both sides"}
    groups = [(a, b) for _pid, a, b in prompts]
    weights = [min(len(a), len(b)) for a, b in groups]
    cross, unseen = _mixture_components(groups, weights, rng, splits)
    estimate = min(1.0, max(0.0, cross, unseen))
    boot = []
    for _ in range(bootstrap):
        resampled = [(rng.choices(a, k=len(a)), rng.choices(b, k=len(b)))
                     for a, b in groups]
        bc, bu = _mixture_components(resampled, weights, rng,
                                     bootstrap_splits)
        boot.append(min(1.0, max(0.0, bc, bu)))
    if boot:
        mean_boot = sum(boot) / len(boot)
        sd = math.sqrt(sum((x - mean_boot) ** 2 for x in boot) / len(boot))
    else:
        sd = 0.0
    ci = [max(0.0, estimate - 1.959964 * sd),
          min(1.0, estimate + 1.959964 * sd)]
    nulls = []
    for _ in range(permutations):
        shuffled = []
        for a, b in groups:
            pooled = a + b
            rng.shuffle(pooled)
            shuffled.append((pooled[:len(a)], pooled[len(a):]))
        nc, nu = _mixture_components(shuffled, weights, rng,
                                     bootstrap_splits)
        nulls.append(min(1.0, max(0.0, nc, nu)))
    nulls.sort()
    per_prompt = {}
    for pid, a, b in prompts:
        ref_set = set(b)
        per_prompt[pid] = {
            "tv_observed": tv_counts(Counter(a), Counter(b)),
            "target_unseen_label_rate":
                sum(1 for x in a if x not in ref_set) / len(a),
            "n_target": len(a), "n_reference": len(b)}
    return {
        "available": True,
        "method": "max(cross-fitted TV, unseen-label excess) over "
                  "fingerprint prompts; bootstrap sd interval; "
                  "permutation null reference",
        "per_prompt": per_prompt,
        "cross_fitted_tv": cross,
        "unseen_label_excess": unseen,
        "incompatible_proportion_lower_bound": estimate,
        "lower_bound_ci95": ci,
        "conservative_lower_bound": ci[0],
        "bootstrap_sd": sd,
        "bootstrap_draws": bootstrap,
        "null_q95_estimate": _quantile(nulls, 0.95) if nulls else None,
        "interpretation": "at least this proportion of target responses "
                          "is incompatible with the reference "
                          "distribution (shared-mixture model, unknown "
                          "alternate). The true mixed proportion can be "
                          "larger, up to 1, if the alternate distribution "
                          "is close to the reference; this is a lower "
                          "bound, not an estimate of the routed share, "
                          "and it uses fingerprint labels only",
    }


class FingerprintEProcess:
    """Anytime-valid sequential test on paired fingerprint labels.

    Own reimplementation of the e-process idea (no upstream code). The
    i-th valid target label for a prompt is paired with the i-th valid
    reference label for the same prompt. For a pair (t, r) with t != r,
    let odds(x) be a predictable, clipped estimate of how much more
    target-like than reference-like label x has been on *previous*
    pairs of this prompt: (target_count[x]+1)/(reference_count[x]+1),
    clipped to [1/20, 20]. The pair e-variable is

        e = 1 - lam + lam * 2*odds(t) / (odds(t) + odds(r)),

    with lam = 0.5, and e = 1 when t == r. Under the null that target
    and reference labels for a prompt are iid from one distribution,
    conditional on the unordered pair {a, b} the two assignments are
    equally likely and the two e-values average to exactly 1, whatever
    predictable odds were chosen. The product (wealth) is therefore a
    test martingale: by Ville's inequality, P(wealth ever reaches
    1/alpha) <= alpha, at any stopping time. That is the whole
    guarantee, and its limit matters: the null is *exact* equality, so
    a persistent benign drift is also rejected given enough pairs.
    The audit therefore never verdicts on wealth alone: suspect needs
    peak wealth >= 1000 (anytime alpha 0.001) plus observed JSD above
    the existing 0.02 effect floor on at least 2 prompts, and the
    early-stop strong level needs wealth >= 10000 (alpha 0.0001) plus
    weighted JSD >= 0.12. The alpha = 0.01 threshold (wealth 100) is
    reported as surveillance only.
    """

    ALPHA = 0.01
    THRESHOLD = 100.0
    SUSPECT_THRESHOLD = 1000.0
    STRONG_THRESHOLD = 10000.0
    BETTING_FRACTION = 0.5
    SMOOTHING = 1.0
    ODDS_CLIP = 20.0

    def __init__(self):
        self.wealth = 1.0
        self.peak_wealth = 1.0
        self.pairs = 0
        self.counts = {}  # prompt -> {"target": Counter, "reference": Counter}
        self.pair_sequence = []  # [prompt, target_label, reference_label]
        self.crossing_pair = {}
        self.stopped_early = False

    def _odds(self, prompt, label):
        sides = self.counts.get(prompt)
        ct = sides["target"].get(label, 0) if sides else 0
        cr = sides["reference"].get(label, 0) if sides else 0
        odds = (ct + self.SMOOTHING) / (cr + self.SMOOTHING)
        return min(self.ODDS_CLIP, max(1.0 / self.ODDS_CLIP, odds))

    def update(self, prompt, target_label, reference_label):
        if target_label == reference_label:
            e_value = 1.0
        else:
            ot = self._odds(prompt, target_label)
            orr = self._odds(prompt, reference_label)
            raw = 2.0 * ot / (ot + orr)
            e_value = 1.0 - self.BETTING_FRACTION \
                + self.BETTING_FRACTION * raw
        self.wealth *= e_value
        self.pairs += 1
        sides = self.counts.setdefault(
            prompt, {"target": Counter(), "reference": Counter()})
        sides["target"][target_label] += 1
        sides["reference"][reference_label] += 1
        self.pair_sequence.append([prompt, target_label, reference_label])
        if self.wealth > self.peak_wealth:
            self.peak_wealth = self.wealth
        for threshold in (self.THRESHOLD, self.SUSPECT_THRESHOLD,
                          self.STRONG_THRESHOLD):
            key = str(int(threshold))
            if key not in self.crossing_pair and self.wealth >= threshold:
                self.crossing_pair[key] = self.pairs
        return e_value

    def per_prompt_jsd(self):
        return {prompt: jsd_counts(sides["target"], sides["reference"])
                for prompt, sides in sorted(self.counts.items())}

    def weighted_jsd(self):
        total = sum(sum(s["target"].values()) for s in self.counts.values())
        if not total:
            return 0.0
        return sum(sum(s["target"].values())
                   * jsd_counts(s["target"], s["reference"])
                   for s in self.counts.values()) / total

    def prompts_above_effect_floor(self, floor=0.02, min_pairs=10):
        return sum(1 for prompt, sides in self.counts.items()
                   if sum(sides["target"].values()) >= min_pairs
                   and jsd_counts(sides["target"],
                                  sides["reference"]) > floor)

    def suspect_gate_met(self):
        return (self.peak_wealth >= self.SUSPECT_THRESHOLD
                and self.weighted_jsd() > 0.02
                and self.prompts_above_effect_floor() >= 2)

    def strong_gate_met(self, min_pairs_per_prompt=30):
        if not self.counts:
            return False
        return (self.peak_wealth >= self.STRONG_THRESHOLD
                and self.weighted_jsd() >= 0.12
                and self.prompts_above_effect_floor() >= 2
                and min(sum(s["target"].values())
                        for s in self.counts.values())
                >= min_pairs_per_prompt
                and len(self.counts) >= 3)

    def summary(self, observed_counts=None):
        return {
            "method": "paired-label betting e-process (own "
                      "reimplementation; predictable clipped odds, "
                      "betting fraction 0.5, smoothing 1, odds clip 20)",
            "alpha": self.ALPHA,
            "threshold": self.THRESHOLD,
            "suspect_threshold": self.SUSPECT_THRESHOLD,
            "strong_threshold": self.STRONG_THRESHOLD,
            "betting_fraction": self.BETTING_FRACTION,
            "smoothing": self.SMOOTHING,
            "odds_clip": self.ODDS_CLIP,
            "wealth": self.wealth,
            "peak_wealth": self.peak_wealth,
            "log10_peak_wealth": math.log10(self.peak_wealth)
            if self.peak_wealth > 0 else None,
            "pairs": self.pairs,
            "pairs_per_prompt": {
                prompt: sum(sides["target"].values())
                for prompt, sides in sorted(self.counts.items())},
            "crossing_pair": dict(self.crossing_pair),
            "stopped_early": self.stopped_early,
            "weighted_jsd_paired": self.weighted_jsd(),
            "per_prompt_jsd_paired": self.per_prompt_jsd(),
            "prompts_jsd_gt_0_02": self.prompts_above_effect_floor(),
            "suspect_gate_met": self.suspect_gate_met(),
            "strong_gate_met": self.strong_gate_met(),
            "observed_counts": observed_counts if observed_counts is not None
            else {prompt: {side: dict(sides[side])
                           for side in ("target", "reference")}
                  for prompt, sides in sorted(self.counts.items())},
            "paired_counts": {
                prompt: {side: dict(sides[side])
                         for side in ("target", "reference")}
                for prompt, sides in sorted(self.counts.items())},
            "pair_sequence": [list(pair) for pair in self.pair_sequence],
            "interpretation": "wealth is anytime-valid against exact "
                              "equality of the paired label distributions "
                              "(Ville: P(ever >= 1/alpha) <= alpha). It is "
                              "not a benign-drift tolerance test: verdicts "
                              "additionally require the JSD effect gates "
                              "above. pair_sequence plus the parameters "
                              "recompute wealth exactly; observed_counts "
                              "are all valid labels, paired_counts the "
                              "paired subset",
        }


def simulate_eprocess(true_jsd, pairs_per_prompt=60, prompts=3, runs=200,
                      seed=20261220, base=(0.40, 0.25, 0.20, 0.15)):
    """Monte-Carlo calibration/power of the e-process thresholds.

    Model, stated because the numbers mean nothing without it: every
    prompt shares the same 4-category base distribution, the target is
    shifted to the stated true JSD by moving mass between the two
    largest categories, pairs are iid and fed round-robin by prompt.
    Real prompts differ per prompt and real serving can drift; these
    rates bound this model only. Crossing is peak wealth reaching the
    threshold at any pair (anytime), which is the Ville event.
    """
    rng = random.Random(seed)
    cats = [chr(ord("a") + i) for i in range(len(base))]
    alt = list(base) if true_jsd == 0 else _alt_distribution(
        list(base), true_jsd)
    actual = jsd_probs(base, alt)
    thresholds = (100, 1000, 10000)
    crossings = {t: 0 for t in thresholds}
    first_cross_100 = []
    suspect_gate = 0
    for _ in range(runs):
        proc = FingerprintEProcess()
        for _i in range(pairs_per_prompt):
            for p in range(prompts):
                proc.update(f"p{p}",
                            rng.choices(cats, weights=alt)[0],
                            rng.choices(cats, weights=base)[0])
        for t in thresholds:
            if str(t) in proc.crossing_pair:
                crossings[t] += 1
        if "100" in proc.crossing_pair:
            first_cross_100.append(proc.crossing_pair["100"])
        if proc.suspect_gate_met():
            suspect_gate += 1
    first_cross_100.sort()
    return {"true_jsd_target": true_jsd, "true_jsd_actual": round(actual, 6),
            "pairs_per_prompt": pairs_per_prompt, "prompts": prompts,
            "pairs_total": pairs_per_prompt * prompts, "runs": runs,
            "seed": seed, "base_distribution": list(base),
            "crossings": {str(t): {"count": crossings[t],
                                   "rate": crossings[t] / runs if runs else 0.0,
                                   "wilson95": wilson_interval(
                                       crossings[t], runs)}
                          for t in thresholds},
            "suspect_gate": {"count": suspect_gate,
                             "rate": suspect_gate / runs if runs else 0.0,
                             "wilson95": wilson_interval(suspect_gate, runs)},
            "median_pairs_to_cross_100": (
                first_cross_100[len(first_cross_100) // 2]
                if first_cross_100 else None)}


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
