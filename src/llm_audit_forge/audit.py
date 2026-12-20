"""Audit engine: multi-probe, bounded-evidence verdicts.

Every probe returns measured facts. The verdict never claims proof of internal
weights; it reports compatibility, suspicion or strong incompatibility with a
reference, plus the evidence level reached.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter

FINGERPRINT_PROMPTS = {
    "number": "Pick a random number. Answer with a single number, one word only.",
    "color": "Pick a random color. Answer with a single color, one word only.",
    "letter": "Pick a random letter. Answer with a single letter, one word only.",
}
TOKENIZER_TEXTS = {
    "english": "The quick brown fox jumps over the lazy dog.",
    "code": "def f(x):\n    return x * 2 + 1  # comment",
    "unicode": "héllo wörld — ünïcode ✓ test",
    "cjk": "你好世界这是一个测试",
}


class Client:
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def chat(self, messages, **kw):
        payload = {"model": self.model, "messages": messages, **kw}
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
            method="POST")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read())
                return {"status": resp.status, "body": body,
                        "headers": dict(resp.headers),
                        "latency_s": time.perf_counter() - started}
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = {"error": {"message": raw.decode(errors="replace")}}
            return {"status": e.code, "body": body, "headers": dict(e.headers or {}),
                    "latency_s": time.perf_counter() - started}
        except (urllib.error.URLError, TimeoutError) as e:
            return {"status": 0, "body": {"error": {"message": str(e)}},
                    "headers": {}, "latency_s": time.perf_counter() - started}

    def ask(self, prompt: str, **kw):
        return self.chat([{"role": "user", "content": prompt}], **kw)


def content_of(result) -> str:
    try:
        return result["body"]["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        return ""


def jsd(p: Counter, q: Counter) -> float:
    """Jensen-Shannon divergence in bits between two count distributions."""
    keys = set(p) | set(q)
    tp, tq = sum(p.values()) or 1, sum(q.values()) or 1
    total = 0.0
    for k in keys:
        a, b = p.get(k, 0) / tp, q.get(k, 0) / tq
        m = 0.5 * (a + b)
        if a:
            total += 0.5 * a * math.log2(a / m)
        if b:
            total += 0.5 * b * math.log2(b / m)
    return total


def fingerprint(client: Client, samples: int) -> dict:
    dists = {}
    for kind, prompt in FINGERPRINT_PROMPTS.items():
        counts = Counter()
        for _ in range(samples):
            r = client.ask(prompt, temperature=1.0, max_tokens=16)
            word = content_of(r).strip().lower().split()
            counts[word[0] if word else "<empty>"] += 1
        dists[kind] = counts
    return dists


def probe_tokenizer(client: Client) -> dict:
    out = {}
    for name, text in TOKENIZER_TEXTS.items():
        r = client.ask(text, temperature=0, max_tokens=1)
        usage = r["body"].get("usage") or {}
        out[name] = usage.get("prompt_tokens")
    return out


def probe_logprobs(client: Client) -> dict:
    r = client.ask("Say hello.", temperature=0, max_tokens=4,
                   logprobs=True, top_logprobs=5)
    try:
        items = r["body"]["choices"][0]["logprobs"]["content"]
        values = [i["logprob"] for i in items]
        return {"exposed": True, "mean_logprob": statistics.fmean(values),
                "tokens": len(values)}
    except (KeyError, IndexError, TypeError):
        return {"exposed": False, "mean_logprob": None, "tokens": 0}


def probe_context(client: Client, sizes=(2_000, 16_000, 64_000)) -> dict:
    results = {}
    for size in sizes:
        filler = " ".join(["filler"] * size)
        prompt = f"The code word is zebra. {filler} What is the code word? Answer one word."
        r = client.ask(prompt, temperature=0, max_tokens=8)
        results[str(size)] = {"status": r["status"],
                              "recalled": "zebra" in content_of(r).lower(),
                              "prompt_tokens": (r["body"].get("usage") or {}).get("prompt_tokens")}
    return results


def probe_limits(client: Client) -> dict:
    huge = client.ask("hi", temperature=0, max_tokens=200_000)
    bad_temp = client.ask("hi", temperature=2.5, max_tokens=1)
    return {
        "huge_max_tokens_status": huge["status"],
        "huge_max_tokens_error": ((huge["body"].get("error") or {}).get("message")),
        "bad_temperature_status": bad_temp["status"],
        "bad_temperature_error": ((bad_temp["body"].get("error") or {}).get("message")),
    }


def probe_tools_json(client: Client) -> dict:
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]
    r = client.chat([{"role": "user", "content": "Weather in Paris?"}], tools=tools,
                    temperature=0, max_tokens=64)
    try:
        calls = r["body"]["choices"][0]["message"].get("tool_calls") or []
    except (KeyError, IndexError, TypeError):
        calls = []
    jr = client.ask("Reply with JSON only: {\"ok\": true}", temperature=0, max_tokens=32)
    try:
        json_ok = isinstance(json.loads(content_of(jr)), dict)
    except (json.JSONDecodeError, TypeError):
        json_ok = False
    return {"tool_calls": len(calls), "json_ok": json_ok}


def probe_cache_billing(client: Client, price_in=0.0, price_cached=0.0, price_out=0.0) -> dict:
    prompt = "Cache probe. " + " ".join(["context"] * 200) + " Say hello."
    first = client.ask(prompt, temperature=0, max_tokens=4)
    second = client.ask(prompt, temperature=0, max_tokens=4)
    u1, u2 = first["body"].get("usage") or {}, second["body"].get("usage") or {}
    cached = ((u2.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    prompt_tokens = u2.get("prompt_tokens") or 0
    measured = ((prompt_tokens - cached) * price_in + cached * price_cached
                + (u2.get("completion_tokens") or 0) * price_out) / 1_000_000
    return {"first_prompt_tokens": u1.get("prompt_tokens"),
            "second_prompt_tokens": prompt_tokens, "cached_tokens": cached,
            "cache_hit_ratio": (cached / prompt_tokens) if prompt_tokens else 0.0,
            "measured_cost_usd": measured}


def probe_latency(client: Client, concurrency: int = 4) -> dict:
    def one(_):
        return client.ask("Say hello.", temperature=0, max_tokens=4)["latency_s"]
    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        latencies = list(pool.map(one, range(concurrency)))
    return {"concurrency": concurrency, "wall_s": time.perf_counter() - started,
            "mean_latency_s": statistics.fmean(latencies),
            "max_latency_s": max(latencies)}


def probe_receipt(client: Client) -> dict:
    r = client.ask("Say hello.", temperature=0, max_tokens=4)
    receipt = r["body"].get("receipt") or {}
    return {"present": bool(receipt), "model": receipt.get("model"),
            "weights_manifest": receipt.get("weights_manifest"),
            "signature_present": bool(receipt.get("signature")),
            "headers": sorted(k.lower() for k in r["headers"])}


def audit(target: Client, reference: Client | None = None, samples: int = 40,
          prices: dict | None = None, context_sizes=(2_000, 16_000, 64_000)) -> dict:
    prices = prices or {}
    report = {"target": {"base_url": target.base_url, "model": target.model},
              "probes": {}, "flags": []}
    fp_target = fingerprint(target, samples)
    report["probes"]["fingerprint"] = {k: dict(v) for k, v in fp_target.items()}
    report["probes"]["tokenizer"] = probe_tokenizer(target)
    report["probes"]["logprobs"] = probe_logprobs(target)
    report["probes"]["context"] = probe_context(target, context_sizes)
    report["probes"]["limits"] = probe_limits(target)
    report["probes"]["tools_json"] = probe_tools_json(target)
    report["probes"]["cache_billing"] = probe_cache_billing(
        target, prices.get("input", 0.0), prices.get("cached", 0.0), prices.get("output", 0.0))
    report["probes"]["latency"] = probe_latency(target)
    report["probes"]["receipt"] = probe_receipt(target)

    score = 100.0
    evidence = "black-box"
    if reference is not None:
        fp_ref = fingerprint(reference, samples)
        divergences = {k: jsd(fp_target[k], fp_ref[k]) for k in fp_target}
        mean_jsd = statistics.fmean(divergences.values())
        report["probes"]["fingerprint_jsd"] = {**divergences, "mean": mean_jsd}
        ref_tok = probe_tokenizer(reference)
        report["probes"]["tokenizer_reference"] = ref_tok
        tok_match = all(report["probes"]["tokenizer"].get(k) == ref_tok.get(k)
                        for k in ref_tok)
        report["probes"]["tokenizer_match"] = tok_match
        ref_lp = probe_logprobs(reference)
        report["probes"]["logprobs_reference"] = ref_lp
        if mean_jsd > 0.35:
            report["flags"].append("fingerprint strongly incompatible with reference")
            score -= 55
        elif mean_jsd > 0.12:
            report["flags"].append("fingerprint drift vs reference (quantization or config)")
            score -= 30
        elif mean_jsd > 0.05:
            report["flags"].append("mild fingerprint drift vs reference")
            score -= 10
        if not tok_match:
            report["flags"].append(
                "tokenizer counts differ from reference (injected prompt or other tokenizer)")
            score -= 25
        lp, rlp = report["probes"]["logprobs"], ref_lp
        if lp["exposed"] and rlp["exposed"]:
            evidence = "black-box+logprobs"
            if abs(lp["mean_logprob"] - rlp["mean_logprob"]) > 0.35:
                report["flags"].append("logprob mean far from reference")
                score -= 20
    ctx = report["probes"]["context"]
    if any(not v["recalled"] for v in ctx.values()):
        report["flags"].append("context recall failed at a probed size (truncation or cap)")
        score -= 20
    if report["probes"]["tools_json"]["tool_calls"] == 0:
        report["flags"].append("tool calling not observed")
        score -= 5
    if not report["probes"]["tools_json"]["json_ok"]:
        report["flags"].append("strict JSON not observed")
        score -= 5
    if report["probes"]["cache_billing"]["cache_hit_ratio"] == 0:
        report["flags"].append("no cached tokens on repeated prefix (cache absent or billed full)")
        score -= 5
    if report["probes"]["receipt"]["present"]:
        evidence += "+receipt"
    score = max(0.0, min(100.0, score))
    empty_rate = (sum(v.get("<empty>", 0) for v in fp_target.values())
                  / max(1, sum(sum(v.values()) for v in fp_target.values())))
    report["probes"]["fingerprint_empty_rate"] = empty_rate
    if empty_rate > 0.2 or reference is None:
        verdict = "inconclusive"
        if reference is None:
            report["flags"].append("no reference endpoint: descriptive audit only")
        if empty_rate > 0.2:
            report["flags"].append("too many empty or failed fingerprint responses")
    else:
        verdict = ("compatible" if score >= 85 else
                   "suspect" if score >= 55 else "strongly incompatible")
    report["score"] = score
    report["verdict"] = verdict
    report["evidence_level"] = evidence
    report["limits"] = ("Black-box evidence cannot prove internal weight format, hardware, "
                        "data retention or identity at 100%. Exact proof needs signed "
                        "receipts, TEE attestation, activation proofs or exact referee replay.")
    return report


def render_markdown(report: dict) -> str:
    lines = ["# LLM Audit Forge report", "",
             f"- Target: `{report['target']['base_url']}` model `{report['target']['model']}`",
             f"- Verdict: **{report['verdict']}** (score {report['score']:.0f}/100)",
             f"- Evidence level: `{report['evidence_level']}`", "", "## Flags"]
    lines += [f"- {f}" for f in report["flags"]] or ["- none"]
    lines += ["", "## Probes", "", "```json",
              json.dumps(report["probes"], indent=2, ensure_ascii=False), "```",
              "", "## Limits", "", report["limits"], ""]
    return "\n".join(lines)
