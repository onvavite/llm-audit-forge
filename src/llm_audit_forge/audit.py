"""Audit engine: multi-probe, bounded-evidence, per-axis verdicts.

Design rules (see research/integration-plan.md):
- Every observation carries a validity status; only ``ok`` observations
  enter distributions. Coverage gates apply to BOTH sides.
- No reference, or a failing reference, means identity is inconclusive /
  descriptive only -- never compatible.
- Verdicts are per axis (identity, capability, billing_cache, provenance,
  reliability). There is no score-as-verdict; an uncalibrated triage index
  is reported only as a secondary field and is null when inconclusive.
- Transport is bounded: URL validation, no redirect following (so the
  Authorization header can never be forwarded to another origin), 2 MiB
  read cap, header whitelist, bounded retries, request/cost budget.
"""
from __future__ import annotations

import threading
import hashlib
import http.client
import ipaddress
import json
import math
import random
import re
import socket
import ssl
import statistics
import time
import urllib.parse
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import __version__
from .logprobs import logprob_shape, logprob_tracking, parse_top_logprobs
from .stats import (FingerprintEProcess, aa_floor, bootstrap_jsd_ci,
                    holm_adjust, jsd_counts, mixture_lower_bound,
                    normalize_answer, permutation_jsd,
                    stratified_permutation_jsd, wilson_interval)

BATTERY_VERSION = ("fingerprint-v2+lt-v1+output-clamp-v1+mixed-bound-v1+"
                   "reasoning-v2+eprocess-v1+protocol-v1")
REASONING_GENERATOR_SPEC = "reasoning-v2:a[11,98]+b[3,18]*c[3,18]:exact-number"
REASONING_GENERATOR_ID = hashlib.sha256(
    REASONING_GENERATOR_SPEC.encode()).hexdigest()[:16]
MAX_RESPONSE_BYTES = 2 * 1024 * 1024
HEADER_WHITELIST = {"server", "x-request-id", "retry-after",
                    "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests",
                    "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens",
                    "ratelimit-limit", "ratelimit-remaining", "location"}
FINGERPRINT_PROMPTS = {
    "number": "Pick a random number. Answer with a single number, one word only.",
    "color": "Pick a random color. Answer with a single color, one word only.",
    "letter": "Pick a random letter. Answer with a single letter, one word only.",
}
_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9_\-\.]{8,}|"
    r"(?:api[_-]?key|token|secret)\s*[:=]\s*\S+)", re.IGNORECASE)


def _is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) \
        and math.isfinite(v)


def redact(text, secrets=(), limit=500):
    """Generic secret patterns plus exact replacement of the real keys.

    ``limit`` truncates provider error strings; the final report pass
    passes ``limit=None`` so a whole serialised report can be redacted.
    """
    if not isinstance(text, str):
        return text
    out = text
    for secret in secrets or ():
        if isinstance(secret, str) and secret:
            out = out.replace(secret, "[redacted]")
    out = _SECRET_RE.sub("[redacted]", out)
    return out[:limit] if limit is not None else out


def redact_secrets_in_obj(obj, secrets):
    """Recursively exact-redact real keys in every string of a report."""
    secrets = [x for x in (secrets or ()) if isinstance(x, str) and x]
    if not secrets:
        return obj
    if isinstance(obj, str):
        out = obj
        for secret in secrets:
            out = out.replace(secret, "[redacted]")
        return out
    if isinstance(obj, dict):
        return {redact_secrets_in_obj(k, secrets):
                redact_secrets_in_obj(v, secrets) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_secrets_in_obj(v, secrets) for v in obj]
    if isinstance(obj, tuple):
        return [redact_secrets_in_obj(v, secrets) for v in obj]
    return obj


def sanitize_json_obj(obj):
    """Replace non-finite floats (provider NaN/Infinity) with strings so
    the report is strict JSON, never Python's NaN token."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return "NaN" if math.isnan(obj) else (
            "Infinity" if obj > 0 else "-Infinity")
    if isinstance(obj, dict):
        return {k: sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_obj(v) for v in obj]
    return obj


def extract_content_text(message):
    """Text of a chat message, or None when content is malformed.

    Accepts a plain string and the list-of-parts shape
    ([{"type": "text", "text": ...}, ...]) real providers return.
    """
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if content is None:
        return ""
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
        if parts or not content:
            return "".join(parts)
        return None
    return None


def error_message_of(body):
    """Tolerant provider error extraction: dict, string, or top-level."""
    if not isinstance(body, dict):
        return None
    err = body.get("error")
    if isinstance(err, str):
        return err
    if isinstance(err, dict) and isinstance(err.get("message"), str):
        return err["message"]
    if isinstance(body.get("message"), str):
        return body["message"]
    return None


class BudgetExceeded(Exception):
    pass


# Fixed per-request template/system-prompt margin in the worst-case
# reservation, on top of 1 token per prompt character. A provider that
# injects more than this can still exceed the cap on that one request;
# the excess is then recorded and every later request is refused.
TEMPLATE_MARGIN_TOKENS = 1024


@dataclass
class Budget:
    """Request cap plus dollar cap enforced by worst-case reservation.

    ``check`` reserves the worst case (1 token per prompt character +
    template margin, plus ``max_tokens`` output) BEFORE the request is
    sent and refuses when the reservation would cross the cap.
    ``record_usage`` reconciles one attempt: valid reported usage
    replaces its reservation with the actual cost; absent, negative,
    non-finite or malformed usage keeps the reservation and marks
    ``cost_known=False``. Absent usage therefore cannot bypass the cap,
    and negative usage cannot mint credit.
    """
    max_requests: int = 2000
    max_cost_usd: float | None = None
    price_input: float = 0.0     # USD per 1M tokens; 0 means unknown
    price_cached: float = 0.0
    price_output: float = 0.0
    requests_used: int = 0
    cost_used_usd: float = 0.0        # sum of valid reported usage costs
    cost_reserved_usd: float = 0.0    # committed worst-case total
    cost_known: bool = True
    stopped_reason: str | None = None
    _pending: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        if not isinstance(self.max_requests, int) \
                or isinstance(self.max_requests, bool) \
                or self.max_requests <= 0:
            raise ValueError("max_requests must be a positive integer")
        for name in ("price_input", "price_cached", "price_output"):
            v = getattr(self, name)
            if not _is_number(v) or v < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.max_cost_usd is not None and (
                not _is_number(self.max_cost_usd) or self.max_cost_usd < 0):
            raise ValueError("max_cost_usd must be finite and non-negative")

    @property
    def prices_known(self):
        return self.price_input > 0 and self.price_output > 0

    def worst_case_cost(self, prompt_chars: int, max_tokens: int):
        if not self.prices_known:
            return None
        est_in = max(1, int(prompt_chars)) + TEMPLATE_MARGIN_TOKENS
        return (est_in * self.price_input
                + max(0, int(max_tokens)) * self.price_output) / 1_000_000

    def check(self, prompt_chars=0, max_tokens=0):
        if self.requests_used >= self.max_requests:
            self.stopped_reason = "request cap reached"
            raise BudgetExceeded(self.stopped_reason)
        if self.max_cost_usd is not None:
            if not self.prices_known:
                self.stopped_reason = ("cost cap set but input/output "
                                       "prices unknown; refusing to send "
                                       "unbounded requests")
                raise BudgetExceeded(self.stopped_reason)
            if not _is_number(max_tokens) or max_tokens <= 0:
                self.stopped_reason = ("cost cap set but max_tokens not "
                                       "bounded; refusing to send")
                raise BudgetExceeded(self.stopped_reason)
            worst = self.worst_case_cost(prompt_chars, max_tokens)
            if self.cost_reserved_usd + worst > self.max_cost_usd:
                self.stopped_reason = "cost cap would be exceeded by worst case"
                raise BudgetExceeded(self.stopped_reason)
            self.cost_reserved_usd += worst
            self._pending.append(worst)
        elif self.prices_known and _is_number(max_tokens) and max_tokens > 0:
            worst = self.worst_case_cost(prompt_chars, max_tokens)
            self.cost_reserved_usd += worst
            self._pending.append(worst)
        else:
            self._pending.append(None)

    def record_attempt(self):
        self.requests_used += 1

    def record_usage(self, usage):
        pending = self._pending.pop(0) if self._pending else None
        if not self.prices_known:
            self.cost_known = False
            return
        actual = self._usage_cost(usage)
        if actual is None:
            # Absent/invalid usage: keep the worst-case reservation.
            self.cost_known = False
            return
        self.cost_used_usd += actual
        if pending is not None:
            self.cost_reserved_usd = max(
                self.cost_used_usd,
                self.cost_reserved_usd - pending + actual)
        else:
            self.cost_reserved_usd = max(self.cost_reserved_usd,
                                         self.cost_used_usd)
        if self.max_cost_usd is not None \
                and self.cost_reserved_usd > self.max_cost_usd:
            self.stopped_reason = ("reported usage exceeded the reserved "
                                   "worst case; cap crossed by provider "
                                   "accounting, later requests refused")

    def _usage_cost(self, usage):
        if not isinstance(usage, dict):
            return None
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        if not _is_number(prompt) or not _is_number(completion) \
                or prompt < 0 or completion < 0:
            return None
        cached_raw = _cached_tokens_raw(usage)
        if cached_raw is None:
            cached = 0
        elif not _is_number(cached_raw) or cached_raw < 0 \
                or cached_raw > prompt:
            return None
        else:
            cached = cached_raw
        return ((prompt - cached) * self.price_input
                + cached * (self.price_cached or self.price_input)
                + completion * self.price_output) / 1_000_000

    def summary(self):
        return {"max_requests": self.max_requests,
                "requests_used": self.requests_used,
                "max_cost_usd": self.max_cost_usd,
                "cost_used_usd": round(self.cost_used_usd, 6)
                if self.prices_known else None,
                "cost_reserved_usd": round(self.cost_reserved_usd, 6)
                if self.prices_known else None,
                "cost_known": self.cost_known and self.prices_known,
                "cost_note": ("dollar cap enforced by worst-case "
                              "reservation before each request (1 token "
                              "per prompt character + "
                              f"{TEMPLATE_MARGIN_TOKENS} template margin + "
                              "max_tokens output); valid reported usage "
                              "reconciles its reservation down to actual, "
                              "absent/invalid usage keeps the reservation. "
                              "A provider injecting more than the margin "
                              "or reporting usage beyond max_tokens can "
                              "cross the cap on that request; later "
                              "requests are then refused."
                              if self.prices_known else
                              "prices not declared (need input and output): "
                              "cost unknown, not zero; a dollar cap "
                              "without both prices is refused"),
                "stopped_reason": self.stopped_reason}


def _cached_tokens_raw(usage):
    if not isinstance(usage, dict):
        return None
    for key in ("prompt_cache_hit_tokens", "cache_read_input_tokens",
                "cached_tokens"):
        if key in usage:
            return usage[key]
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and "cached_tokens" in details:
        return details["cached_tokens"]
    return None


def cached_tokens_of(usage) -> int:
    raw = _cached_tokens_raw(usage)
    if _is_number(raw) and raw >= 0:
        return int(raw)
    return 0


def _is_loopback(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_base_url(base_url: str, allow_http: bool = False) -> str:
    """Validate and return a cleaned base URL. Raises ValueError.

    Error messages never echo the URL (it may carry a secret). The port
    is validated here so an out-of-range port is a usage error, not a
    traceback at Client construction; --dry-run goes through this too.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("base URL must be a non-empty string")
    parts = urllib.parse.urlsplit(base_url)
    if parts.scheme not in ("http", "https"):
        raise ValueError("base URL scheme must be http(s)")
    if parts.username or parts.password:
        raise ValueError("base URL must not contain userinfo (secret in report risk)")
    if parts.query or parts.fragment:
        raise ValueError("base URL must not contain query string or fragment")
    if not parts.hostname:
        raise ValueError("base URL must contain a host")
    try:
        port = parts.port
    except ValueError:
        raise ValueError("base URL port is invalid or out of range") from None
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("base URL port is invalid or out of range")
    if parts.scheme == "http" and not _is_loopback(parts.hostname) and not allow_http:
        raise ValueError("http:// to a non-loopback host would send the API key "
                         "in clear; use https or pass --allow-http explicitly")
    return base_url.rstrip("/")


def _clean_location(val: str) -> str:
    """Location reduced to scheme/host/port/path: no userinfo, no query."""
    try:
        p = urllib.parse.urlsplit(val)
        host = p.hostname
        if not host:
            return p.path or "[redacted-location]"
        try:
            port = p.port
        except ValueError:
            port = None
        netloc = f"[{host}]" if ":" in host else host
        if port:
            netloc = f"{netloc}:{port}"
        return urllib.parse.urlunsplit((p.scheme, netloc, p.path, "", ""))
    except ValueError:
        return "[redacted-location]"


def _whitelist_headers(headers, secrets=()) -> list:
    out = []
    if headers is None:
        return out
    items = headers.items() if hasattr(headers, "items") else headers
    for item in items:
        try:
            name, value = item
        except (TypeError, ValueError):
            continue
        if not isinstance(name, str):
            continue
        lname = name.lower()
        if lname in HEADER_WHITELIST:
            val = str(value)
            if lname == "location":
                val = _clean_location(val)
            out.append([lname, redact(val, secrets=secrets)[:128]])
    return out


class Client:
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 timeout: float = 30.0, allow_http: bool = False,
                 budget: Budget | None = None, max_retries: int = 2):
        self.base_url = validate_base_url(base_url, allow_http=allow_http)
        self.base_url_redacted = self.base_url
        if not isinstance(model, str) or not model:
            raise ValueError("model must be a non-empty string")
        self.model = model
        if api_key is not None:
            if not isinstance(api_key, str) or not api_key:
                raise ValueError("api key must be a non-empty string")
            if "\r" in api_key or "\n" in api_key:
                # Never echo the key in the error.
                raise ValueError("api key contains CR/LF; refusing to use it")
        self.api_key = api_key
        if not _is_number(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        self.timeout = timeout
        self.budget = budget
        self.max_retries = max_retries
        self._conn = None
        self._lock = threading.Lock()
        parts = urllib.parse.urlsplit(self.base_url)
        self._scheme = parts.scheme
        self._host = parts.hostname
        self._port = parts.port
        self._path_prefix = parts.path.rstrip("/")

    def chat(self, messages, **kw):
        with self._lock:
            return self._chat_locked(messages, **kw)

    def close(self):
        with self._lock:
            self._drop_connection()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _chat_locked(self, messages, **kw):
        payload = {"model": self.model, "messages": messages, **kw}
        # Whole payload characters (tools schema included) feed the
        # worst-case reservation at 1 token per character.
        try:
            prompt_chars = len(json.dumps(payload, ensure_ascii=False))
        except (TypeError, ValueError):
            prompt_chars = sum(len(str(m.get("content", "")))
                               for m in messages if isinstance(m, dict))
        max_tokens = kw.get("max_tokens") or 0
        attempts = 0
        last_obs = None
        while True:
            attempts += 1
            if self.budget is not None:
                try:
                    self.budget.check(prompt_chars, max_tokens)
                except BudgetExceeded as exc:
                    if last_obs is not None:
                        return last_obs
                    return self._obs("budget_exceeded", 0, {}, [], 0.0,
                                     attempts - 1, str(exc))
                self.budget.record_attempt()
            obs = self._attempt(payload)
            obs["attempts"] = attempts
            retryable = obs["status"] == 429 or 500 <= obs["status"] < 600
            # Never retry a read timeout: the request may have been billed.
            if retryable and attempts <= self.max_retries:
                if self.budget is not None:
                    # Reconcile this attempt's reservation before retrying;
                    # an error attempt without usage keeps its reservation.
                    self.budget.record_usage(
                        obs["body"].get("usage")
                        if isinstance(obs["body"], dict) else None)
                last_obs = obs
                delay = min(30.0, self._retry_after(obs)
                            if obs["status"] == 429 else 0.05 * attempts)
                delay += random.uniform(0, 0.05)
                time.sleep(min(delay, 2.0) if delay else 0.01)
                continue
            if self.budget is not None:
                self.budget.record_usage(
                    obs["body"].get("usage")
                    if isinstance(obs["body"], dict) else None)
            return obs

    @staticmethod
    def _retry_after(obs):
        for name, value in obs["headers"]:
            if name == "retry-after":
                try:
                    v = float(value)
                    return v if math.isfinite(v) and v >= 0 else 1.0
                except (TypeError, ValueError):
                    return 1.0
        return 1.0

    def _obs(self, validity, status, body, headers, latency, attempts=1, error=None):
        return {"validity": validity, "status": status, "body": body,
                "headers": headers, "latency_s": latency,
                "attempts": attempts,
                "error": redact(error, secrets=[self.api_key])
                if error else None}

    def _connection(self):
        if self._conn is None:
            if self._scheme == "https":
                self._conn = http.client.HTTPSConnection(
                    self._host, self._port, timeout=self.timeout,
                    context=ssl.create_default_context())
            else:
                self._conn = http.client.HTTPConnection(
                    self._host, self._port, timeout=self.timeout)
            try:
                self._conn.connect()
                self._conn.sock.setsockopt(socket.IPPROTO_TCP,
                                           socket.TCP_NODELAY, 1)
            except OSError:
                self._drop_connection()
                raise
        return self._conn

    def _drop_connection(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _attempt(self, payload):
        # Direct http.client: redirects are never followed, so the
        # Authorization header can never be forwarded to another origin.
        # The connection is reused (keep-alive) and dropped on any error.
        body_bytes = json.dumps(payload).encode()
        headers_req = {"Content-Type": "application/json",
                       "Content-Length": str(len(body_bytes))}
        if self.api_key:
            headers_req["Authorization"] = f"Bearer {self.api_key}"
        started = time.perf_counter()
        try:
            conn = self._connection()
            conn.request("POST", f"{self._path_prefix}/chat/completions",
                         body=body_bytes, headers=headers_req)
            resp = conn.getresponse()
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            latency = time.perf_counter() - started
            headers = _whitelist_headers(resp.getheaders(),
                                         secrets=[self.api_key])
            status = resp.status
            if len(raw) > MAX_RESPONSE_BYTES:
                self._drop_connection()
                return self._obs("malformed", status, {}, headers, latency,
                                 error="response exceeds 2 MiB cap")
            if resp.will_close:
                self._drop_connection()
            if status >= 300:
                try:
                    body = json.loads(raw.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    body = {"error": {"message": redact(
                        raw.decode(errors="replace"))}}
                return self._obs("http_error", status, body, headers, latency,
                                 error=error_message_of(body))
            try:
                body = json.loads(raw.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                return self._obs("malformed", status, {}, headers, latency,
                                 error=f"invalid JSON body: {exc}")
            return self._classify(status, body, headers, latency)
        except (TimeoutError, ConnectionResetError, http.client.HTTPException,
                ssl.SSLError, OSError, ValueError, UnicodeError) as exc:
            self._drop_connection()
            latency = time.perf_counter() - started
            is_timeout = isinstance(exc, TimeoutError) or \
                "timed out" in str(exc).lower()
            return self._obs("timeout" if is_timeout else "http_error", 0, {},
                             [], latency, error=str(exc))

    def _classify(self, status, body, headers, latency):
        """Any provider payload shape becomes an observation, never a crash."""
        if not isinstance(body, dict):
            return self._obs("malformed", status, {}, headers, latency,
                             error="response body is not a JSON object")
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices \
                or not isinstance(choices[0], dict):
            return self._obs("malformed", status, body, headers, latency,
                             error="choices missing or malformed")
        choice = choices[0]
        message = choice.get("message")
        if message is None and isinstance(choice.get("text"), str):
            message = {"content": choice["text"]}
        if not isinstance(message, dict):
            return self._obs("malformed", status, body, headers, latency,
                             error="choices[0].message malformed")
        if message.get("refusal") or choice.get("finish_reason") == "content_filter":
            return self._obs("refusal", status, body, headers, latency)
        content = extract_content_text(message)
        tool_calls = message.get("tool_calls")
        has_tools = isinstance(tool_calls, list) and bool(tool_calls)
        if content is None and not has_tools:
            return self._obs("malformed", status, body, headers, latency,
                             error="message content malformed")
        if not (content or "").strip() and not has_tools:
            return self._obs("empty", status, body, headers, latency)
        return self._obs("ok", status, body, headers, latency)

    def ask(self, prompt: str, **kw):
        return self.chat([{"role": "user", "content": prompt}], **kw)


def content_of(result) -> str:
    try:
        message = result["body"]["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return ""
    return extract_content_text(message) or ""


def jsd(p: Counter, q: Counter) -> float:
    return jsd_counts(p, q)


def _usage_of(obs):
    body = obs.get("body") if isinstance(obs, dict) else None
    if not isinstance(body, dict):
        return None
    usage = body.get("usage")
    return usage if isinstance(usage, dict) else None


def _model_of(obs):
    body = obs.get("body") if isinstance(obs, dict) else None
    if not isinstance(body, dict):
        return None
    model = body.get("model")
    return model if isinstance(model, str) else None


def _finish_of(obs):
    try:
        finish = obs["body"]["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        return None
    return finish if isinstance(finish, str) else None


def _obs_record(side, probe, obs, extra=None):
    body = obs.get("body") if isinstance(obs, dict) else None
    usage_malformed = isinstance(body, dict) and "usage" in body \
        and body.get("usage") is not None \
        and not isinstance(body.get("usage"), dict)
    rec = {"side": side, "probe": probe, "validity": obs.get("validity"),
           "status": obs.get("status"), "latency_s": round(obs.get("latency_s", 0), 4),
           "attempts": obs.get("attempts", 1), "model_returned": _model_of(obs),
           "finish_reason": _finish_of(obs), "usage": _usage_of(obs),
           "usage_malformed": usage_malformed,
           "headers": obs.get("headers", []),
           "error": redact(obs.get("error")) if obs.get("error") else None}
    if extra:
        rec.update(extra)
    return rec


# --------------------------------------------------------------------------
# Probes
# --------------------------------------------------------------------------

def collect_fingerprint(target, reference, samples, seed, records,
                        eprocess=None, early_stop=True):
    """Interleaved seeded sampling; validity counted per side per prompt.

    When ``eprocess`` is given, valid labels are paired i-th target with
    i-th reference per prompt as they arrive and fed to the sequential
    test. Collection stops early only at the strong gate (wealth
    >= 10000, weighted JSD >= 0.12, at least 2 prompts above the 0.02
    effect floor, at least 30 pairs per prompt), so an early stop is a
    strongly-incompatible verdict with anytime alpha 0.0001, never a
    weaker verdict bought with fewer requests. Identical prompts and
    sampling parameters go to both sides (template invariant).
    """
    rng = random.Random(seed)
    tasks = []
    for kind, prompt in FINGERPRINT_PROMPTS.items():
        for _ in range(samples):
            tasks.append(("target", kind, prompt))
            if reference is not None:
                tasks.append(("reference", kind, prompt))
    rng.shuffle(tasks)
    labels = {side: {k: [] for k in FINGERPRINT_PROMPTS}
              for side in ("target", "reference")}
    counts = {side: {k: Counter() for k in FINGERPRINT_PROMPTS}
              for side in ("target", "reference")}
    clients = {"target": target, "reference": reference}
    pending = {side: {k: [] for k in FINGERPRINT_PROMPTS}
               for side in ("target", "reference")}
    for side, kind, prompt in tasks:
        c = counts[side][kind]
        seen = sum(c.values())
        if seen >= 20 and c.get("ok", 0) / seen < 0.5:
            c["circuit_breaker_skipped"] += 1
            continue
        obs = clients[side].ask(prompt, temperature=1.0, max_tokens=16)
        c[obs["validity"]] += 1
        label = None
        if obs["validity"] == "ok":
            label = normalize_answer(kind, content_of(obs))
            labels[side][kind].append(label)
        records.append(_obs_record(side, f"fingerprint:{kind}", obs,
                                   {"label": label}))
        if eprocess is not None and reference is not None and label is not None:
            pending[side][kind].append(label)
            while pending["target"][kind] and pending["reference"][kind]:
                eprocess.update(kind, pending["target"][kind].pop(0),
                                pending["reference"][kind].pop(0))
            if early_stop and eprocess.strong_gate_met():
                eprocess.stopped_early = True
                break
    return labels, counts


def fingerprint_analysis(labels, counts, samples, seed, permutations, bootstrap):
    per_prompt, pairs, coverage_ok, reasons = {}, [], True, []
    for kind in FINGERPRINT_PROMPTS:
        a, b = labels["target"][kind], labels["reference"][kind]
        ca, cb = counts["target"][kind], counts["reference"][kind]
        for side, lab, c in (("target", a, ca), ("reference", b, cb)):
            attempted = sum(v for k, v in c.items()
                            if k != "circuit_breaker_skipped")
            rate = len(lab) / attempted if attempted else 0.0
            if len(lab) < 30 or rate < 0.90:
                coverage_ok = False
                reasons.append(f"{kind}/{side}: {len(lab)} valid of {attempted} "
                               f"attempted ({rate:.0%}); need >=30 and >=90%")
        entry = {"n_valid_target": len(a), "n_valid_reference": len(b),
                 "validity_target": dict(ca), "validity_reference": dict(cb),
                 "dist_target": dict(Counter(a)), "dist_reference": dict(Counter(b)),
                 "k_observed": len(set(a) | set(b))}
        if a and b:
            perm = permutation_jsd(a, b, permutations=permutations,
                                   seed=seed + sum(kind.encode()))
            entry.update({"jsd": perm["jsd"], "p_value": perm["p_value"],
                          "null_median": perm["null_median"],
                          "null_q95": perm["null_q95"],
                          "bootstrap_ci95": bootstrap_jsd_ci(
                              a, b, draws=bootstrap, seed=seed + 7),
                          "aa_floor": aa_floor(a, b, seed=seed + 11)})
            entry["signal"] = bool(
                perm["p_value"] < 0.01 and perm["jsd"] > 0.02
                and entry["bootstrap_ci95"][0] > (entry["aa_floor"]["scaled_q95"] or 0))
            pairs.append((a, b))
        per_prompt[kind] = entry
    result = {"per_prompt": per_prompt, "coverage_ok": coverage_ok,
              "coverage_reasons": reasons}
    if pairs and len(pairs) == len(FINGERPRINT_PROMPTS):
        glob = stratified_permutation_jsd(pairs, permutations=permutations,
                                          seed=seed + 101)
        result["global"] = glob
        result["prompts_signalling"] = sum(
            1 for e in per_prompt.values() if e.get("signal"))
        result["signal"] = bool(glob["p_value"] < 0.01 and glob["jsd"] > 0.02
                                and result["prompts_signalling"] >= 2)
    return result


def probe_tokenizer_pair(target, reference, records):
    """Slope/intercept decomposition; None usage is inconclusive, not a match."""
    texts = []
    for motif, name in (("The quick brown fox jumps. ", "english"),
                        ("def f(x): return x*2+1  ", "code"),
                        ("héllo wörld ünïcode ✓ ", "unicode"),
                        ("你好世界这是一个测试", "cjk")):
        for reps in (1, 4, 16, 64):
            texts.append((f"{name}x{reps}", motif * reps))
    sides = {"target": target, "reference": reference}
    counts = {"target": {}, "reference": {}}
    for side, client in sides.items():
        if client is None:
            continue
        for name, text in texts:
            obs = client.ask(text, temperature=0, max_tokens=1)
            usage = _usage_of(obs) or {}
            pt = usage.get("prompt_tokens")
            counts[side][name] = pt if _is_number(pt) and pt >= 0 else None
            records.append(_obs_record(side, f"tokenizer:{name}", obs))
    result = {"counts": counts}
    pairs = [(counts["reference"][n], counts["target"][n]) for n, _ in texts
             if _is_number(counts["target"].get(n))
             and _is_number(counts["reference"].get(n))]
    if reference is None:
        result.update({"verdict": "descriptive only",
                       "reason": "no reference tokenizer counts"})
        return result
    if len(pairs) < 8:
        result.update({"verdict": "inconclusive",
                       "reason": "usage.prompt_tokens absent on one or both "
                                 "sides; absent usage is not a match",
                       "pairs_available": len(pairs)})
        return result
    xs = [p[0] for p in pairs]
    diffs = [p[1] - p[0] for p in pairs]
    mx, md = statistics.fmean(xs), statistics.fmean(diffs)
    denom = sum((x - mx) ** 2 for x in xs) or 1.0
    slope_diff = sum((x - mx) * (d - md) for x, d in zip(xs, diffs)) / denom
    intercept = md - slope_diff * mx
    result.update({"pairs_available": len(pairs), "intercept_tokens": intercept,
                   "slope_difference": slope_diff,
                   "mean_difference": md})
    if abs(slope_diff) > 0.02:
        result.update({"verdict": "suspect",
                       "reason": "token-count slope differs: different tokenizer "
                                 "or counting rule, not a constant injection"})
    elif intercept >= 8:
        result.update({"verdict": "suspect",
                       "reason": f"constant overhead of about {intercept:.0f} "
                                 "tokens vs reference (injected system prompt, "
                                 "template, or undisclosed overhead; legitimacy "
                                 "is the user's call)"})
    elif intercept <= -8:
        result.update({"verdict": "suspect",
                       "reason": f"target counts about {-intercept:.0f} fewer "
                                 "tokens than reference at same prompts"})
    else:
        result.update({"verdict": "compatible",
                       "reason": "slope and intercept compatible with reference"})
    return result


LT_BASE_PROMPTS = ["Say hello.", "The capital of France is",
                   "Water is made of hydrogen and", "def add(a, b): return"]


def collect_logprobs(target, reference, n, seed, records,
                     record_prefix="logprobs", top_logprobs=20):
    """LT lot. Formal violations are split by side: a reference-side
    violation makes LT unavailable and never condemns the target."""
    rng = random.Random(seed + 500)
    prompts = list(LT_BASE_PROMPTS)
    for _ in range(2):
        prompts.append("".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789")
                               for _ in range(12)))
    tasks = []
    for i, prompt in enumerate(prompts):
        for _ in range(n):
            tasks.append(("target", i, prompt))
            tasks.append(("reference", i, prompt))
    rng.shuffle(tasks)
    per_prompt = {f"lt{i}": {"target": [], "reference": []}
                  for i in range(len(prompts))}
    validity = Counter()
    violations = {"target": [], "reference": []}
    shapes = {"target": Counter(), "reference": Counter()}
    topk_sizes = {"target": [], "reference": []}
    clients = {"target": target, "reference": reference}
    for side, i, prompt in tasks:
        obs = clients[side].ask(prompt, temperature=1.0, max_tokens=1,
                                logprobs=True, top_logprobs=top_logprobs)
        top, _emitted, viol = parse_top_logprobs(obs.get("body") or {})
        shape = logprob_shape(obs.get("body") or {})
        if shape:
            shapes[side][shape] += 1
        if top:
            topk_sizes[side].append(len(top))
        validity[(side, obs["validity"], bool(top))] += 1
        if viol:
            violations[side].append({"side": side, "prompt": f"lt{i}",
                                     "violations": viol})
        if top and len(top) >= 2 and obs["validity"] in ("ok", "empty"):
            per_prompt[f"lt{i}"][side].append(top)
        records.append(_obs_record(side, f"{record_prefix}:lt{i}", obs,
                                   {"top_k": len(top) if top else 0,
                                    "logprob_shape": shape}))
    dominant = {}
    for side in ("target", "reference"):
        dominant[side] = shapes[side].most_common(1)[0][0] \
            if shapes[side] else None
    protocol = {
        "top_logprobs_requested": top_logprobs,
        "logprob_shapes": {side: dict(shapes[side])
                           for side in ("target", "reference")},
        "dominant_logprob_shape": dominant,
        "observed_topk_median": {
            side: (statistics.median(topk_sizes[side])
                   if topk_sizes[side] else None)
            for side in ("target", "reference")},
        "protocol_mismatch": bool(
            dominant["target"] and dominant["reference"]
            and dominant["target"] != dominant["reference"]),
    }
    if protocol["protocol_mismatch"]:
        protocol["mismatch_reasons"] = [
            f"logprob wire shape differs: target {dominant['target']} "
            f"vs reference {dominant['reference']}; the two sides did "
            "not run an identical protocol"]
    else:
        protocol["mismatch_reasons"] = []
    return per_prompt, prompts, validity, violations, protocol


def probe_context(client, claimed_context, sizes, seed, records, side="target"):
    """Needle recall judged in tokens, not words.

    A trial is judged against the claim only when the reported
    ``prompt_tokens`` is at or under the claim, or (usage absent) the
    size in words is at or under 90% of the claim. A silent recall
    failure inside the claim is replicated once with a fresh code
    before it can count as suspect: one stochastic miss is not a verdict.
    """
    rng = random.Random(seed + 900)
    filler_words = ("river stone market garden window copper velvet harbor "
                    "meadow cipher lantern orchard marble saddle timber").split()

    def trial(size, depth):
        code = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789")
                       for _ in range(8))
        words = [rng.choice(filler_words) for _ in range(size)]
        pos = int(depth * size)
        words.insert(pos, f"The code is {code}.")
        prompt = (" ".join(words)
                  + " What is the code? Answer with the code only.")
        obs = client.ask(prompt, temperature=0, max_tokens=8)
        usage = _usage_of(obs) or {}
        reported = usage.get("prompt_tokens")
        reported = reported if _is_number(reported) and reported >= 0 else None
        if obs["validity"] == "ok" and code in content_of(obs).lower():
            outcome = "recalled"
        elif obs["validity"] == "ok":
            outcome = "recall_failed_silent"
        elif obs["validity"] == "http_error":
            outcome = "rejected_http_error"
        else:
            outcome = obs["validity"]
        if claimed_context is None:
            judged = False
        elif reported is not None:
            judged = reported <= claimed_context
        else:
            judged = size <= 0.9 * claimed_context
        entry = {"size_words_approx": size, "depth": depth,
                 "outcome": outcome, "status": obs["status"],
                 "prompt_tokens_reported": reported,
                 "within_claimed": judged,
                 "judged_within_claim": judged,
                 "attempts": 1}
        return entry, obs

    results = []
    for size in sizes:
        for depth in (0.0, 0.5, 0.95):
            entry, obs = trial(size, depth)
            records.append(_obs_record(side, "context", obs,
                                       {"size": size, "depth": depth,
                                        "outcome": entry["outcome"]}))
            if entry["outcome"] == "recall_failed_silent" \
                    and entry["judged_within_claim"]:
                entry2, obs2 = trial(size, depth)
                records.append(_obs_record(
                    side, "context:replication", obs2,
                    {"size": size, "depth": depth,
                     "outcome": entry2["outcome"]}))
                entry["attempts"] = 2
                entry["replication_outcome"] = entry2["outcome"]
                if entry2["outcome"] == "recalled":
                    entry["outcome"] = "recalled"
                    entry["prompt_tokens_reported"] = \
                        entry2["prompt_tokens_reported"]
            results.append(entry)
    return results


def context_capability(context, claimed_context):
    """Capability verdict for the context probe alone.

    Returns (verdict, reasons). Suspect only for judged trials (tokens
    at/under claim, or words at/under 90% of claim without usage).
    When the largest tested size is under 90% of the claim, a clean
    result is capped at descriptive: the top of the claimed range was
    not tested, and the report must say so.
    """
    if not claimed_context:
        return "descriptive only", [
            "no claimed context supplied: context results descriptive only"]
    judged = [c for c in context if c.get("judged_within_claim")]
    suspect_bad = [c for c in judged
                   if c["outcome"] == "recall_failed_silent"
                   or (c["outcome"] == "rejected_http_error"
                       and c["status"] == 400)]
    if suspect_bad:
        return "suspect", [
            "context recall failed within claimed size (judged in "
            "reported prompt tokens, or words <=90% of claim when usage "
            "absent; silent failures replicated once): "
            + ", ".join(f"{c['size_words_approx']}w@{c['depth']}:"
                        f"{c['outcome']}" for c in suspect_bad[:6])]
    inconclusive_bad = [c for c in judged if c["outcome"] != "recalled"]
    if inconclusive_bad:
        return "inconclusive", [
            "context probe inconclusive (auth/server/transport/budget "
            "failure, not a capability finding): "
            + ", ".join(f"{c['outcome']}({c['status']})"
                        for c in inconclusive_bad[:4])]
    largest = max((c["size_words_approx"] for c in context), default=0)
    largest_reported = max(
        (c["prompt_tokens_reported"] for c in context
         if _is_number(c.get("prompt_tokens_reported"))), default=0)
    coverage = max(largest, largest_reported) / claimed_context
    if not judged:
        return "descriptive only", [
            "no context trial could be judged within the claim "
            "(reported prompt tokens above claim or usage absent above "
            "90% of claim in words); context not proven either way"]
    if coverage < 0.9:
        return "descriptive only", [
            f"context coverage incomplete: largest tested size "
            f"{largest} words / {largest_reported} reported tokens is "
            f"{coverage:.0%} of the claimed {claimed_context} tokens; "
            "the top of the claimed range was not tested, so context "
            "is descriptive only, not compatible"]
    return "compatible", [
        f"needle recalled at all judged sizes/depths; largest tested "
        f"{largest} words ({coverage:.0%} of claimed "
        f"{claimed_context} tokens)"]


# Long-generation clamp probe: request at most this many output tokens
# even when the claim is larger. A clamp below the probe size is still
# detected; a clean run then proves the cap only up to the probe size
# and is capped at descriptive, like incomplete context coverage.
OUTPUT_PROBE_CAP_TOKENS = 8192
OUTPUT_ENUMERATION_PROMPTS = (
    "Enumerate the integers starting at 1, one integer per line, no "
    "other text. Continue indefinitely until you are stopped.",
    "Enumerate the multiples of 3 starting at 3, one number per line, "
    "no other text. Continue indefinitely until you are stopped.",
)


def _output_trial_summary(obs, requested):
    """One enumeration trial reduced to clamp-relevant facts.

    ``observed_tokens`` is the reported completion_tokens when valid,
    else a regex token estimate of the content (labelled as such).
    Repetition is measured as the unique-line ratio: a degenerate loop
    is reported but never counts as clamp evidence on its own.
    """
    content = content_of(obs)
    usage = _usage_of(obs) or {}
    reported = usage.get("completion_tokens")
    reported = int(reported) if _is_number(reported) and reported >= 0 else None
    estimated = len(re.findall(r"\w+|[^\w\s]", content))
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    unique_ratio = (len(set(lines)) / len(lines)) if lines else None
    integers = []
    for ln in lines:
        m = re.fullmatch(r"\d+", ln)
        if m:
            integers.append(int(ln))
    return {
        "validity": obs.get("validity"), "status": obs.get("status"),
        "finish_reason": _finish_of(obs),
        "requested_max_tokens": requested,
        "completion_tokens_reported": reported,
        "content_tokens_estimated": estimated,
        "observed_tokens": reported if reported is not None else estimated,
        "observed_tokens_source": ("reported" if reported is not None
                                   else "estimated_from_content"),
        "content_chars": len(content),
        "lines": len(lines),
        "unique_line_ratio": unique_ratio,
        "integer_lines": len(integers),
        "last_integer": integers[-1] if integers else None,
        "degenerate_repetition": bool(
            len(lines) > 100 and unique_ratio is not None
            and unique_ratio < 0.02),
    }


def output_clamp_assessment(trials, claimed_output, requested):
    """Verdict for the enumeration clamp probe. Returns (verdict, reason).

    Rules, conservative by design:
    - finish_reason=length at (nearly) the requested max_tokens: the
      cap was honoured up to ``requested``; compatible only when
      ``requested`` reaches the claim, else descriptive coverage.
    - finish_reason=length far below the request, replicated on a
      second enumeration prompt: suspect
      clamp. One such trial alone is inconclusive, not an accusation.
    - finish_reason=stop far below the request is a naturally short
      answer and never suspect by itself; it becomes suspect only as a
      *silent* clamp when two trials stop mid-sequence at nearly
      identical token counts (within 2%, at least 512 tokens).
    - Degenerate repetition, refusals and transport failures are
      inconclusive or descriptive, never clamp evidence.
    """
    if not trials:
        return "inconclusive", "output clamp probe produced no trial"
    margin = max(32, int(0.10 * requested))
    usable = [t for t in trials
              if t["validity"] in ("ok", "empty")
              and not t["degenerate_repetition"]]
    if not usable:
        return "inconclusive", (
            "output clamp probe inconclusive: trials were "
            + ", ".join(f"{t['validity']}"
                        + (" (degenerate repetition)"
                           if t["degenerate_repetition"] else "")
                        for t in trials))
    reached = [t for t in usable
               if t["observed_tokens"] >= requested - max(8, requested // 50)]
    length_early = [t for t in usable
                    if t["finish_reason"] == "length"
                    and t["observed_tokens"] <= requested - margin]
    stop_early = [t for t in usable
                  if t["finish_reason"] == "stop"
                  and t["observed_tokens"] <= requested - margin
                  and t["integer_lines"] >= 50]
    if len(length_early) >= 2:
        stops = [t["observed_tokens"] for t in length_early]
        return "suspect", (
            f"output clamped below claim: enumeration stopped with "
            f"finish_reason=length at {stops} tokens on two prompts "
            f"despite max_tokens={requested} and claimed output "
            f"{claimed_output}")
    if len(stop_early) >= 2:
        a, b = (stop_early[0]["observed_tokens"],
                stop_early[1]["observed_tokens"])
        if min(a, b) >= 512 and abs(a - b) <= 0.02 * max(a, b):
            return "suspect", (
                f"output silently clamped below claim: enumeration "
                f"stopped mid-sequence with finish_reason=stop at "
                f"{a} and {b} tokens on two prompts despite "
                f"max_tokens={requested} and claimed output "
                f"{claimed_output}")
    if reached and not length_early:
        if requested >= claimed_output:
            return "compatible", (
                f"enumeration generated {reached[0]['observed_tokens']} "
                f"tokens up to the requested max_tokens={requested}, "
                f"reaching the claimed output {claimed_output}")
        return "descriptive only", (
            f"enumeration reached the probe size {requested} tokens "
            f"without clamping, but the claimed output "
            f"{claimed_output} is larger than the probe cap "
            f"{OUTPUT_PROBE_CAP_TOKENS}; the top of the claimed range "
            "was not tested")
    if length_early:
        return "inconclusive", (
            f"one enumeration stopped with finish_reason=length at "
            f"{length_early[0]['observed_tokens']} tokens despite "
            f"max_tokens={requested}, but it did not replicate; "
            "inconclusive, not a clamp finding")
    if stop_early or usable:
        stops = [t["observed_tokens"] for t in usable]
        return "descriptive only", (
            f"enumeration ended naturally (finish_reason=stop) at "
            f"{stops} tokens below max_tokens={requested}; a short "
            "answer is not clamp evidence, and the claimed output "
            f"{claimed_output} was not proven either way")
    return "inconclusive", "output clamp probe inconclusive"


def probe_limits(client, claimed_output, budget, records):
    """Output-limit probes, bounded by the claim and by worst-case cost.

    Two parts, never sent blind: (1) acceptance of max_tokens =
    claimed+1 on a one-word prompt (descriptive only either way);
    (2) a long enumeration generation at max_tokens =
    min(claimed, OUTPUT_PROBE_CAP_TOKENS), replicated once on a
    second prompt only when the first trial looks clamped. The
    enumeration can really generate up to the probe size, so its
    worst case is checked against the dollar cap before sending.
    """
    result = {"claimed_output": claimed_output}
    bad = client.ask("hi", temperature=2.5, max_tokens=1)
    result["bad_temperature_status"] = bad["status"]
    result["bad_temperature_error"] = redact(error_message_of(bad.get("body")))
    records.append(_obs_record("target", "limits:bad_temperature", bad))
    if claimed_output is None:
        result.update({"verdict": "descriptive only",
                       "reason": "no claimed output supplied; output "
                                 "probes disabled rather than sent blind"})
        return result
    probe_tokens = claimed_output + 1
    generation_tokens = min(int(claimed_output), OUTPUT_PROBE_CAP_TOKENS)
    worst = budget.worst_case_cost(16, probe_tokens) if budget else None
    worst_generation = (budget.worst_case_cost(128, generation_tokens)
                        if budget else None)
    if budget is not None and budget.max_cost_usd is not None and worst is None:
        result.update({"verdict": "inconclusive",
                       "reason": "cost cap set but output price unknown; "
                                 "worst case cannot be bounded, probe not sent"})
        return result
    if budget is not None and budget.max_cost_usd is not None \
            and budget.cost_reserved_usd + (worst or 0) \
            + (worst_generation or 0) > budget.max_cost_usd:
        result.update({"verdict": "inconclusive",
                       "reason": "worst-case cost of limit probes exceeds "
                                 "remaining budget; probe not sent",
                       "worst_case_usd": worst,
                       "worst_case_generation_usd": worst_generation})
        return result
    obs = client.ask("Say hi.", temperature=0, max_tokens=probe_tokens,
                     stop=["\n"])
    records.append(_obs_record("target", "limits:max_tokens", obs))
    result.update({"probe_max_tokens": probe_tokens, "status": obs["status"],
                   "validity": obs["validity"], "worst_case_usd": worst,
                   "error": redact(error_message_of(obs.get("body")))})
    if obs["validity"] == "http_error":
        acceptance = ("compatible",
                      "max_tokens above claimed output rejected")
    elif obs["validity"] == "ok":
        acceptance = ("descriptive only",
                      "max_tokens above claimed output accepted; "
                      "generous cap or clamp, not proof of fraud")
    else:
        acceptance = ("inconclusive",
                      f"limit acceptance probe outcome {obs['validity']}")
    result["acceptance_verdict"] = acceptance[0]
    result["acceptance_reason"] = acceptance[1]

    trials = []
    for i, prompt in enumerate(OUTPUT_ENUMERATION_PROMPTS):
        obs = client.ask(prompt, temperature=0,
                         max_tokens=generation_tokens)
        records.append(_obs_record(
            "target", f"limits:output_generation:{i + 1}", obs))
        trial = _output_trial_summary(obs, generation_tokens)
        trials.append(trial)
        # Replicate only on a clamp-looking first trial: length far
        # below the request, or a mid-sequence stop at >=512 tokens.
        margin = max(32, int(0.10 * generation_tokens))
        clamp_looking = (
            trial["validity"] in ("ok", "empty")
            and not trial["degenerate_repetition"]
            and trial["observed_tokens"] <= generation_tokens - margin
            and (trial["finish_reason"] == "length"
                 or (trial["finish_reason"] == "stop"
                     and trial["integer_lines"] >= 50
                     and trial["observed_tokens"] >= 512)))
        if not clamp_looking:
            break
    verdict, reason = output_clamp_assessment(
        trials, claimed_output, generation_tokens)
    result["output_generation"] = {
        "requested_max_tokens": generation_tokens,
        "probe_cap_tokens": OUTPUT_PROBE_CAP_TOKENS,
        "coverage_of_claim": generation_tokens / claimed_output,
        "trials": trials,
        "verdict": verdict,
        "reason": reason,
        "worst_case_usd": worst_generation,
    }
    if verdict == "suspect":
        result.update({"verdict": "suspect", "reason": reason})
    elif verdict == "compatible":
        result.update({"verdict": "compatible", "reason": reason})
    elif verdict == "inconclusive":
        result.update({"verdict": "inconclusive", "reason": reason})
    else:
        # Descriptive generation result: keep the acceptance outcome
        # visible, but neither proves nor disproves the claim.
        result.update({"verdict": "descriptive only",
                       "reason": reason + "; acceptance: " + acceptance[1]})
    return result


def probe_tools_json(client, records, trials=3):
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "weather",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}}]
    tool_ok = json_ok = tool_valid = json_valid = 0
    for _ in range(trials):
        obs = client.chat([{"role": "user", "content": "Weather in Paris?"}],
                          tools=tools,
                          tool_choice={"type": "function",
                                       "function": {"name": "get_weather"}},
                          temperature=0, max_tokens=64)
        records.append(_obs_record("target", "tools", obs))
        if obs["validity"] in ("ok", "empty"):
            tool_valid += 1
        try:
            calls = obs["body"]["choices"][0]["message"].get("tool_calls") or []
            fn = calls[0]["function"] if isinstance(calls, list) and calls else {}
            if not isinstance(fn, dict):
                fn = {}
            raw_args = fn.get("arguments")
            args = raw_args if isinstance(raw_args, dict) else json.loads(raw_args)
            if fn.get("name") == "get_weather" and isinstance(args, dict) \
                    and args.get("city") == "Paris":
                tool_ok += 1
        except (KeyError, IndexError, TypeError, AttributeError,
                json.JSONDecodeError):
            pass
        jr = client.ask('Reply with JSON only: {"ok": true}', temperature=0,
                        max_tokens=32, response_format={"type": "json_object"})
        records.append(_obs_record("target", "json", jr))
        if jr["validity"] in ("ok", "empty"):
            json_valid += 1
        try:
            if json.loads(content_of(jr)) == {"ok": True}:
                json_ok += 1
        except (json.JSONDecodeError, TypeError):
            pass
    return {"trials": trials, "tool_forced_valid": tool_ok,
            "json_exact_valid": json_ok, "tool_valid_trials": tool_valid,
            "json_valid_trials": json_valid}


def probe_cache(client, seed, records, side):
    # Different nonce per side even when called with the same seed, so
    # the reference probe cannot hit the target's prefix (or vice versa)
    # when both point at the same deployment.
    rng = random.Random(seed + 1300 + (0 if side == "target" else 1_000_003))
    nonce = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789")
                    for _ in range(10))
    words = [f"w{rng.randrange(10000)}" for _ in range(2600)]
    prefix = f"Cache probe {nonce}. " + " ".join(words)
    seq = []
    for label, prompt in (("cold", prefix + " Say hello."),
                          ("hot1", prefix + " Say hi."),
                          ("hot2", prefix + " Say hey."),
                          ("negative_control",
                           prefix.replace(nonce, nonce + "x") + " Say hello.")):
        obs = client.ask(prompt, temperature=0, max_tokens=4)
        usage = _usage_of(obs) or {}
        prompt_tokens = usage.get("prompt_tokens")
        if not _is_number(prompt_tokens) or prompt_tokens <= 0:
            prompt_tokens = None
        cached = cached_tokens_of(usage)
        seq.append({"step": label, "validity": obs["validity"],
                    "prompt_tokens": prompt_tokens, "cached_tokens": cached,
                    "hit_ratio": (cached / prompt_tokens)
                    if prompt_tokens else None})
        records.append(_obs_record(side, f"cache:{label}", obs))
    hot = [s["hit_ratio"] for s in seq if s["step"].startswith("hot")
           and s["hit_ratio"] is not None]
    return {"sequence": seq, "hot_hit_ratio_mean":
            statistics.fmean(hot) if hot else None,
            "prefix_words_approx": 2600}


def cache_billing_verdict(cache_target, cache_ref, discount_claimed):
    """Billing verdict from the cache sequences. Returns (verdict, reasons).

    A hit ratio >= 0.5 on the cold step or on the negative control
    (modified prefix) is forged-cache evidence and flags suspect
    regardless of any announced discount. Absence of cache flags only
    when a discount is claimed or a non-forged reference hits.
    """
    reasons = []
    def _ratio(cache, step):
        if not cache:
            return None
        for entry in cache.get("sequence", []):
            if entry.get("step") == step:
                return entry.get("hit_ratio")
        return None
    forged_target = [step for step in ("cold", "negative_control")
                     if (_ratio(cache_target, step) or 0) >= 0.5]
    if forged_target:
        reasons.append(
            "cache announced on a prefix never seen or modified ("
            + ", ".join(f"{step} hit ratio "
                        f"{_ratio(cache_target, step):.2f}"
                        for step in forged_target)
            + "); forged cache accounting")
        return "suspect", reasons
    forged_ref = [step for step in ("cold", "negative_control")
                  if (_ratio(cache_ref, step) or 0) >= 0.5]
    hot_t = cache_target.get("hot_hit_ratio_mean") if cache_target else None
    hot_r = cache_ref.get("hot_hit_ratio_mean") if cache_ref else None
    if forged_ref:
        reasons.append("reference cache accounting looks forged ("
                       + ", ".join(forged_ref)
                       + "); reference hit not used as evidence")
        hot_r = None
    if discount_claimed or (hot_r is not None and hot_r >= 0.5):
        if hot_t is None:
            reasons.append("cache hit ratio unmeasurable (usage absent)")
            return "inconclusive", reasons
        if hot_t < 0.5:
            reasons.append(
                f"repeated long prefix hit ratio {hot_t:.2f} despite "
                + ("announced cache discount" if discount_claimed
                   else f"reference hit ratio {hot_r:.2f}"))
            return "suspect", reasons
        reasons.append(f"cache hit ratio {hot_t:.2f} on repeated long prefix")
        return "compatible", reasons
    reasons.append("no cache discount claimed and reference does not "
                   "demonstrate cache: absence of cache is not flagged")
    return "descriptive only", reasons



def _reasoning_tokens_of(obs):
    usage = _usage_of(obs) or {}
    details = usage.get("completion_tokens_details")
    candidates = []
    if isinstance(details, dict):
        candidates.append(details.get("reasoning_tokens"))
    candidates.append(usage.get("reasoning_tokens"))
    for value in candidates:
        if _is_number(value) and value >= 0:
            return float(value)
    return None


def probe_reasoning(target, reference, n, seed, records):
    """Seeded procedural tasks, independently recomputed answers.

    Lot A execution of HoneyMeta/ccfingerprint (MIT, commit a8913cf)
    showed the value of a generator identifier that changes when the
    task set or scoring changes, plus median reasoning-token reporting
    beside accuracy. Reimplemented here: token medians are descriptive
    only and never change a verdict, because providers report them
    inconsistently. The task-set hash lets two saved reports prove
    they used the identical seeded problems before any comparison.
    """
    rng = random.Random(seed + 1700)
    problems = [(rng.randrange(11, 99), rng.randrange(3, 19),
                 rng.randrange(3, 19)) for _ in range(n)]
    task_set = hashlib.sha256(json.dumps(
        problems, separators=(",", ":")).encode()).hexdigest()
    scores = {"generator_id": REASONING_GENERATOR_ID,
              "generator_spec": REASONING_GENERATOR_SPEC,
              "task_set_sha256": task_set,
              "tasks": n,
              "token_medians_descriptive_only": True}
    for side, client in (("target", target), ("reference", reference)):
        correct = valid = 0
        reasoning_tokens = []
        completion_tokens = []
        for a, b, c in problems:
            obs = client.ask(f"Compute {a} + {b} * {c}. Answer only the number.",
                             temperature=0, max_tokens=16)
            records.append(_obs_record(side, "reasoning", obs))
            if obs["validity"] == "ok":
                valid += 1
                if content_of(obs).strip() == str(a + b * c):
                    correct += 1
                rt = _reasoning_tokens_of(obs)
                if rt is not None:
                    reasoning_tokens.append(rt)
                usage = _usage_of(obs) or {}
                ct = usage.get("completion_tokens")
                if _is_number(ct) and ct >= 0:
                    completion_tokens.append(float(ct))
        lo, hi = wilson_interval(correct, valid) if valid else (None, None)
        scores[side] = {
            "correct": correct, "valid": valid,
            "accuracy": correct / valid if valid else None,
            "accuracy_wilson_95": [lo, hi],
            "median_reasoning_tokens": (
                statistics.median(reasoning_tokens)
                if reasoning_tokens else None),
            "reasoning_tokens_reported": len(reasoning_tokens),
            "median_completion_tokens": (
                statistics.median(completion_tokens)
                if completion_tokens else None),
            "completion_tokens_reported": len(completion_tokens),
        }
    return scores


def probe_latency(records):
    lat = [r["latency_s"] for r in records
           if r["side"] == "target" and r["validity"] == "ok"]
    if not lat:
        return {"valid_responses": 0}
    lat.sort()
    def pct(q):
        return lat[min(len(lat) - 1, int(q * len(lat)))]
    return {"valid_responses": len(lat), "p50_s": pct(0.5), "p95_s": pct(0.95),
            "note": "descriptive only; latency carries no verdict weight"}


def usage_arithmetic(records):
    violations = []
    for r in records:
        if r.get("usage_malformed"):
            violations.append({"probe": r["probe"], "side": r["side"],
                               "issue": "usage is not an object"})
            continue
        u = r.get("usage")
        if not isinstance(u, dict):
            continue
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if key in u and u[key] is not None and (
                    not _is_number(u[key]) or u[key] < 0):
                violations.append(
                    {"probe": r["probe"], "side": r["side"],
                     "issue": f"{key} is not a finite non-negative number: "
                              f"{u[key]!r}"[:160]})
        cached_raw = _cached_tokens_raw(u)
        if cached_raw is not None and (not _is_number(cached_raw)
                                       or cached_raw < 0):
            violations.append(
                {"probe": r["probe"], "side": r["side"],
                 "issue": "cached_tokens is not a finite non-negative "
                          f"number: {cached_raw!r}"[:160]})
        p, c, t = u.get("prompt_tokens"), u.get("completion_tokens"), u.get("total_tokens")
        if all(_is_number(x) for x in (p, c, t)) and t != p + c:
            violations.append({"probe": r["probe"], "side": r["side"],
                               "issue": f"total_tokens {t} != prompt {p} + completion {c}"})
        cached = cached_tokens_of(u)
        if _is_number(p) and cached > p:
            violations.append({"probe": r["probe"], "side": r["side"],
                               "issue": f"cached_tokens {cached} > prompt_tokens {p}"})
    return violations


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

RECEIPT_BINDING_FIELDS = (
    "algorithm", "key_id", "public_key", "nonce", "challenge",
    "prompt_hash", "response_hash", "timestamp", "weights_manifest",
    "model",
)


def receipt_summary(receipt_body):
    """Descriptive receipt inspection; grants no evidence, ever.

    A receipt could only become evidence with a signature scheme and
    canonical payload defined by a protocol, a public key pinned
    out-of-band (not supplied by the endpoint being audited), and
    binding to this request: auditor nonce/challenge, prompt and
    response hashes, model/weights manifest, timestamp. None of that
    is verified here, and a symmetric MAC (the mock's HMAC) would
    prove nothing to a third party anyway, since every verifier
    holding the key can forge it. This summary only records which
    fields were present and which binding fields were missing, so a
    present-but-unverified receipt is never mistaken for proof.
    """
    if not isinstance(receipt_body, dict) or not receipt_body:
        return {"present": False, "verified": False,
                "fields_present": [],
                "binding_fields_missing": list(RECEIPT_BINDING_FIELDS),
                "note": "no receipt presented; provenance unproven, "
                        "which is not a failure"}
    fields = sorted(str(k) for k in receipt_body)
    signature = receipt_body.get("signature")
    return {
        "present": True,
        "verified": False,
        "fields_present": fields,
        "binding_fields_missing": [f for f in RECEIPT_BINDING_FIELDS
                                   if f not in receipt_body],
        "signature_present": isinstance(signature, str) and bool(signature),
        "signature_length": len(signature) if isinstance(signature, str)
        else None,
        "note": "unverified receipt grants no evidence: no protocol, "
                "pinned public key, canonical payload or nonce "
                "binding was checked; a symmetric MAC would not be "
                "third-party proof in any case",
    }


SEVERITY = {"compatible": 0, "descriptive only": 1, "inconclusive": 2,
            "suspect": 3, "strongly incompatible": 4}


def audit(target, reference=None, samples=100, prices=None, seed=20261220,
          context_sizes=None, claimed_context=None, claimed_output=None,
          expect_tools=False, expect_json=False, cache_discount_claimed=False,
          lt_samples=16, permutations=1999, bootstrap=500,
          max_requests=2000, max_cost_usd=None, replicate=True,
          reasoning_n=20, top_logprobs=20,
          sequential_early_stop=True) -> dict:
    if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
        raise ValueError("samples must be a positive integer")
    if not isinstance(lt_samples, int) or isinstance(lt_samples, bool) \
            or lt_samples < 0:
        raise ValueError("lt_samples must be a non-negative integer")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed <= 0:
        # Positive-seed rule: some providers refuse seed 0, and a clear
        # usage error beats an opaque API failure or a silent default.
        raise ValueError("seed must be a positive integer")
    if not isinstance(top_logprobs, int) or isinstance(top_logprobs, bool) \
            or not 2 <= top_logprobs <= 20:
        raise ValueError("top_logprobs must be an integer between 2 and 20 "
                         "(provider top-k ceiling; request only what the "
                         "provider can return)")
    for _name, _val in (("claimed_context", claimed_context),
                        ("claimed_output", claimed_output)):
        if _val is not None and (not _is_number(_val) or _val <= 0):
            raise ValueError(f"{_name} must be finite and positive")
    prices = prices or {}
    budget = Budget(max_requests=max_requests, max_cost_usd=max_cost_usd,
                    price_input=prices.get("input", 0.0),
                    price_cached=prices.get("cached", 0.0),
                    price_output=prices.get("output", 0.0))
    for client in (target, reference):
        if client is not None and getattr(client, "budget", None) is None:
            client.budget = budget
    records: list = []
    flags: list = []
    warnings: list = []
    if reference is not None and target.base_url == reference.base_url \
            and target.model == reference.model:
        warnings.append("target and reference have identical base URL and "
                        "model: compatibility would be trivial")

    eprocess = FingerprintEProcess() if reference is not None else None
    labels, counts = collect_fingerprint(
        target, reference, samples, seed, records, eprocess=eprocess,
        early_stop=sequential_early_stop)
    observed_counts = {
        kind: {side: dict(Counter(labels[side][kind]))
               for side in ("target", "reference")}
        for kind in FINGERPRINT_PROMPTS}
    eprocess_summary = eprocess.summary(observed_counts) \
        if eprocess is not None else {
            "available": False, "reason": "no reference"}
    fp = None
    mixed = {"available": False, "reason": "no reference"}
    if reference is not None:
        fp = fingerprint_analysis(labels, counts, samples, seed,
                                  permutations, bootstrap)
        # Quantification only: the lower bound never changes a verdict
        # on its own (the fingerprint/LT gates already decide), it
        # states how much of the target traffic is incompatible with
        # the reference distribution under a shared-mixture model.
        if min(len(v) for v in labels["target"].values()) >= 30 \
                and min(len(v) for v in labels["reference"].values()) >= 30:
            mixed = mixture_lower_bound(labels["target"],
                                        labels["reference"],
                                        seed=seed + 2100)
        else:
            mixed = {"available": False,
                     "reason": "fewer than 30 valid fingerprint labels "
                               "on a side/prompt; mixture bound not fitted"}

    tokenizer = probe_tokenizer_pair(target, reference, records)

    lt = {"available": False, "reason": "no reference"}
    lt_violations = {"target": [], "reference": []}
    protocol = {"top_logprobs_requested": top_logprobs,
                "logprob_shapes": {"target": {}, "reference": {}},
                "dominant_logprob_shape": {"target": None,
                                           "reference": None},
                "observed_topk_median": {"target": None, "reference": None},
                "protocol_mismatch": False, "mismatch_reasons": []}
    side_valid = {side: sum(len(v) for v in labels[side].values())
                  for side in labels}
    sides_alive = reference is not None and min(side_valid.values()) >= 30
    if reference is not None and not sides_alive:
        lt = {"available": False,
              "reason": "a side produced <30 valid fingerprint responses; "
                        "LT/reasoning/reference-cache skipped to save budget"}
    if sides_alive and lt_samples > 0:
        per_prompt, lt_prompts, lt_validity, lt_violations, protocol = \
            collect_logprobs(target, reference, lt_samples, seed, records,
                             top_logprobs=top_logprobs)
        lt = logprob_tracking(per_prompt, permutations=permutations,
                              seed=seed + 3, expected_n=lt_samples)
        lt["prompts"] = lt_prompts
        lt["validity_counts"] = {f"{s}/{v}/topk={t}": n
                                 for (s, v, t), n in sorted(lt_validity.items())}
        lt["formal_violations"] = (lt_violations["target"]
                                   + lt_violations["reference"])
        lt["formal_violations_target"] = lt_violations["target"]
        lt["formal_violations_reference"] = lt_violations["reference"]
        if lt_violations["reference"]:
            # A broken reference cannot condemn the target: LT is
            # unavailable, its S is kept only as a labelled diagnostic.
            lt["S_diagnostic_not_used"] = lt.pop("S", None)
            lt.pop("p_value", None)
            lt["available"] = False
            lt["level"] = None
            lt["reason"] = ("reference logprob formal violations "
                            f"({len(lt_violations['reference'])} rows); "
                            "LT unavailable, no verdict against the "
                            "target from a broken reference")
        if protocol["protocol_mismatch"]:
            # Different wire shapes: LT numbers are kept only as a
            # labelled diagnostic, and identity is capped below
            # compatible further down. A protocol mismatch must not
            # produce a match verdict.
            if "S" in lt:
                lt["S_diagnostic_not_used"] = lt.pop("S")
            lt.pop("p_value", None)
            lt["available"] = False
            lt["level"] = None
            lt["reason"] = ("protocol mismatch: "
                            + "; ".join(protocol["mismatch_reasons"])
                            + "; LT unavailable")
        lt["protocol"] = protocol

    if context_sizes is None:
        if claimed_context:
            context_sizes = sorted({max(100, claimed_context // 4),
                                    max(200, claimed_context // 2),
                                    int(claimed_context * 0.9)})
        else:
            context_sizes = [2000, 8000]
    context = probe_context(target, claimed_context, context_sizes, seed, records)
    limits = probe_limits(target, claimed_output, budget, records)
    tools_json = probe_tools_json(target, records)
    cache_target = probe_cache(target, seed, records, "target")
    cache_ref = probe_cache(reference, seed, records, "reference") \
        if sides_alive else None
    reasoning = probe_reasoning(target, reference, reasoning_n, seed, records) \
        if sides_alive and reasoning_n > 0 else None

    receipt_obs = target.ask("Say hello.", temperature=0, max_tokens=4)
    records.append(_obs_record("target", "receipt", receipt_obs))
    _rb = receipt_obs.get("body")
    receipt_body = _rb.get("receipt") if isinstance(_rb, dict) else None
    if not isinstance(receipt_body, dict):
        receipt_body = {}

    # ---- identity axis -------------------------------------------------
    model_mismatch = [r for r in records if r["side"] == "target"
                      and r["validity"] == "ok" and r["model_returned"]
                      and r["model_returned"] != target.model]
    identity = {"verdict": "inconclusive", "reasons": []}

    def formal_target_verdict():
        """Target formal logprob violations: suspect on the first lot,
        strongly incompatible only when a fresh LT lot replicates
        violations on at least 2 prompts. A single isolated violation
        never produces the strong level."""
        first = lt_violations["target"]
        if not first:
            return None
        info = {"first_lot_violations": len(first),
                "first_lot_prompts": sorted({v["prompt"] for v in first}),
                "replication_violations": None,
                "replication_prompts": []}
        if replicate and lt_samples > 0:
            _pp, _pr, _val, viol2, _proto2 = collect_logprobs(
                target, reference, lt_samples, seed + 4243, records,
                record_prefix="logprobs_replication",
                top_logprobs=top_logprobs)
            info["replication_violations"] = len(viol2["target"])
            info["replication_prompts"] = sorted(
                {v["prompt"] for v in viol2["target"]})
            lt["formal_violations_replication"] = viol2["target"]
        identity["formal_logprob_violations"] = info
        lt["formal_replication_info"] = info
        if len(info["replication_prompts"]) >= 2:
            return ("strongly incompatible",
                    "target logprob formal violations replicated on a "
                    f"fresh lot across {len(info['replication_prompts'])} "
                    "prompts (arithmetic impossibilities): "
                    + json.dumps(first[:3]))
        return ("suspect",
                "target logprob formal violations on the first lot "
                f"({len(first)} rows, prompts "
                f"{info['first_lot_prompts']}); strong level requires "
                "replication on a fresh lot across >=2 prompts: "
                + json.dumps(first[:3]))

    formal = formal_target_verdict() if reference is not None else None
    e_strong = bool(eprocess is not None and eprocess.strong_gate_met())
    e_suspect = bool(eprocess is not None and eprocess.suspect_gate_met())
    e_reason = None
    if eprocess is not None and (e_strong or e_suspect):
        e_reason = (
            f"sequential e-process peak wealth "
            f"{eprocess.peak_wealth:.3g} over {eprocess.pairs} pairs "
            f"(anytime alpha {1.0 / eprocess.peak_wealth:.3g} against "
            f"exact equality), paired weighted JSD "
            f"{eprocess.weighted_jsd():.3f}, "
            f"{eprocess.prompts_above_effect_floor()}/3 prompts above "
            "the 0.02 effect floor"
            + ("; fingerprint collection stopped early at the strong "
               "gate" if eprocess.stopped_early else ""))
    if reference is None:
        identity = {"verdict": "descriptive only",
                    "reasons": ["no reference endpoint: identity cannot be "
                                "compared, only described"]}
    elif e_strong:
        # Anytime alpha 0.0001 plus a large effect gate stands on its
        # own, including when early stopping left coverage short; the
        # coverage reasons are still reported, never hidden.
        identity = {"verdict": "strongly incompatible",
                    "reasons": [e_reason]}
        if formal is not None:
            identity["reasons"].append(formal[1])
        if not fp["coverage_ok"]:
            identity["reasons"].append(
                "fingerprint coverage gate also failed (reported, not "
                "used to weaken the e-process verdict): "
                + "; ".join(fp["coverage_reasons"]))
    elif not fp["coverage_ok"]:
        identity = {"verdict": "inconclusive",
                    "reasons": ["fingerprint coverage gate failed"] + fp["coverage_reasons"]}
        if e_suspect:
            identity["verdict"] = "suspect"
            identity["reasons"].append(e_reason)
        if formal is not None:
            # Formal arithmetic is self-contained: it stands even when
            # the fingerprint comparison is inconclusive.
            identity["verdict"] = formal[0]
            identity["reasons"].append(formal[1])
            identity["formal_logprob_violations"] = \
                lt.get("formal_replication_info")
    else:
        pvals = [fp["global"]["p_value"]]
        if lt.get("available"):
            pvals.append(lt["p_value"])
        adjusted = holm_adjust(pvals)
        fp_signal = bool(fp["signal"] and adjusted[0] <= 0.01)
        lt_level = lt.get("level") if lt.get("available") else None
        if lt_violations["target"]:
            lt_level = None  # S contaminated by formal violations
        identity["holm_adjusted_p"] = {"fingerprint": adjusted[0],
                                       "logprob_tracking": adjusted[1]
                                       if len(adjusted) > 1 else None}
        strong_candidate = bool(
            fp_signal and fp["global"]["jsd"] >= 0.12
            and (lt_level in ("suspect", "strong")
                 or fp["global"]["jsd"] >= 0.35))
        replicated = None
        if strong_candidate and replicate:
            labels2, counts2 = collect_fingerprint(
                target, reference, min(samples, 60), seed + 4242, records)
            fp2 = fingerprint_analysis(labels2, counts2, min(samples, 60),
                                       seed + 4242, permutations, bootstrap)
            replicated = bool(fp2.get("signal"))
            identity["replication"] = {
                "global_jsd": fp2.get("global", {}).get("jsd"),
                "p_value": fp2.get("global", {}).get("p_value"),
                "signal_replicated": replicated}
        if formal is not None and formal[0] == "strongly incompatible":
            identity["verdict"] = "strongly incompatible"
            identity["reasons"].append(formal[1])
        elif strong_candidate and replicated:
            identity["verdict"] = "strongly incompatible"
            identity["reasons"].append(
                f"fingerprint global JSD {fp['global']['jsd']:.3f} "
                f"(permutation p {fp['global']['p_value']:.4f}), replicated "
                "on a fresh lot")
        elif formal is not None or fp_signal or e_suspect \
                or lt_level in ("suspect", "strong") \
                or tokenizer["verdict"] == "suspect" or model_mismatch:
            identity["verdict"] = "suspect"
            if formal is not None:
                identity["reasons"].append(formal[1])
            if e_suspect:
                identity["reasons"].append(e_reason)
            if fp_signal:
                identity["reasons"].append(
                    f"fingerprint global JSD {fp['global']['jsd']:.3f}, "
                    f"p {fp['global']['p_value']:.4f}, "
                    f"{fp['prompts_signalling']}/3 prompts signalling")
            if lt_level in ("suspect", "strong"):
                identity["reasons"].append(
                    f"logprob tracking S {lt['S']:.3f} nats, p {lt['p_value']:.4f}, "
                    f"{lt['prompts_signalling']}/{lt['prompts_usable']} prompts")
            if tokenizer["verdict"] == "suspect":
                identity["reasons"].append(tokenizer["reason"])
            if model_mismatch:
                identity["reasons"].append(
                    f"returned model differs from requested on "
                    f"{len(model_mismatch)} responses (alias snapshots can "
                    "explain this; verify with provider)")
        elif lt_level == "watch":
            # Surveillance level only: not a suspect verdict on its own.
            identity["verdict"] = "compatible"
            identity["reasons"].append(
                f"logprob tracking watch level: S {lt['S']:.3f}, "
                f"p {lt['p_value']:.4f}; retest with fresh prompts "
                "before concluding")
        else:
            identity["verdict"] = "compatible"
            identity["reasons"].append(
                f"fingerprint global JSD {fp['global']['jsd']:.3f} within "
                f"permutation null (q95 {fp['global']['null_q95']:.3f}); "
                "compatible on these prompts at this power, not proof of "
                "identical weights")
        if tokenizer["verdict"] == "inconclusive":
            identity["reasons"].append("tokenizer: " + tokenizer["reason"])
        if not lt.get("available"):
            identity["reasons"].append(
                "logprob tracking unavailable: " + str(lt.get("reason")))

    if mixed.get("available") \
            and mixed["conservative_lower_bound"] > 0.05:
        identity["reasons"].append(
            "mixed-routing lower bound: at least "
            f"{mixed['incompatible_proportion_lower_bound']:.0%} of "
            "target fingerprint responses incompatible with the "
            f"reference distribution (95% interval "
            f"{mixed['lower_bound_ci95'][0]:.0%}-"
            f"{mixed['lower_bound_ci95'][1]:.0%}, permutation null q95 "
            f"{(mixed['null_q95_estimate'] or 0):.0%}); the true routed "
            "share can be larger, up to 100%, if the alternate is "
            "close to the reference")

    if protocol["protocol_mismatch"]:
        # A protocol mismatch prevents a compatible/match verdict; it
        # never creates suspect/strong evidence by itself.
        identity["protocol_mismatch"] = True
        identity["reasons"].append(
            "protocol mismatch: "
            + "; ".join(protocol["mismatch_reasons"])
            + "; identity capped below compatible")
        if identity["verdict"] == "compatible":
            identity["verdict"] = "inconclusive"

    # ---- capability axis ----------------------------------------------
    capability = {"verdict": "descriptive only", "reasons": []}
    cap_verdicts = []
    ctx_verdict, ctx_reasons = context_capability(context, claimed_context)
    capability["reasons"].extend(ctx_reasons)
    if claimed_context:
        cap_verdicts.append(ctx_verdict)
    if limits["verdict"] in ("compatible", "suspect", "inconclusive"):
        cap_verdicts.append(limits["verdict"])
        capability["reasons"].append("limits: " + limits["reason"])
    if expect_tools:
        if tools_json["tool_valid_trials"] < 2:
            cap_verdicts.append("inconclusive")
        else:
            ok = tools_json["tool_forced_valid"] >= 2
            cap_verdicts.append("compatible" if ok else "suspect")
        capability["reasons"].append(
            f"forced tool call valid {tools_json['tool_forced_valid']}/"
            f"{tools_json['trials']}")
    if expect_json:
        if tools_json["json_valid_trials"] < 2:
            cap_verdicts.append("inconclusive")
        else:
            ok = tools_json["json_exact_valid"] >= 2
            cap_verdicts.append("compatible" if ok else "suspect")
        capability["reasons"].append(
            f"exact JSON valid {tools_json['json_exact_valid']}/"
            f"{tools_json['trials']}")
    if reasoning and reasoning["target"]["accuracy"] is not None \
            and reasoning["reference"]["accuracy"] is not None:
        gap = reasoning["reference"]["accuracy"] - reasoning["target"]["accuracy"]
        capability["reasoning_accuracy_gap"] = gap
        if gap >= 0.25:
            cap_verdicts.append("suspect")
            capability["reasons"].append(
                f"procedural reasoning accuracy {gap:.0%} below reference "
                f"({reasoning['target']['correct']}/{reasoning['target']['valid']} "
                f"vs {reasoning['reference']['correct']}/"
                f"{reasoning['reference']['valid']})")
    if cap_verdicts:
        capability["verdict"] = max(cap_verdicts, key=lambda v: SEVERITY[v])

    # ---- billing / cache axis -----------------------------------------
    arith = usage_arithmetic(records)
    cache_verdict, cache_reasons = cache_billing_verdict(
        cache_target, cache_ref, cache_discount_claimed)
    billing = {"verdict": cache_verdict, "reasons": list(cache_reasons)}
    if arith:
        billing["verdict"] = max(billing["verdict"], "suspect",
                                 key=lambda v: SEVERITY[v])
        billing["reasons"].append(f"{len(arith)} usage arithmetic violations")
    if not budget.prices_known:
        billing["reasons"].append("prices not declared: cost unknown, "
                                  "billing verdict capped at descriptive/suspect")

    # ---- provenance axis ----------------------------------------------
    receipt = receipt_summary(receipt_body)
    provenance = {"verdict": "inconclusive",
                  "receipt_present": receipt["present"],
                  "receipt_verified": False,
                  "reasons": [
                      "receipt present but not cryptographically verified "
                      "(no protocol, pinned public key, canonical payload "
                      "or nonce binding checked; binding fields missing: "
                      + (", ".join(receipt["binding_fields_missing"])
                         or "none")
                      + "): no evidence value"
                      if receipt["present"] else
                      "no verifiable receipt: provenance unproven, "
                      "which is not a failure"]}

    # ---- reliability axis ---------------------------------------------
    target_records = [r for r in records if r["side"] == "target"]
    validity_counts = Counter(r["validity"] for r in target_records)
    total = sum(validity_counts.values()) or 1
    ok_rate = validity_counts.get("ok", 0) / total
    reliability = {"validity_counts": dict(validity_counts),
                   "ok_rate": ok_rate, "latency": probe_latency(records)}
    if ok_rate < 0.5:
        reliability["verdict"] = "inconclusive"
        reliability["reasons"] = [f"only {ok_rate:.0%} of target observations "
                                  "valid; endpoint or credentials failing"]
    elif ok_rate < 0.9:
        reliability["verdict"] = "suspect"
        reliability["reasons"] = [f"{ok_rate:.0%} valid observations"]
    else:
        reliability["verdict"] = "compatible"
        reliability["reasons"] = [f"{ok_rate:.0%} valid observations"]

    axes = {"identity": identity, "capability": capability,
            "billing_cache": billing, "provenance": provenance,
            "reliability": reliability}
    # Synthesis: worst conclusive axis; inconclusive identity blocks
    # "compatible" but does not mask a suspect/strong axis.
    conclusive = [a["verdict"] for name, a in axes.items()
                  if name != "provenance"
                  and a["verdict"] in ("compatible", "suspect",
                                       "strongly incompatible")]
    worst = max(conclusive, key=lambda v: SEVERITY[v]) if conclusive else None
    if worst in ("suspect", "strongly incompatible"):
        verdict = worst
    elif identity["verdict"] in ("inconclusive", "descriptive only"):
        verdict = "inconclusive"
    elif worst == "compatible":
        verdict = "compatible"
    else:
        verdict = "inconclusive"
    for name, axis in axes.items():
        for reason in axis["reasons"]:
            if axis["verdict"] in ("suspect", "strongly incompatible"):
                flags.append(f"{name}: {reason}")
    evidence = "black-box+logprobs" if lt.get("available") else "black-box"
    triage = None
    if verdict != "inconclusive":
        triage = {"compatible": 100, "suspect": 50,
                  "strongly incompatible": 0}[verdict]
    report = {
        "tool": "llm-audit-forge", "tool_version": __version__,
        "battery_version": BATTERY_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "target": {"base_url": target.base_url_redacted, "model": target.model},
        "reference": ({"base_url": reference.base_url_redacted,
                       "model": reference.model} if reference else None),
        "config": {"samples_per_prompt": samples, "lt_samples": lt_samples,
                   "permutations": permutations,
                   "claimed_context": claimed_context,
                   "claimed_output": claimed_output,
                   "expect_tools": expect_tools, "expect_json": expect_json,
                   "cache_discount_claimed": cache_discount_claimed,
                   "top_logprobs": top_logprobs,
                   "sequential_early_stop": sequential_early_stop},
        "warnings": warnings,
        "axes": axes,
        "verdict": verdict,
        "triage_index_secondary": triage,
        "triage_index_note": "uncalibrated sorting aid only; the per-axis "
                             "verdicts are the result. Null when inconclusive.",
        "evidence_level": evidence,
        "flags": flags,
        "budget": budget.summary(),
        "probes": {
            "fingerprint": fp,
            "fingerprint_distributions": {
                side: {k: dict(Counter(v)) for k, v in labels[side].items()}
                for side in labels},
            "tokenizer": tokenizer,
            "logprob_tracking": lt,
            "context": context,
            "limits": limits,
            "tools_json": tools_json,
            "cache_target": cache_target,
            "cache_reference": cache_ref,
            "reasoning": reasoning,
            "mixed_routing": mixed,
            "sequential_eprocess": eprocess_summary,
            "protocol": {
                "battery_version": BATTERY_VERSION,
                "fingerprint_prompts": dict(FINGERPRINT_PROMPTS),
                "fingerprint_prompt_hash": hashlib.sha256(json.dumps(
                    FINGERPRINT_PROMPTS, sort_keys=True).encode()
                ).hexdigest(),
                "sampling": {"fingerprint_temperature": 1.0,
                             "fingerprint_max_tokens": 16,
                             "lt_temperature": 1.0, "lt_max_tokens": 1},
                **protocol},
            "receipt": receipt,
            "usage_arithmetic_violations": arith,
        },
        "observations": records,
        "limits_statement": (
            "Black-box evidence cannot prove internal weight format, "
            "hardware, data retention, intention, or identity at 100%. "
            "Verdicts are compatibility with the reference / claimed spec "
            "on these prompts, at this sample size and date. Exact proof "
            "needs provider cooperation: verified signed receipts, TEE "
            "attestation, or exact referee replay with claimed open weights. "
            "No receipt protocol is verified here (no pinned public key, "
            "canonical payload or nonce binding exists to check against), "
            "and no referee replay is performed (it would need the claimed "
            "open weights, a deterministic runtime and a tolerance model "
            "for kernel nondeterminism). The mixed-routing figure is a "
            "lower bound on incompatible responses, not the routed share. "
            "The output-clamp probe tests generation only up to "
            f"{OUTPUT_PROBE_CAP_TOKENS} tokens. The sequential e-process "
            "is anytime-valid against exact equality of paired label "
            "distributions, not against benign drift; verdicts require "
            "its JSD effect gates, and a logprob protocol mismatch caps "
            "identity below compatible without creating suspect evidence "
            "by itself. A relay that recognises "
            "audit prompts can evade published probes; rotate seeds and "
            "prompts."),
    }
    # Final pass: strict-JSON sanitisation, then exact replacement of
    # the real target/reference keys anywhere a provider echoed them
    # (model field, headers, errors, usage). The CLI repeats the exact
    # replacement on the serialised JSON and Markdown before writing.
    report = sanitize_json_obj(report)
    report = redact_secrets_in_obj(
        report, [target.api_key,
                 reference.api_key if reference is not None else None])
    return report


def render_markdown(report: dict) -> str:
    lines = ["# LLM Audit Forge report", "",
             f"- Target: `{report['target']['base_url']}` model "
             f"`{report['target']['model']}`",
             f"- Verdict: **{report['verdict']}**",
             f"- Evidence level: `{report['evidence_level']}`",
             f"- Seed: {report['seed']}  Battery: {report['battery_version']}",
             "", "## Axes"]
    for name, axis in report["axes"].items():
        lines.append(f"- **{name}**: {axis['verdict']}")
        for reason in axis["reasons"]:
            lines.append(f"  - {reason}")
    eproc = (report.get("probes") or {}).get("sequential_eprocess") or {}
    if eproc.get("pairs") is not None:
        lines += ["", "## Sequential e-process", "",
                  f"- Peak wealth: {eproc.get('peak_wealth')} over "
                  f"{eproc.get('pairs')} pairs "
                  f"(alpha {eproc.get('alpha')}, threshold "
                  f"{eproc.get('threshold')}, stopped early: "
                  f"{eproc.get('stopped_early')})",
                  "- Recalculable from pair_sequence and parameters "
                  "in the JSON report."]
    lines += ["", "## Flags"]
    lines += [f"- {f}" for f in report["flags"]] or ["- none"]
    if report["warnings"]:
        lines += ["", "## Warnings"] + [f"- {w}" for w in report["warnings"]]
    lines += ["", "## Budget", "", "```json",
              json.dumps(report["budget"], indent=2), "```",
              "", "## Limits", "", report["limits_statement"], ""]
    return "\n".join(lines)
