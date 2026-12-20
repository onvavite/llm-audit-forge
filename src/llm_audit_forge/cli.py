"""Command line interface.

Exit codes: 0 compatible, 2 suspect, 3 strongly incompatible,
4 inconclusive, 64 usage error.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import math
import os
import sys
import tempfile
import urllib.parse

from .audit import (OUTPUT_PROBE_CAP_TOKENS, Client, audit, redact,
                    render_markdown, validate_base_url)
from .mock import SCENARIOS, serve

EXIT_CODES = {"compatible": 0, "suspect": 2, "strongly incompatible": 3,
              "inconclusive": 4}
USAGE = 64


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        raise SystemExit(USAGE)


def _write_atomic(path, text, force):
    if os.path.islink(path):
        raise ValueError(f"refusing to follow symlink for output: {path}")
    if os.path.exists(path) and not force:
        raise ValueError(f"output exists (pass --force to overwrite): {path}")
    directory = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=".laf-", suffix=".tmp")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _validate_output_path(path, force):
    """Preflight one output path BEFORE any audit call is spent."""
    if os.path.islink(path):
        raise ValueError(f"refusing to follow symlink for output: {path}")
    if os.path.isdir(path):
        raise ValueError(f"output path is a directory: {path}")
    if os.path.exists(path) and not force:
        raise ValueError(f"output exists (pass --force to overwrite): {path}")
    directory = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(directory):
        raise ValueError(f"output directory does not exist: {directory}")
    if not os.access(directory, os.W_OK):
        raise ValueError(f"output directory is not writable: {directory}")


def _preflight_outputs(out, markdown, force):
    if out and markdown and os.path.abspath(out) == os.path.abspath(markdown):
        raise ValueError("--out and --markdown must be distinct paths")
    if out and markdown and os.path.exists(out) and os.path.exists(markdown) \
            and os.path.samefile(out, markdown):
        raise ValueError("--out and --markdown must be distinct paths")
    if out:
        _validate_output_path(out, force)
    if markdown:
        _validate_output_path(markdown, force)


def _key(env_name):
    """Key from the *named* environment variable only.

    There is deliberately no fallback to OPENAI_API_KEY or any generic
    variable: an unnamed key must never be sent to a supplied base URL.
    """
    if not env_name:
        return None
    value = os.environ.get(env_name)
    if not value:
        raise ValueError(f"environment variable {env_name} is missing or empty; "
                         "refusing to audit without the named key")
    return value


# Generic provider key variables and the only hosts they may be sent to
# without an explicit override. Naming one of these for a third-party
# base URL is exactly the silent-fallback accident, made explicit.
_GENERIC_KEY_HOSTS = {
    "OPENAI_API_KEY": {"api.openai.com"},
    "ANTHROPIC_API_KEY": {"api.anthropic.com"},
    "OPENROUTER_API_KEY": {"openrouter.ai"},
    "GEMINI_API_KEY": {"generativelanguage.googleapis.com"},
    "GOOGLE_API_KEY": {"generativelanguage.googleapis.com"},
    "NVIDIA_API_KEY": {"integrate.api.nvidia.com"},
    "HF_TOKEN": {"huggingface.co"},
    "API_KEY": set(),
    "FP_API_KEY": set(),
    "LLM_FINGERPRINT_API_KEY": set(),
}


def _check_generic_key_env(env_name, base_url, allow_generic):
    if not env_name or allow_generic:
        return
    hosts = _GENERIC_KEY_HOSTS.get(env_name)
    if hosts is None:
        return
    host = urllib.parse.urlsplit(base_url).hostname or ""
    loopback = host == "localhost"
    if not loopback:
        try:
            loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
    if loopback or host in hosts:
        return
    raise ValueError(
        f"refusing to send generic key variable {env_name} to "
        f"non-matching host {host}; name a dedicated variable for this "
        "endpoint, or pass --allow-generic-key-env if this is intended")


def main(argv=None) -> int:
    parser = _Parser(prog="llm-audit-forge",
                     description="Bounded-evidence LLM endpoint audits")
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("mock", help="run a local mock endpoint (loopback only)")
    m.add_argument("--scenario", choices=SCENARIOS, default="honest")
    m.add_argument("--host", default="127.0.0.1")
    m.add_argument("--port", type=int, default=8765)
    m.add_argument("--seed", type=int, default=None)
    m.add_argument("--jitter", type=float, default=None)
    m.add_argument("--mixed-rate", type=float, default=0.25,
                   help="mixed-routing scenario: substitution share 0-1")
    m.add_argument("--debug-headers", action="store_true",
                   help="leak scenario in a header (never for detection tests)")

    a = sub.add_parser("audit", help="audit an OpenAI-compatible endpoint")
    a.add_argument("--base-url", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--api-key-env", default=None,
                   help="environment variable holding the API key (never inline)")
    a.add_argument("--reference-base-url", default=None)
    a.add_argument("--reference-model", default=None)
    a.add_argument("--reference-api-key-env", default=None)
    # Literal keys are accepted by the parser only so they can be
    # refused with a clear usage error (never echoed): shell history
    # and process lists leak them.
    a.add_argument("--api-key", default=None, help=argparse.SUPPRESS)
    a.add_argument("--reference-api-key", default=None,
                   help=argparse.SUPPRESS)
    a.add_argument("--allow-generic-key-env", action="store_true",
                   help="allow a generic key variable (OPENAI_API_KEY "
                        "etc.) to be sent to a non-matching host")
    a.add_argument("--samples", type=int, default=100,
                   help="fingerprint samples per prompt per side (10-2000; "
                        "identity needs >=30 valid)")
    a.add_argument("--lt-samples", type=int, default=16)
    a.add_argument("--top-logprobs", type=int, default=20,
                   help="requested top-k per LT row, 2-20; set it to the "
                        "provider ceiling instead of asking for 20 and "
                        "misreading a cap as degraded logprobs")
    a.add_argument("--no-early-stop", action="store_true",
                   help="disable sequential e-process early stopping of "
                        "fingerprint collection at the strong gate")
    a.add_argument("--seed", type=int, default=20261220)
    a.add_argument("--price-input", type=float, default=0.0,
                   help="USD per 1M input tokens; 0 = unknown")
    a.add_argument("--price-cached", type=float, default=0.0)
    a.add_argument("--price-output", type=float, default=0.0)
    a.add_argument("--max-requests", type=int, default=2000)
    a.add_argument("--max-cost-usd", type=float, default=None)
    a.add_argument("--claimed-context", type=int, default=None,
                   help="claimed context in tokens; capability judged vs this")
    a.add_argument("--claimed-output", type=int, default=None)
    a.add_argument("--expect-tools", action="store_true")
    a.add_argument("--expect-json", action="store_true")
    a.add_argument("--cache-discount-claimed", action="store_true")
    a.add_argument("--allow-http", action="store_true",
                   help="accept cleartext http to non-loopback (key in clear)")
    a.add_argument("--timeout", type=float, default=30.0)
    a.add_argument("--dry-run", action="store_true",
                   help="print plan and worst-case cost, make no calls")
    a.add_argument("--force", action="store_true",
                   help="overwrite existing report files")
    a.add_argument("--out", default=None, help="write JSON report here")
    a.add_argument("--markdown", default=None, help="write Markdown report here")

    args = parser.parse_args(argv)

    if args.command == "mock":
        host = args.host
        loopback = host == "localhost"
        if not loopback:
            try:
                loopback = ipaddress.ip_address(host).is_loopback
            except ValueError:
                loopback = False
        if not loopback:
            print("mock refuses non-loopback bind", file=sys.stderr)
            return USAGE
        if args.seed is not None and args.seed < 0:
            print("usage error: --seed must be non-negative",
                  file=sys.stderr)
            return USAGE
        if not 0 <= args.port <= 65535:
            print("usage error: --port out of range", file=sys.stderr)
            return USAGE
        if args.jitter is not None and (not math.isfinite(args.jitter)
                                        or args.jitter < 0):
            print("usage error: --jitter must be finite and non-negative",
                  file=sys.stderr)
            return USAGE
        if not math.isfinite(args.mixed_rate) \
                or not 0.0 <= args.mixed_rate <= 1.0:
            print("usage error: --mixed-rate must be between 0 and 1",
                  file=sys.stderr)
            return USAGE
        server = serve(args.scenario, host, args.port, seed=args.seed,
                       jitter=args.jitter, debug=args.debug_headers,
                       mixed_rate=args.mixed_rate)
        print(f"mock scenario={args.scenario} seed={args.seed} listening on "
              f"http://{host}:{args.port}/v1", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        return 0

    try:
        if args.api_key is not None or args.reference_api_key is not None:
            raise ValueError(
                "literal API keys on the command line are refused "
                "(shell history and process lists leak them); use "
                "--api-key-env / --reference-api-key-env naming an "
                "environment variable")
        if args.seed <= 0:
            raise ValueError("--seed must be a positive integer")
        if not 2 <= args.top_logprobs <= 20:
            raise ValueError("--top-logprobs must be between 2 and 20")
        if not 10 <= args.samples <= 2000:
            raise ValueError("--samples must be between 10 and 2000")
        if not 0 <= args.lt_samples <= 200:
            raise ValueError("--lt-samples must be between 0 and 200")
        if args.max_requests <= 0:
            raise ValueError("--max-requests must be positive")
        for name in ("price_input", "price_cached", "price_output"):
            v = getattr(args, name)
            if not math.isfinite(v) or v < 0:
                raise ValueError(
                    f"--{name.replace('_', '-')} must be finite and "
                    "non-negative")
        if args.max_cost_usd is not None:
            if not math.isfinite(args.max_cost_usd) or args.max_cost_usd < 0:
                raise ValueError("--max-cost-usd must be finite and "
                                 "non-negative")
            if args.price_input <= 0 or args.price_output <= 0:
                raise ValueError("--max-cost-usd requires strictly "
                                 "positive --price-input and "
                                 "--price-output; without both prices the "
                                 "cap would bound nothing")
        for name in ("claimed_context", "claimed_output"):
            v = getattr(args, name)
            if v is not None and v <= 0:
                raise ValueError(f"--{name.replace('_', '-')} must be positive")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("--timeout must be finite and positive")
        validate_base_url(args.base_url, allow_http=args.allow_http)
        if args.reference_base_url:
            validate_base_url(args.reference_base_url, allow_http=args.allow_http)
        _check_generic_key_env(args.api_key_env, args.base_url,
                               args.allow_generic_key_env)
        if args.reference_base_url:
            _check_generic_key_env(args.reference_api_key_env,
                                   args.reference_base_url,
                                   args.allow_generic_key_env)
        target_key = _key(args.api_key_env)
        reference_key = _key(args.reference_api_key_env)
        for _k in (target_key, reference_key):
            if _k and ("\r" in _k or "\n" in _k):
                raise ValueError("api key contains CR/LF; refusing to use it")
        # Output preflight before spending a single (possibly billed)
        # request: an existing --out without --force must not be
        # discovered after the audit has run.
        _preflight_outputs(args.out, args.markdown, args.force)
    except ValueError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return USAGE

    sides = 2 if args.reference_base_url else 1
    # Exact base plan (both sides when a reference is given):
    # fingerprint 3 prompts, tokenizer 16 texts/side, LT 6 prompts,
    # context 3 depths x sizes, limits, tools/JSON, cache, reasoning,
    # receipt. Replication reserves are reported separately, never
    # silently omitted from the plan.
    ctx_sizes = (sorted({max(100, args.claimed_context // 4),
                         max(200, args.claimed_context // 2),
                         int(args.claimed_context * 0.9)})
                 if args.claimed_context else [2000, 8000])
    planned = (3 * args.samples * sides
               + 16 * sides
               + (6 * args.lt_samples * 2 if sides == 2 else 0)
               + 3 * len(ctx_sizes)
               + 1 + (2 if args.claimed_output else 0)
               + 6
               + 4 * sides
               + (40 if sides == 2 else 0)
               + 1)
    replication_reserve = (3 * min(args.samples, 60) * 2
                           if sides == 2 else 0)
    lt_formal_reserve = (6 * args.lt_samples * 2 if sides == 2 else 0)
    output_clamp_reserve = 1 if args.claimed_output else 0
    if args.dry_run:
        worst = None
        if args.price_input > 0 and args.price_output > 0:
            # Reserved worst case, same model as the budget: short
            # probes ~256 prompt chars + 1024 template margin each,
            # context prompts ~7 chars per filler word, cache prefix
            # ~18k chars per step. Includes replication reserves.
            total_reqs = (planned + replication_reserve
                          + lt_formal_reserve + output_clamp_reserve)
            ctx_chars = 3 * sum(ctx_sizes) * 7
            cache_chars = 4 * sides * 18_000
            input_tokens = (total_reqs * (256 + 1024)
                            + ctx_chars + cache_chars)
            worst = (input_tokens * args.price_input
                     + total_reqs * 16 * args.price_output) / 1_000_000
            if args.claimed_output:
                # Acceptance probe (claimed+1) plus enumeration
                # generation up to the probe cap, plus its possible
                # replication at the same size.
                worst += (args.claimed_output
                          + 2 * min(args.claimed_output,
                                    OUTPUT_PROBE_CAP_TOKENS)) \
                    * args.price_output / 1_000_000
        print(json.dumps({
            "dry_run": True,
            "planned_requests": planned,
            "replication_reserve_requests": replication_reserve,
            "lt_formal_replication_reserve_requests": lt_formal_reserve,
            "output_clamp_replication_reserve_requests":
                output_clamp_reserve,
            "planned_requests_max_with_replication":
                planned + replication_reserve + lt_formal_reserve
                + output_clamp_reserve,
            "context_sizes_words": ctx_sizes,
            "top_logprobs": args.top_logprobs,
            "sequential_early_stop": not args.no_early_stop,
            "early_stop_note": ("fingerprint collection may stop early "
                                "at the e-process strong gate (wealth "
                                ">=10000, JSD >=0.12, >=30 pairs/prompt); "
                                "planned_requests is the maximum"
                                if not args.no_early_stop else None),
            "max_requests": args.max_requests,
            "max_cost_usd": args.max_cost_usd,
            "worst_case_reserved_cost_usd_approx": worst,
            "cost_note": ("prices unknown (need input and output): cost "
                          "cannot be estimated"
                          if worst is None else
                          "reserved worst case from declared prices, "
                          "replication reserves and limit probe included; "
                          "actual billed cost is normally far lower"),
            "identity_possible": bool(args.reference_base_url),
            "warning": (None if args.reference_base_url else
                        "no reference: identity will be descriptive only, "
                        "exit code 4")}, indent=2))
        return 0

    try:
        target = Client(args.base_url, args.model, target_key,
                        timeout=args.timeout, allow_http=args.allow_http)
        reference = None
        if args.reference_base_url:
            reference = Client(args.reference_base_url,
                               args.reference_model or args.model,
                               reference_key, timeout=args.timeout,
                               allow_http=args.allow_http)
            if target.base_url == reference.base_url \
                    and target.model == reference.model:
                print("warning: target and reference identical; "
                      "compatibility would be trivial", file=sys.stderr)
    except ValueError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return USAGE
    try:
        report = audit(target, reference, samples=args.samples,
                       seed=args.seed,
                       prices={"input": args.price_input,
                               "cached": args.price_cached,
                               "output": args.price_output},
                       claimed_context=args.claimed_context,
                       claimed_output=args.claimed_output,
                       expect_tools=args.expect_tools,
                       expect_json=args.expect_json,
                       cache_discount_claimed=args.cache_discount_claimed,
                       lt_samples=args.lt_samples,
                       top_logprobs=args.top_logprobs,
                       sequential_early_stop=not args.no_early_stop,
                       max_requests=args.max_requests,
                       max_cost_usd=args.max_cost_usd)
    finally:
        target.close()
        if reference is not None:
            reference.close()
    # Final redaction pass on the serialised reports: exact replacement
    # of the real keys, in case a provider echoed one anywhere.
    secrets = [target_key, reference_key]
    try:
        if args.out:
            _write_atomic(args.out, redact(
                json.dumps(report, indent=2, ensure_ascii=False,
                           allow_nan=False),
                secrets=secrets, limit=None), args.force)
        if args.markdown:
            _write_atomic(args.markdown, redact(
                render_markdown(report), secrets=secrets, limit=None),
                args.force)
    except (ValueError, OSError) as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return USAGE
    print(redact(json.dumps({"verdict": report["verdict"],
                             "axes": {k: v["verdict"]
                                      for k, v in report["axes"].items()},
                             "evidence_level": report["evidence_level"],
                             "flags": report["flags"],
                             "budget": report["budget"]},
                            indent=2, ensure_ascii=False),
                 secrets=secrets, limit=None))
    return EXIT_CODES[report["verdict"]]

if __name__ == "__main__":
    sys.exit(main())
