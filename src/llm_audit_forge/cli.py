"""Command line interface."""
from __future__ import annotations

import argparse
import json
import os
import sys

from .audit import Client, audit, render_markdown
from .mock import SCENARIOS, serve


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="llm-audit-forge",
                                     description="Bounded-evidence LLM endpoint audits")
    sub = parser.add_subparsers(dest="command", required=True)

    m = sub.add_parser("mock", help="run a local mock endpoint")
    m.add_argument("--scenario", choices=SCENARIOS, default="honest")
    m.add_argument("--host", default="127.0.0.1")
    m.add_argument("--port", type=int, default=8765)

    a = sub.add_parser("audit", help="audit an OpenAI-compatible endpoint")
    a.add_argument("--base-url", required=True)
    a.add_argument("--model", required=True)
    a.add_argument("--api-key-env", default=None,
                   help="environment variable holding the API key (never pass keys inline)")
    a.add_argument("--reference-base-url", default=None)
    a.add_argument("--reference-model", default=None)
    a.add_argument("--reference-api-key-env", default=None)
    a.add_argument("--samples", type=int, default=40)
    a.add_argument("--price-input", type=float, default=0.0, help="USD per 1M input tokens")
    a.add_argument("--price-cached", type=float, default=0.0)
    a.add_argument("--price-output", type=float, default=0.0)
    a.add_argument("--out", default=None, help="write JSON report here")
    a.add_argument("--markdown", default=None, help="write Markdown report here")

    args = parser.parse_args(argv)
    if args.command == "mock":
        server = serve(args.scenario, args.host, args.port)
        print(f"mock scenario={args.scenario} listening on http://{args.host}:{args.port}/v1",
              flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        return 0

    def key(env_name):
        return os.environ.get(env_name) if env_name else None

    target = Client(args.base_url, args.model, key(args.api_key_env))
    reference = None
    if args.reference_base_url:
        reference = Client(args.reference_base_url,
                           args.reference_model or args.model,
                           key(args.reference_api_key_env))
    report = audit(target, reference, samples=args.samples,
                   prices={"input": args.price_input, "cached": args.price_cached,
                           "output": args.price_output})
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as fh:
            fh.write(render_markdown(report))
    print(json.dumps({"verdict": report["verdict"], "score": report["score"],
                      "evidence_level": report["evidence_level"],
                      "flags": report["flags"]}, indent=2, ensure_ascii=False))
    return 0 if report["verdict"] == "compatible" else 2


if __name__ == "__main__":
    sys.exit(main())
