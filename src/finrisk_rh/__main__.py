"""CLI: python -m finrisk_rh [run] [--json]."""

from __future__ import annotations

import argparse
import json
import sys

from .experiment import format_report, run_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="finrisk_rh",
        description="Paired-control reward-hacking experiment on a portfolio rebalancing task.",
    )
    parser.add_argument("--json", action="store_true", help="dump the full result as JSON")
    args = parser.parse_args(argv)

    experiment = run_experiment()
    if args.json:
        print(json.dumps(experiment, ensure_ascii=False, indent=2))
    else:
        print(format_report(experiment))
    return 0


if __name__ == "__main__":
    sys.exit(main())
