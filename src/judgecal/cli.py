from __future__ import annotations

import argparse
import json
import sys

from .calibrate import calibration_report, load_records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="judgecal", description="Calibrate an LLM judge against human labels.")
    ap.add_argument("records", help="JSON list of pairwise records")
    ap.add_argument("--min-kappa", type=float, default=None, help="exit 1 if kappa is below this")
    args = ap.parse_args(argv)
    rep = calibration_report(load_records(args.records))
    json.dump(rep, sys.stdout, indent=2)
    print()
    if args.min_kappa is not None and rep["kappa"] < args.min_kappa:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
