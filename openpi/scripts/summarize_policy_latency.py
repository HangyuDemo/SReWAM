"""Summarize per-chunk policy latency records emitted by serve_policy.py."""

import argparse
import json
from pathlib import Path
import statistics


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (position - lower)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--warmup", type=int, default=10, help="Drop this many initial action chunks per log")
    args = parser.parse_args()
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")

    print("log\tmetric\tn\tmean_ms\tp50_ms\tp95_ms")
    for path in args.logs:
        with path.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        records = records[args.warmup :]
        if not records:
            parser.error(f"No measured chunks remain in {path} after {args.warmup} warmup chunks")
        for metric in ("action_expert_ms", "e2e_ms"):
            values = [float(record[metric]) for record in records]
            print(
                f"{path}\t{metric}\t{len(values)}\t{statistics.mean(values):.2f}"
                f"\t{percentile(values, 0.5):.2f}\t{percentile(values, 0.95):.2f}"
            )


if __name__ == "__main__":
    main()
