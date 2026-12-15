"""Run the QEC paper-style benchmark sweep and export its results to CSV."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.qec_benchmark import NOISE_CHANNELS, run_configuration
from src.qec_codes import QEC_CODES, get_code

DEFAULT_PROBABILITIES = [0.001, 0.005, 0.01, 0.02, 0.05]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark repetition, five-qubit, Steane, and Shor QEC codes."
    )
    parser.add_argument("--shots", type=int, default=1024, help="Shots per logical-error point.")
    parser.add_argument(
        "--fidelity-shots",
        type=int,
        default=64,
        help="Shots per Bell-correlation measurement.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base simulator seed.")
    parser.add_argument(
        "--codes",
        nargs="+",
        choices=[code.key for code in QEC_CODES],
        help="Code variants to include (default: all five variants).",
    )
    parser.add_argument(
        "--noise",
        nargs="+",
        choices=NOISE_CHANNELS,
        help="Noise channels to include (default: all five channels).",
    )
    parser.add_argument(
        "--probabilities",
        nargs="+",
        type=float,
        help="Physical noise probabilities (default: .001 .005 .01 .02 .05).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "qec" / "benchmark.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run a quick smoke sweep: all codes, depolarizing p=.01, at most 64 shots.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.shots <= 0 or args.fidelity_shots <= 0:
        raise ValueError("--shots and --fidelity-shots must be positive.")
    if args.fast:
        codes = args.codes or [code.key for code in QEC_CODES]
        channels = args.noise or ["depolarizing"]
        probabilities = args.probabilities or [0.01]
        shots = min(args.shots, 64)
        fidelity_shots = min(args.fidelity_shots, 64)
    else:
        codes = args.codes or [code.key for code in QEC_CODES]
        channels = args.noise or list(NOISE_CHANNELS)
        probabilities = args.probabilities or DEFAULT_PROBABILITIES
        shots = args.shots
        fidelity_shots = args.fidelity_shots

    if any(not 0.0 <= probability <= 1.0 for probability in probabilities):
        raise ValueError("Every probability must be in [0, 1].")

    rows = []
    total = len(codes) * len(channels) * len(probabilities)
    for index, (code_key, channel, probability) in enumerate(
        (
            (code_key, channel, probability)
            for code_key in codes
            for channel in channels
            for probability in probabilities
        ),
        start=1,
    ):
        print(
            f"[{index}/{total}] {code_key} | {channel} | p={probability:g} | "
            f"shots={shots}",
            flush=True,
        )
        rows.append(
            run_configuration(
                code=get_code(code_key),
                channel=channel,
                probability=probability,
                shots=shots,
                fidelity_shots=fidelity_shots,
                seed=args.seed + index,
            )
        )

    results = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"\nSaved {len(results)} configurations to {args.output}")
    if not results.empty:
        summary = results.loc[
            results["noise"].eq("depolarizing"),
            ["code_name", "probability", "logical_error_rate", "bell_fidelity"],
        ]
        if not summary.empty:
            print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
