from __future__ import annotations

import argparse
from pathlib import Path

from .core import (
    analyze_windows,
    bootstrap_windows,
    build_windows,
    load_residue_pairs,
    plot_totals,
    read_reference,
    write_csv,
    write_metadata,
)


def _range(value: str) -> tuple[float, float]:
    try:
        start, end = value.split(":", maxsplit=1)
        return float(start), float(end)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ranges must use START:END, for example 20:40") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recalculate cumulative-window AlaIE scores from paired WT/ALA E_int CSV files."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing *_WT/ALA_Eint_deltaE.csv")
    parser.add_argument("--total-ns", type=float, required=True, help="Physical duration represented by all input rows")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--windows",
        type=float,
        nargs="+",
        default=None,
        metavar="NS",
        help="Cumulative 0-NS windows (default: 20 40 60 80 100)",
    )
    group.add_argument(
        "--ranges",
        type=_range,
        nargs="+",
        metavar="START:END",
        help="Arbitrary windows, for example 0:20 20:40 40:60",
    )
    parser.add_argument("--temperature", type=float, default=300.0, help="Temperature in K (default: 300)")
    parser.add_argument("--bootstrap", type=int, default=0, metavar="N", help="Moving-block bootstrap replicates (default: 0, disabled)")
    parser.add_argument("--block-ns", type=float, default=5.0, help="Bootstrap block length in ns (default: 5)")
    parser.add_argument("--confidence", type=float, default=0.95, help="Bootstrap confidence level (default: 0.95)")
    parser.add_argument("--seed", type=int, default=2026, help="Bootstrap random seed (default: 2026)")
    parser.add_argument("--output-dir", type=Path, default=Path("convergence_results"))
    parser.add_argument("--title", default="AlaIE sampling-length convergence")
    parser.add_argument("--reference", type=Path, help="Optional existing AlaIE CSV used to validate the full window")
    parser.add_argument("--no-plot", action="store_true", help="Do not generate PNG/PDF plots")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    pairs = load_residue_pairs(args.input_dir)
    frame_count = int(pairs[0].wt.frames.size)
    if args.ranges:
        ranges = args.ranges
    else:
        ends = args.windows if args.windows is not None else [20, 40, 60, 80, 100]
        ranges = [(0.0, end) for end in ends]
    windows = build_windows(args.total_ns, frame_count, ranges)
    residue_rows, total_rows = analyze_windows(pairs, windows, args.temperature)
    uncertainty = None
    if args.bootstrap:
        interval_rows = bootstrap_windows(
            pairs,
            windows,
            args.temperature,
            args.total_ns,
            args.bootstrap,
            args.block_ns,
            args.confidence,
            args.seed,
        )
        for total_row, interval_row in zip(total_rows, interval_rows):
            total_row.update(interval_row)
        uncertainty = {
            "method": "synchronized moving-block bootstrap",
            "replicates": args.bootstrap,
            "block_ns": args.block_ns,
            "confidence": args.confidence,
            "seed": args.seed,
            "note": "The same sampled time indices are used for all residues and both WT/ALA states.",
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "residue_window_values.csv", residue_rows)
    write_csv(args.output_dir / "window_totals.csv", total_rows)
    write_metadata(
        args.output_dir / "run_metadata.json",
        args.input_dir,
        pairs,
        windows,
        args.total_ns,
        args.temperature,
        uncertainty,
    )
    if not args.no_plot:
        plot_totals(args.output_dir / "alaie_convergence.png", total_rows, args.title)

    print("window\tframes\ttotal_AlaIE_kcal_mol\tconfidence_interval")
    for row in total_rows:
        interval = ""
        if "ci_lower_kcal_mol" in row:
            interval = f"[{float(row['ci_lower_kcal_mol']):.6f}, {float(row['ci_upper_kcal_mol']):.6f}]"
        print(f"{row['window']}\t{row['n_frames']}\t{float(row['total_AlaIE_kcal_mol']):.6f}\t{interval}")

    if args.reference:
        reference = read_reference(args.reference)
        full = next((row for row in total_rows if float(row["start_ns"]) == 0 and float(row["end_ns"]) == args.total_ns), None)
        if full is None or "tol" not in reference:
            print("Reference check skipped: a 0-total_ns window and a 'tol' reference row are required.")
        else:
            difference = float(full["total_AlaIE_kcal_mol"]) - reference["tol"]
            print(f"Reference total: {reference['tol']:.6f}; difference: {difference:.9f} kcal/mol")
    print(f"Results written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
