from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

K_BOLTZMANN = 1.9872e-3  # kcal mol^-1 K^-1; matches the AlaIE implementation
FILE_RE = re.compile(r"^(?P<residue>.+)_(?P<state>WT|ALA)_Eint_deltaE\.csv$")


@dataclass(frozen=True)
class EnergySeries:
    frames: np.ndarray
    eint: np.ndarray


@dataclass(frozen=True)
class ResiduePair:
    residue: str
    wt: EnergySeries
    ala: EnergySeries


@dataclass(frozen=True)
class Window:
    start_ns: float
    end_ns: float
    start_index: int
    end_index: int

    @property
    def label(self) -> str:
        return f"{self.start_ns:g}-{self.end_ns:g}ns"

    @property
    def frame_count(self) -> int:
        return self.end_index - self.start_index


def _read_energy_series(path: Path) -> EnergySeries:
    frames: list[int] = []
    values: list[float] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"frame", "E_int"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path}: required columns are {sorted(required)}")
        for line_number, row in enumerate(reader, start=2):
            try:
                frames.append(int(row["frame"]))
                values.append(float(row["E_int"]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid frame or E_int") from exc
    if not frames:
        raise ValueError(f"{path}: no data rows")
    frame_array = np.asarray(frames, dtype=np.int64)
    if np.any(np.diff(frame_array) <= 0):
        raise ValueError(f"{path}: frame numbers must be strictly increasing")
    return EnergySeries(frame_array, np.asarray(values, dtype=np.float64))


def load_residue_pairs(input_dir: Path) -> list[ResiduePair]:
    grouped: dict[str, dict[str, Path]] = {}
    for path in sorted(input_dir.glob("*.csv")):
        match = FILE_RE.match(path.name)
        if match:
            grouped.setdefault(match.group("residue"), {})[match.group("state")] = path
    if not grouped:
        raise ValueError(f"{input_dir}: no matching WT/ALA Eint CSV files")

    missing = {key: sorted({"WT", "ALA"} - set(files)) for key, files in grouped.items() if set(files) != {"WT", "ALA"}}
    if missing:
        raise ValueError(f"unpaired residue files: {missing}")

    pairs: list[ResiduePair] = []
    common_frames: np.ndarray | None = None
    for residue in sorted(grouped, key=_residue_sort_key):
        wt = _read_energy_series(grouped[residue]["WT"])
        ala = _read_energy_series(grouped[residue]["ALA"])
        if not np.array_equal(wt.frames, ala.frames):
            raise ValueError(f"{residue}: WT and ALA frame numbers differ")
        if common_frames is None:
            common_frames = wt.frames
        elif not np.array_equal(common_frames, wt.frames):
            raise ValueError(f"{residue}: frame numbers differ from other residues")
        pairs.append(ResiduePair(residue, wt, ala))
    return pairs


def _residue_sort_key(residue: str) -> tuple[int, str]:
    match = re.match(r"(\d+)", residue)
    return (int(match.group(1)) if match else math.inf, residue)


def build_windows(total_ns: float, frame_count: int, ranges: Iterable[tuple[float, float]]) -> list[Window]:
    if total_ns <= 0:
        raise ValueError("total_ns must be positive")
    windows: list[Window] = []
    seen: set[tuple[float, float]] = set()
    for start_ns, end_ns in ranges:
        key = (float(start_ns), float(end_ns))
        if key in seen:
            raise ValueError(f"duplicate window: {start_ns:g}:{end_ns:g}")
        seen.add(key)
        if not 0 <= start_ns < end_ns <= total_ns:
            raise ValueError(f"window {start_ns:g}:{end_ns:g} is outside 0:{total_ns:g} ns")
        start_index = round(start_ns / total_ns * frame_count)
        end_index = round(end_ns / total_ns * frame_count)
        if end_index <= start_index:
            raise ValueError(f"window {start_ns:g}:{end_ns:g} contains no frames")
        windows.append(Window(start_ns, end_ns, start_index, end_index))
    return windows


def interaction_entropy(eint: np.ndarray, temperature: float) -> float:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if eint.size == 0:
        raise ValueError("cannot calculate interaction entropy from an empty array")
    kt = K_BOLTZMANN * temperature
    centered = (eint - np.mean(eint)) / kt
    maximum = float(np.max(centered))
    log_mean_exp = maximum + math.log(float(np.mean(np.exp(centered - maximum))))
    return kt * log_mean_exp


def analyze_windows(
    pairs: Sequence[ResiduePair], windows: Sequence[Window], temperature: float
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    residue_rows: list[dict[str, object]] = []
    total_rows: list[dict[str, object]] = []
    totals: list[float] = []

    for window in windows:
        total = 0.0
        for pair in pairs:
            section = slice(window.start_index, window.end_index)
            ie_wt = interaction_entropy(pair.wt.eint[section], temperature)
            ie_ala = interaction_entropy(pair.ala.eint[section], temperature)
            contribution = ie_ala - ie_wt
            total += contribution
            residue_rows.append(
                {
                    "window": window.label,
                    "start_ns": window.start_ns,
                    "end_ns": window.end_ns,
                    "start_frame": int(pair.wt.frames[window.start_index]),
                    "end_frame": int(pair.wt.frames[window.end_index - 1]),
                    "n_frames": window.frame_count,
                    "residue": pair.residue,
                    "IE_WT_kcal_mol": ie_wt,
                    "IE_ALA_kcal_mol": ie_ala,
                    "AlaIE_kcal_mol": contribution,
                }
            )
        totals.append(total)
        total_rows.append(
            {
                "window": window.label,
                "start_ns": window.start_ns,
                "end_ns": window.end_ns,
                "n_frames": window.frame_count,
                "n_residues": len(pairs),
                "total_AlaIE_kcal_mol": total,
            }
        )

    final_total = totals[-1]
    for index, row in enumerate(total_rows):
        current = totals[index]
        row["change_from_previous_kcal_mol"] = "" if index == 0 else current - totals[index - 1]
        row["difference_from_final_kcal_mol"] = current - final_total
    return residue_rows, total_rows


def bootstrap_windows(
    pairs: Sequence[ResiduePair],
    windows: Sequence[Window],
    temperature: float,
    total_ns: float,
    replicates: int,
    block_ns: float,
    confidence: float,
    seed: int,
) -> list[dict[str, object]]:
    """Estimate total-AlaIE uncertainty with a synchronized moving-block bootstrap.

    One set of sampled time indices is shared by every residue and by WT/ALA
    within a bootstrap replicate. This preserves cross-residue and WT/ALA
    correlations inherited from the common trajectory.
    """
    if replicates < 1:
        raise ValueError("bootstrap replicates must be at least 1")
    if block_ns <= 0:
        raise ValueError("block_ns must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")

    full_frame_count = int(pairs[0].wt.frames.size)
    block_frames = round(block_ns / total_ns * full_frame_count)
    if block_frames < 1:
        raise ValueError("block_ns is shorter than one sampled frame")

    rng = np.random.default_rng(seed)
    alpha = (1.0 - confidence) / 2.0
    results: list[dict[str, object]] = []

    for window in windows:
        n_frames = window.frame_count
        if block_frames > n_frames:
            raise ValueError(
                f"block length ({block_frames} frames) exceeds window {window.label} "
                f"({n_frames} frames)"
            )
        blocks_per_replicate = math.ceil(n_frames / block_frames)
        maximum_start = n_frames - block_frames
        totals = np.empty(replicates, dtype=np.float64)

        for replicate in range(replicates):
            starts = rng.integers(0, maximum_start + 1, size=blocks_per_replicate)
            local_indices = np.concatenate(
                [np.arange(start, start + block_frames, dtype=np.int64) for start in starts]
            )[:n_frames]
            indices = local_indices + window.start_index
            total = 0.0
            for pair in pairs:
                ie_wt = interaction_entropy(pair.wt.eint[indices], temperature)
                ie_ala = interaction_entropy(pair.ala.eint[indices], temperature)
                total += ie_ala - ie_wt
            totals[replicate] = total

        lower, upper = np.quantile(totals, [alpha, 1.0 - alpha])
        results.append(
            {
                "bootstrap_mean_kcal_mol": float(np.mean(totals)),
                "bootstrap_sd_kcal_mol": float(np.std(totals, ddof=1)) if replicates > 1 else 0.0,
                "ci_lower_kcal_mol": float(lower),
                "ci_upper_kcal_mol": float(upper),
                "confidence": confidence,
                "bootstrap_replicates": replicates,
                "block_ns": block_ns,
                "block_frames": block_frames,
                "blocks_per_window": n_frames / block_frames,
                "seed": seed,
            }
        )
    return results


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_metadata(
    path: Path,
    input_dir: Path,
    pairs: Sequence[ResiduePair],
    windows: Sequence[Window],
    total_ns: float,
    temperature: float,
    uncertainty: dict[str, object] | None = None,
) -> None:
    payload = {
        "input_dir": str(input_dir.resolve()),
        "total_ns": total_ns,
        "temperature_K": temperature,
        "frame_count": int(pairs[0].wt.frames.size),
        "residue_count": len(pairs),
        "residues": [pair.residue for pair in pairs],
        "windows": [
            {"label": w.label, "start_ns": w.start_ns, "end_ns": w.end_ns, "n_frames": w.frame_count}
            for w in windows
        ],
        "formula": "kT * (logmeanexp((E_ALA-mean(E_ALA))/kT) - logmeanexp((E_WT-mean(E_WT))/kT))",
        "uncertainty": uncertainty,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def plot_totals(path: Path, total_rows: Sequence[dict[str, object]], title: str) -> None:
    import matplotlib.pyplot as plt

    x = [float(row["end_ns"]) for row in total_rows]
    y = [float(row["total_AlaIE_kcal_mol"]) for row in total_rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(x, y, marker="o", linewidth=1.8, markersize=5, label="Point estimate")
    if all("ci_lower_kcal_mol" in row for row in total_rows):
        lower = [float(row["ci_lower_kcal_mol"]) for row in total_rows]
        upper = [float(row["ci_upper_kcal_mol"]) for row in total_rows]
        confidence = float(total_rows[0]["confidence"]) * 100
        ax.fill_between(x, lower, upper, alpha=0.22, label=f"{confidence:g}% block-bootstrap CI")
    ax.axhline(y[-1], color="0.55", linestyle="--", linewidth=1, label=f"Final = {y[-1]:.3f}")
    ax.set_xlabel("Cumulative sampling length (ns)")
    ax.set_ylabel("Total AlaIE (kcal/mol)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def read_reference(path: Path) -> dict[str, float]:
    values: dict[str, float] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                key, value = [part.strip() for part in line.split(",", maxsplit=1)]
                values[key] = float(value)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid AlaIE reference row") from exc
    return values
