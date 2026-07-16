import csv
from pathlib import Path

import numpy as np

from alaie_convergence.core import build_windows, interaction_entropy, load_residue_pairs


def _write(path: Path, values: list[float]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["frame", "vdW", "ele", "E_int", "delta_E"])
        writer.writeheader()
        mean = sum(values) / len(values)
        for index, value in enumerate(values, start=1):
            writer.writerow({"frame": index, "vdW": 0, "ele": 0, "E_int": value, "delta_E": value - mean})


def test_interaction_entropy_is_shift_invariant() -> None:
    values = np.array([-2.0, -1.0, 0.5, 3.0])
    assert np.isclose(interaction_entropy(values, 300), interaction_entropy(values + 100, 300))


def test_constant_series_has_zero_interaction_entropy() -> None:
    assert np.isclose(interaction_entropy(np.ones(20) * 4.2, 300), 0.0, atol=1e-12)


def test_windows_map_proportionally_to_frames() -> None:
    windows = build_windows(100, 2000, [(0, 20), (0, 100), (20, 40)])
    assert [(w.start_index, w.end_index) for w in windows] == [(0, 400), (0, 2000), (400, 800)]


def test_loads_paired_files(tmp_path: Path) -> None:
    _write(tmp_path / "24_ASP_WT_Eint_deltaE.csv", [1, 2, 3])
    _write(tmp_path / "24_ASP_ALA_Eint_deltaE.csv", [2, 3, 5])
    pairs = load_residue_pairs(tmp_path)
    assert len(pairs) == 1
    assert pairs[0].residue == "24_ASP"
    assert pairs[0].wt.frames.tolist() == [1, 2, 3]
