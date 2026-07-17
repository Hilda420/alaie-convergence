# AlaIE Convergence

`alaie-convergence` recalculates AlaIE scores over cumulative or arbitrary time
windows using paired per-frame WT and alanine-mutant interaction-energy files.
It is intended for sampling-length convergence analysis without rerunning
MMPBSA.py when the required per-frame energies already exist.

## What it calculates

For each residue and state, the program recalculates the interaction-entropy
term within each selected window:

```text
IE = kT log < exp((E_int - <E_int>) / kT) >
AlaIE(residue) = IE_ALA - IE_WT
Total AlaIE = sum(AlaIE(residue))
```

The implementation uses `k = 1.9872e-3 kcal mol^-1 K^-1`, matching the AlaIE
implementation used to generate the reference results. The stored `delta_E`
column is deliberately ignored: every window is recentered using its own mean
`E_int`, which is required for a valid window-specific calculation.

This analysis does not create or simulate mutant MD trajectories. It
recalculates statistics from previously generated per-frame WT and ALA energy
series.

## Input format

The input directory must contain paired files named:

```text
24_ASP_WT_Eint_deltaE.csv
24_ASP_ALA_Eint_deltaE.csv
```

Every CSV must contain at least `frame` and `E_int` columns. WT and ALA frame
numbers must match, and all residues must use the same frames. Additional
columns such as `vdW`, `ele`, and `delta_E` are allowed.

## Installation

```bash
git clone https://github.com/YOUR_ACCOUNT/alaie-convergence.git
cd alaie-convergence
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

For development tests:

```bash
python -m pip install pytest
pytest
```

## Usage

Default cumulative windows (0-20, 0-40, 0-60, 0-80, and 0-100 ns):

```bash
alaie-convergence \
  --input-dir /path/to/Eint_deltaE_all \
  --total-ns 100 \
  --output-dir convergence_results
```

Custom cumulative windows:

```bash
alaie-convergence \
  --input-dir /path/to/Eint_deltaE_all \
  --total-ns 200 \
  --windows 25 50 100 150 200
```

Arbitrary non-cumulative ranges:

```bash
alaie-convergence \
  --input-dir /path/to/Eint_deltaE_all \
  --total-ns 100 \
  --ranges 0:20 20:40 40:60 60:80 80:100
```

Validate the full-window total against an existing AlaIE output:

```bash
alaie-convergence \
  --input-dir /path/to/Eint_deltaE_all \
  --total-ns 100 \
  --reference /path/to/system_AlaIE.csv
```

Add synchronized moving-block bootstrap confidence intervals:

```bash
alaie-convergence \
  --input-dir /path/to/Eint_deltaE_all \
  --total-ns 100 \
  --windows 20 40 60 80 100 \
  --bootstrap 1000 \
  --block-ns 5 \
  --confidence 0.95 \
  --seed 2026 \
  --output-dir convergence_results
```

Within each bootstrap replicate, the same resampled time-block indices are
used for every residue and for both WT and ALA. This preserves correlations
from the shared trajectory. The interval is a within-trajectory sampling
uncertainty estimate; it is not a substitute for independent MD replicas.

Run without installing from a source checkout:

```bash
PYTHONPATH=src python -m alaie_convergence.cli --help
```

## Outputs

- `residue_window_values.csv`: WT IE, ALA IE, and AlaIE for every residue/window.
- `window_totals.csv`: summed AlaIE, changes between windows, and optional
  bootstrap means, standard deviations, and confidence limits.
- `run_metadata.json`: input provenance, parameters, residues, and window map.
- `alaie_convergence.png` and `.pdf`: convergence curve.

Generated result directories are ignored by Git and should normally remain
outside the source repository.

## Scientific interpretation

Cumulative windows are nested and therefore are not independent replicates.
The curve tests stability with increasing sampling length within one analyzed
trajectory segment; it does not establish reproducibility across independent
MD replicas.

For short windows, make sure the block length leaves enough blocks for a useful
interval. With 5 ns blocks, a 20 ns window contains only four blocks, so its
confidence interval should be interpreted cautiously.
