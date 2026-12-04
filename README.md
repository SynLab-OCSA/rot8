# ROT8 — Automated Rotational Barrier Search  <img src="https://raw.githubusercontent.com/SynLab-OCSA/rot8/main/logo.png" align="right" width="150">
[![Python](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](#license)
[![PyPI](https://img.shields.io/pypi/v/rot8.svg)](https://pypi.org/project/rot8/)
[![Documentation](https://img.shields.io/badge/docs-readthedocs-blue.svg)](https://rot8.readthedocs.io/en/latest/)

## Automated NEB-based rotational barrier scanning for computational chemistry

**ROT8** is a Python framework for automated rotational barrier search using Nudged Elastic Band (NEB) calculations. It couples a high-level **orchestrator** (`ROT8`) with a standalone **NEB engine** (`rotobond`) to systematically scan dihedral angles, locate transition states, and generate comprehensive energy reports.

---

## Key Features

### Core Capabilities
- **Two-Phase DyNEB**: Pre-relaxation (climb=False) followed by in-place Climbing Image activation on a single LBFGS optimizer
- **Automated Dihedral Scanning**: Iterative rotation of a molecular fragment around a target dihedral axis with full workflow orchestration
- **ML Potential Support**: Integration with AIMNet2, TBLite (GFN-xTB), and UMA (fairchem-core) calculators
- **Transition State Validation**: Automatic torsional mode analysis — checks imaginary frequencies are genuine torsional modes (not spurious) via overlap with Rodrigues rotation direction
- **Ensemble Processing**: Multi-conformer parallel execution with CPU-aware resource allocation
- **Comprehensive Reporting**: Boltzmann-weighted averages, minima, and double-entry TS–GS barrier tables

### Integration with Ensemble Analyzer
- **Protocol-Driven Workflows**: Reuses the same `--protocol` JSON file for initialization, TS optimization, and product optimization phases
- **Constraint Modes**: `--freeze` flag enables a two-step constrained → TS protocol per rotation step
- **PCA Clustering**: Final principal component analysis over all sampled conformers

---

## Installation

### Requirements
- **Python** ≥ 3.12
- **Core**: ASE, NumPy, SciPy, tabulate, ensemble-analyzer ≥ 1.3.0
- **ML Engines**: aimnet2, tblite, fairchem-core (engine-dependent)

### From PyPI
```bash
pip install rot8
```
The SE-GSM path finder (`--path-method gsm`) also needs the pyGSM fork, which is
not on PyPI: install it from source as below.

### From source
```bash
git clone --recurse-submodules https://github.com/SynLab-OCSA/rot8.git
cd rot8
pip install -e .
pip install --no-deps -e pygsm   # optional, only for --path-method gsm (pyGSM fork, git submodule)
```

### Dependencies
The main dependencies, ensemble-analyzer ≥ 1.3.0 included, are resolved via `pyproject.toml`
and installed automatically from PyPI by `pip install rot8` (`pip install "ensemble-analyzer>=1.3.0"` to install it alone).

### ML Calculator Engines

| Engine | Type | Extra | Model Weights |
|--------|------|-------|---------------|
| **AIMNet2** | ML potential (equivariant NN) | `aimnet[ase]` (Git) | `~/.ensemble_analyzer/models/aimnet/` |
| **TBLite** | Semi-empirical (GFN-xTB) | `tblite` (pip/conda) | Built-in |
| **UMA / FAIRChem** | ML potential (fairchem-core) | `fairchem-core` | `~/.ensemble_analyzer/models/uma/` or `.../fairchem/` |
| **MACE** | ML potential | `mace-torch` | `~/.ensemble_analyzer/models/mace/` |

Point to your model weights directory:
```bash
export ENAN_MODELS_DIR="/path/to/model_weights"   # ROT8_MODELS_DIR is still read as a fallback
# Default: ~/.ensemble_analyzer/models/<engine>/ (shared with ensemble-analyzer)
```

### External QM Programs
QM programs (ORCA, Gaussian, NWChem) are supported through the [ensemble-analyzer](https://github.com/andre-cloud/ensemble_analyzer) integration layer. See the EnAn documentation for setup instructions.

---

## Quick Start

### 1. Define a protocol file

Create `protocol.json` to specify the computational workflow. Steps are keyed by **string-integers** (`"0"`, `"1"`, …) and executed in ascending order. The only required key per step is `functional`. This single file drives all phases — the orchestrator injects `ts`, `constraints`, and `fmax` modifications as needed.

```json
{
    "0": {
        "functional": "r2SCAN-3c",
        "basis": "def2-mTZVPP",
        "opt": true,
        "freq": true,
        "fmax": 0.05
    },
    "1": {
        "functional": "wB97X-D4rev",
        "basis": "def2-QZVPP",
        "comment": "Single Point"
    }
}
```

For ML calculators, use the `calculator` key and engine-specific `functional`:

```json
{
    "0": {
        "calculator": "aimnet",
        "functional": "aimnet2_wb97m_d3_0.pt",
        "opt": true,
        "freq": true,
        "fmax": 0.05
    }
}
```

> **Note**: When the orchestrator injects constraints, the protocol key is `"constraints"` (deliberate misspelling, consistent throughout the codebase).

### 2. Basic rot8 run

```bash
rot8 ensemble.xyz --protocol protocol.json -d 1 2 3 4 -a 120 -im 6 --engine aimnet --cpu 8
```

This will:
1. Check dihedral consistency across the input ensemble
2. Run initial ground-state optimization via ensemble-analyzer
3. For each 120° step: rotate the fragment, run NEB + TS optimization, optimize products
4. Run a final PCA on all collected conformers
5. Generate a comprehensive `report_GS_TS.txt`

### 3. Standalone NEB (rotobond)

```bash
rotobond input.xyz -i 1 2 3 4 -a 180 -im 6 --engine tblite --method GFN2-xTB
```

Runs a single rotational barrier search: topology analysis → reactant optimization → two-phase DyNEB → TS extraction with MEP plot.

### 4. With frozen dihedral constraint

```bash
rot8 ensemble.xyz --protocol protocol.json -d 1 2 3 4 --freeze --engine aimnet
```

When `--freeze` is active, each TS optimization step is preceded by a constrained optimization that locks the dihedral, followed by the full TS search.

---

## CLI Applications

| Command | Entry Point | Description |
|---------|-------------|-------------|
| `rot8` | `rot8.main:main` | **Orchestrator.** Takes ensemble + protocol + dihedral indices. Runs: init opt → rotation loop (rotobond NEB → EnAn TS opt) → final PCA → report. |
| `rotobond` | `rotobond.cli:main` | **Standalone NEB.** Takes single XYZ + 4 atom indices. Runs: topology → reactant opt → two-phase DyNEB → TS + MEP. |
| `rot8_tscheck` | `rot8.analysis.ts_cli:main` | **TS check + report.** Re-validates the TS conformers of a rot8 workdir (torsional imaginary mode, distance from GS), then writes the GS/TS report. |
| `rot8_timing` | `rot8.analysis.timing:main` | **Timing breakdown.** Parses `rot8.out` (or `--log FILE`) and prints per-phase timings. |

### rot8 — Full Orchestrator

```bash
rot8 <ensemble.xyz> --protocol <protocol.json> -d <i> <j> <k> <l> [options]
```

| Argument | Description |
|----------|-------------|
| `ensemble.xyz` | Initial conformer ensemble (multi-frame XYZ) |
| `--protocol` | Protocol JSON for all phases (EnAn format) |
| `-d i j k l` | Dihedral atom indices (0-based) |
| `-im N` | Number of NEB intermediate images (default: 6) |
| `--freeze` | Activate constrained + TS two-step protocol |
| `--extend` | Add one image between each original NEB image |
| `--engine` | Calculator engine (default: aimnet) |
| `--method` | Engine-dependent method (default: aimnet2_wb97m_d3_0.pt) |
| `--task` | UMA/FAIRChem task or MACE head (default: model default) |
| `--fmax-ci` | CI phase force convergence [eV/Å] (default: 0.15) |
| `--fmax-prerelax` | Pre-relaxation force convergence [eV/Å] (default: 0.50) |
| `--charge` | Molecular charge (default: 0) |
| `-m N` | Multiplicity (default: 1) |
| `--cpu N` | Max total CPUs (default: 8) |
| `-s SOLVENT` | Solvent model (engine-dependent) |
| `-T TEMP` | Temperature in K (default: 298.15) |

### rotobond — Standalone NEB

```bash
rotobond <input.xyz> -i <j> <k> <l> [options]
```

| Argument | Description |
|----------|-------------|
| `input.xyz` | Single conformer XYZ file |
| `-i j k l` | Dihedral atom indices (0-based) |
| `-a DEG` | Rotation angle in degrees (default: 180) |
| `-im N` | Number of NEB images (default: 6) |
| `--engine` | Calculator engine: aimnet, tblite, uma, fairchem, mace |
| `--method` | Engine-dependent method |
| `--task` | UMA/FAIRChem task or MACE head |
| `--fmax-ci` | CI phase force convergence [eV/Å] (default: 0.15) |
| `--fmax-prerelax` | Pre-relaxation force convergence [eV/Å] (default: 0.50) |
| `--charge` | Molecular charge (default: 0) |
| `-m N` | Multiplicity (default: 1) |
| `--cpu N` | Max total CPUs (default: 8) |

### rot8_tscheck — TS Check + Report Generator

```bash
rot8_tscheck <workdir> -d <i> <j> <k> <l> [-T TEMP] [--step N] [-o OUTPUT]
```

Re-runs the TS validation on every `step_*_TS/` directory (deactivating non-torsional or GS-like conformers in `checkpoint.json`), then scans `<workdir>` for `step_*_GS/` and `step_*_TS/` directories and writes `report_GS_TS.txt` with:

- **Conformer tables**: per-folder listing with energies, ZPVE, enthalpy, and Gibbs free energy (all absolute and relative)
- **Summary table**: Boltzmann-weighted averages and minima per ensemble
- **Double-entry table**: All-vs-all TS−GS barriers (kcal/mol) for each thermodynamic property
- **Minimum barrier**: Smallest TS−GS difference across all pair combinations

---

## Protocol Parameters

The protocol JSON controls the ensemble-analyzer pipeline. Steps are keyed by **string-integers** (`"0"`, `"1"`, …). Below are the available keys (full schema from EnAn):

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| **Calculation Settings** ||||
| `functional` | `str` | *(required)* | DFT functional or method (`"B97-3c"`, `"r2SCAN-3c"`, `"wB97X-D4rev"`, `"xtb"`, …) |
| `basis` | `str` | `""` | Basis set (auto-set for composite methods like `"r2SCAN-3c"` → `"def2-mTZVPP"`) |
| `calculator` | `str` | `"orca"` | QM engine: `"orca"`, `"gaussian"`, `"nwchem"`, `"tblite"`, `"aimnet"`, `"uma"` |
| `method` | `str` | `""` | Engine-specific method/weights file (ML engines: `"aimnet2_wb97m_d3_0.pt"`, `"GFN2-xTB"`, …) |
| `opt` | `bool` | `false` | Perform geometry optimization |
| `freq` | `bool` | `false` | Calculate frequencies (enables qRRHO thermochemistry) |
| `ts` | `bool` | `false` | Transition state optimization (implies `opt: true`) |
| `charge` | `int` | `0` | Molecular charge |
| `mult` | `int` | `1` | Spin multiplicity |
| `fmax` | `float` | `0.01` | Force convergence for optimization [eV/Å] |
| `solvent` | `dict` | `null` | Solvation `{"solvent": "water", "smd": true}` |
| `add_input` | `str` | `""` | Raw input passed to the QM engine |
| **Pruning & Clustering** ||||
| `cluster` | `bool`/`int` | `false` | `true` (auto k), `false` (off), or `int > 1` (exact clusters) |
| `thrG` | `float` | *default* | Energy duplicate threshold [kcal/mol] |
| `thrB` | `float` | *default* | Rotational constant duplicate threshold [cm⁻¹] |
| `thrGMAX` | `float` | *default* | Maximum energy window [kcal/mol] |
| `no_prune` | `bool` | `false` | Disable all pruning for this step |
| **Constraints** ||||
| `constraints` | `list` | `[]` | Geometric constraints (2/3/4 atoms per entry). **Deliberate misspelling** |
| **TS Analysis** ||||
| `loc_freq` | `list[list]` | `null` | Atom groups for imaginary mode localization |
| `auto_displace` | `bool` | `false` | Auto-displace + re-opt along imaginary mode |
| `neg_freq_threshold` | `float` | `20.0` | |ν| below this → treated as noise [cm⁻¹] |
| **Advanced** ||||
| `monitor_internals` | `list[list]` | `[]` | Bond/angle/dihedral indices to track in logs |
| `skip_opt_fail` | `bool` | `false` | Skip (don't crash) on failed optimizations |
| `read_orbitals` | `str` | `""` | Step index to read orbitals/guess from |
| `nroots` | `int` | `null` | Number of TD-DFT excited states |
| `comment` | `str` | `""` | Human-readable step label |

The orchestrator automatically generates ephemeral protocol copies:
- **TS mode** (`mode="ts"`): injects `"ts": true` into every opt step
- **Frozen mode** (`mode="frozen"`): duplicates each opt step into a constrained step (with `fmax` × 1.25) followed by a TS step

---

## Architecture

```
                    ┌──────────────────────────┐
                    │   rot8 (orchestrator)     │
                    │  rot8 <ensemble> -d i j k │
                    └──────────┬───────────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                │
              ▼                ▼                ▼
      ensemble-analyzer    rotobond       ensemble-analyzer
      (init GS opt)       (NEB search)    (TS/prod opt,
        + PCA)                             + PCA)
```

### How the Workflow Works

1. **Dihedral Consistency Check** — The orchestrator inspects the input ensemble, clusters conformers by dihedral angle, and filters outliers based on bond hybridization (sp³–sp³, sp³–sp², sp²–sp²).

2. **Initial Optimization** — Ground-state conformers are optimized via ensemble-analyzer using the `--protocol` as-is.

3. **Rotation Loop** — For each angular step:
   - **NEB**: `rotobond` builds an image path by sequential Rodrigues rotation + relaxation, then runs a **two-phase DyNEB**:
     - Phase 1: Pre-relaxation (`climb=False`, loose fmax)
     - Phase 2: Climbing Image (`climb=True` activated in-place, tight fmax)
   - **TS Optimization**: The NEB transition state is refined via ensemble-analyzer (TS protocol injection)
   - **TS Check**: `TSChecker` validates the imaginary frequency is a genuine torsional mode by computing overlap with Rodrigues rotation direction
   - **Product Optimization**: The NEB product endpoint is fully relaxed

4. **Final PCA** — All sampled structures (GS + TS + products) are combined and clustered via ensemble-analyzer's PCA pipeline.

5. **Report** — A comprehensive `report_GS_TS.txt` is generated with Boltzmann-weighted averages, minima, and TS–GS barrier tables.

### Packages

| Package | Location | Description |
|---------|----------|-------------|
| `rot8` | `src/rot8/` | Orchestrator: CLI, workflow loop, EnAn/rot8 runners, TS controller, report generator, logger |
| `rotobond` | `src/rotobond/` | Standalone NEB: topology analysis, DyNEB manager, optimization manager, multiprocess logging |

### Calculator Engines

Calculators are built by `get_ase_calculator()` from `enan_calculators` (shipped with ensemble-analyzer):

- **AIMNet2** — Neural network potential (equivariant architecture). Loads `.pt`/`.jpt` model files from `~/.ensemble_analyzer/models/aimnet/`.
- **TBLite** — Semi-empirical GFN-xTB (GFN1, GFN2, IPEA1). Built-in parameters, optional ALPB solvation.
- **UMA / FAIRChem** — Universal ML potentials via fairchem-core (same backend). Loads `.pt` models from `~/.ensemble_analyzer/models/uma/` or `.../fairchem/`; `--task` picks the task (default `omol`).
- **MACE** — MACE foundation models (`.model`/`.pt`) from `~/.ensemble_analyzer/models/mace/`; `--task` picks the head of multi-head models.

---

## Output Structure

A typical ROT8 run produces:

```
workdir/
├── step_000_GS/              # Initial ground-state optimization
│   ├── checkpoint.json
│   └── final_ensemble.xyz
├── step_001_ang_120_rot/     # NEB rotation step
│   ├── conf_000/             # Per-conformer NEB directories
│   ├── all_CI_structures.xyz
│   └── all_Prod_structures.xyz
├── step_001_ang_120_TS/      # TS optimization
│   ├── checkpoint.json
│   ├── final_ensemble.xyz
│   └── good_TS.xyz           # Filtered TS structures
├── step_001_ang_120_GS/      # Product optimization
│   └── ...
├── final_pca/                # Final PCA clustering
├── report_GS_TS.txt          # Comprehensive barrier report
└── ROT8.out                  # Run log
```

---

## Contributing

### Development Workflow
```bash
# Fork and clone
git clone --recurse-submodules https://github.com/SynLab-OCSA/rot8.git
cd rot8

# Install in editable mode, with the test and lint tools
pip install -e ".[dev]"

# Create feature branch
git checkout -b feature/awesome-feature

# Commit and push
git commit -m "Add awesome feature"
git push origin feature/awesome-feature
```

---

## License

This software is licensed under the MIT License. See the LICENSE file for details.

## Support and Contact

For questions or support, contact [Andrea Pellegrini](mailto:andrea.pellegrini15@unibo.it) or [Paolo Righi](mailto:paolo.righi@unibo.it).
