# Installation

## Requirements

- **Python** ≥ 3.11
- **Core dependencies**: ASE, NumPy, SciPy, tabulate
- **MLIP engines** (engine-dependent): aimnet2, tblite, fairchem-core

## From source

```bash
git clone --recurse-submodules https://github.com/andre-cloud/rot8.git
cd rot8
pip install -e .
pip install --no-deps -e pygsm   # optional, only for --path-method gsm (pyGSM fork, git submodule)
```

## Dependencies

The main dependencies are resolved via `pyproject.toml`. The
ensemble-analyzer integration requires a local editable install:

```bash
pip install ensemble_analyzer
```

## MLIP Calculator engines

| Engine    | Type                          | Extra                  | Model Weights                     |
|-----------|-------------------------------|------------------------|-----------------------------------|
| AIMNet2   | MLI potential (equivariant NN) | `aimnet[ase]` (Git)    | `~/.ensemble_analyzer/models/aimnet/` |
| TBLite    | Semi-empirical (GFN-xTB)      | `tblite` (pip/conda)   | Built-in                          |
| UMA / FAIRChem | MLI potential (fairchem-core) | `fairchem-core`   | `~/.ensemble_analyzer/models/uma/` or `.../fairchem/` |
| MACE      | MLI potential                   | `mace-torch` (pip)        | `~/.ensemble_analyzer/models/mace/` |

Point to your model weights directory:

```bash
export ENAN_MODELS_DIR="/path/to/model_weights"   # ROT8_MODELS_DIR is still read as a fallback
# Default: ~/.ensemble_analyzer/models/<engine>/ (same directory used by ensemble-analyzer)
```

## External QM programs

QM programs (ORCA, Gaussian, NWChem) are supported through the
[ensemble-analyzer](https://github.com/andre-cloud/ensemble_analyzer)
integration layer. See the EnAn documentation for setup instructions.
