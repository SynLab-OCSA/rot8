# Installation

## Requirements

* **Python** ≥ 3.11
* **Ensemble Analyzer** (EnAn) ≥ 1.3, installed automatically: it carries out
  every optimisation, frequency calculation and ensemble refinement
* **ASE**, **NumPy**, **SciPy**
* the **AIMNet2** and **FAIRChem** (UMA) calculators, installed automatically

## Install

From PyPI:

```bash
pip install rot8
```

From source, including the pyGSM submodule used by the SE-GSM path finder:

```bash
git clone --recurse-submodules https://github.com/SynLab-OCSA/rot8.git
cd rot8
pip install -e .
pip install --no-deps -e pygsm
```

The pyGSM fork in `pygsm/` is NumPy-2 ready and is only needed for
`--path-method gsm`.

### Optional engines

| Engine | Methods | Install |
|--------|---------|---------|
| `aimnet` | AIMNet2 models | included |
| `uma`, `fairchem` | UMA, eSEN and other FAIRChem checkpoints | included (`fairchem-core`) |
| `mace` | MACE-OFF, MACE-OMol and other MACE models | `pip install mace-torch` |
| `tblite` | GFN1-xTB, GFN2-xTB, IPEA1-xTB | `pip install tblite` |

:::{note}
`mace-torch` pins `e3nn==0.4.4`, whereas UMA/FAIRChem need `e3nn>=0.5`. MACE
models run correctly with `e3nn>=0.5`: with `uv` the override is already set
in `pyproject.toml`; with `pip`, install `e3nn>=0.5` after `mace-torch`.
:::

## Model weights

The weights of the machine-learning potentials are read from

```text
~/.ensemble_analyzer/models/<engine>/
```

the same folder used by Ensemble Analyzer, or from `$ENAN_MODELS_DIR/<engine>/`
when the variable is set (`ROT8_MODELS_DIR` is read as a fallback):

```bash
export ENAN_MODELS_DIR=/path/to/models
```

| Engine | Model files |
|--------|-------------|
| `aimnet` | `models/aimnet/*.pt`, `*.jpt` |
| `uma`, `fairchem` | `models/uma/*.pt` or `models/fairchem/*.pt` |
| `mace` | `models/mace/*.model`, `*.pt` |
| `tblite` | built in |

The methods available for each engine are discovered by scanning these
folders; `rotobond --help` lists them. For UMA/FAIRChem models the task
(e.g. `omol`) and for multi-head MACE models the head are selected with
`--task`.

## Quantum-chemical programs

ORCA, Gaussian and NWChem, used in the protocol for DFT optimisations,
frequencies and single points, are driven by Ensemble Analyzer and must be
installed and configured as described in the
[Ensemble Analyzer documentation](https://github.com/andre-cloud/ensemble_analyzer).
The path search never uses them.

## Check the installation

```bash
rot8 --help
rotobond --help     # also lists the engines and models found
```

## Building this documentation

```bash
pip install -r docs/requirements.txt
make -C docs html   # output in docs/build/html
```
