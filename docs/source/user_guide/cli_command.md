# Command reference: `rot8`

The orchestrator `rot8` runs the complete workflow on an ensemble of
conformers.

```bash
rot8 <ensemble.xyz> --protocol <protocol.json> -d i j k l [options]
```

## Input and geometry

* **`ensemble`** (path, required)
    Multi-frame XYZ file with the conformers.

* **`--protocol`** (path, required)
    Protocol file used for all the phases ([Protocol](protocol.md)).

* **`-d`**, **`--dihedral`** (4 int, required)
    Atoms $i$ $j$ $k$ $l$ of the rotating dihedral angle, **0-based**. The
    rotating bond is $j$–$k$; it must not belong to a ring.

* **`--path-method`** (`scan` | `neb` | `gsm`)
    Path finder of `rotobond` (default: `neb`). See
    [Theory, §4](../theory.md#4-path-finders).

* **`-im`**, **`--images`** (int)
    Number of intermediate images of the initial scan path (default: `6`).
    Not used by `gsm`.

* **`-extend`**, **`--extend`**
    Insert one IDPP-interpolated image between each pair of images before the
    DyNEB refinement.

* **`--freeze`**
    Precede every TS optimisation with a constrained optimisation
    ([Protocol modifications](protocol.md#protocol-modifications)).

* **`--fix`** (`dihedral` | `atom`)
    What `--freeze` constrains: the dihedral angle (default) or its four atoms.

* **`--ts-mode`**
    ORCA only: the TS optimisation follows the rotating dihedral
    (`%geom TS_Mode {D i j k l} end`, 0-based indices from `-d`) instead of the
    lowest Hessian eigenmode, which may belong to another soft motion. Default: off.

* **`--recalc-hess`** (int, default off)
    ORCA only: recompute the exact Hessian every N cycles of the TS optimisation
    (`Recalc_Hess N`). Other calculators are left unchanged by both options.

The rotation step is **not** an option: it follows from the hybridisation of
$j$ and $k$ (180°, 60° and 120° for sp²–sp², sp²–sp³ and sp³–sp³ bonds).

## TS validation

See [Transition-state validation](ts_validation.md).

* **`--torsional-threshold`** (float)
    Minimum change of the $j$–$k$ dihedral along the imaginary mode, in
    degrees (default: `3.0`).

* **`--no-dominance`**
    Keep TSs whose imaginary mode twists another bond more than $j$–$k$
    (default: such TSs are rejected).

* **`--max-imag`** (int)
    Maximum number of imaginary frequencies below −20 cm⁻¹ (default: `1`;
    `0` disables the check).

* **`--dgs-min`** (float)
    Minimum distance, in degrees, between the TS dihedral and the dihedral of
    every computed GS conformer (default: `10`; `0` disables the check).

## Chemical system and thermochemistry

* **`--charge`** (int)
    Molecular charge (default: `0`).

* **`-m`**, **`--mult`** (int)
    Spin multiplicity (default: `1`).

* **`-s`**, **`-solv`**, **`--solvent`** (str)
    Implicit solvent of the path search (ignored by engines without a
    solvation model). The solvent of the EnAn steps is set in the protocol.

* **`-T`**, **`--temperature`** (float)
    Temperature in K for the thermochemistry and the Boltzmann weights
    (default: `298.15`).

* **`-P`**, **`--pressure`** (float)
    Pressure in kPa (default: `101.325`).

* **`-alpha`**, **`--alpha`** (float)
    Damping exponent of the qRRHO treatment (default: `4`).

* **`-cut-off`**, **`--cut-off`** (float)
    qRRHO cut-off frequency in cm⁻¹ (default: `100`).

* **`--linear`**
    The molecule is linear.

* **`-no-H`**, **`--exclude-H`**
    Exclude hydrogen atoms from the PCA and RMSD of EnAn.

## Path-search calculator

* **`--engine`** (str)
    `aimnet`, `uma`, `fairchem`, `mace`, `tblite` or `orca`. Default: the calculator
    of the first optimisation step of the protocol, if supported; otherwise
    `aimnet` ([Protocol](protocol.md#calculator-of-the-path-search)).

* **`--method`** (str)
    Model file or method, engine-dependent (e.g. `aimnet2_wb97m_d3_0.pt`,
    `uma-s-1p2.pt`, `GFN2-xTB`). Default: from the protocol, otherwise
    `aimnet2_wb97m_d3_0.pt`.

* **`--task`** (str)
    UMA/FAIRChem task (e.g. `omol`) or MACE head (default: model default).

* **`--basis`** (str)
    Basis set when ORCA drives the path search (`--engine orca`), e.g. `def2-SVP`.
    Required with `--engine orca`.

* **`--add-input`** (str)
    Extra ORCA input for the path search, as in the EnAn protocol: keywords
    after `!`, or `%` blocks (e.g. `'! D3BJ RIJCOSX def2/J'`).

    With `--engine orca` the scan, DyNEB and SE-GSM run on the ORCA surface
    through the EnAn calculator (one `EnGrad` job per gradient, restarted from the
    previous `orca.gbw` in `conf_NNN/orca/`), e.g. a B3LYP relaxed scan followed by
    the EnAn TS optimisation of the highest image:
    `rot8 ensemble.xyz --protocol protocol_dft.json -d 4 0 5 6 --path-method scan
    --engine orca --method B3LYP --basis def2-SVP --add-input '! D3BJ'`.

* **`--fmax-prerelax`** (float)
    Force threshold of the DyNEB pre-relaxation, eV Å⁻¹ (default: `0.50`).

* **`--fmax-ci`** (float)
    Force threshold of the DyNEB climbing-image phase, eV Å⁻¹
    (default: `0.15`).

## Resources and output

* **`--cpu`** (int)
    CPU cores for EnAn and `rotobond` (default: `8`). In `rotobond` the
    conformers are processed one after the other, each with `--cpu` threads.

* **`-o`**, **`--output`** (str)
    Log file (default: `rot8.out`).

* **`--disable-color`**
    Plain-text log, without ANSI colours.

## Help

* **`-h`**, **`--help`**
    Show the help message.

* **`-h-p`**, **`--help-protocol`**
    Show the EnAn help on the protocol file.

* **`-h-t`**, **`--help-threshold`**
    Show the EnAn help on the threshold file.

## Environment variables

* **`ENAN_MODELS_DIR`**
    Folder of the model weights (`$ENAN_MODELS_DIR/<engine>/`). Default:
    `~/.ensemble_analyzer/models/`. `ROT8_MODELS_DIR` is read as a fallback.

* **`DEBUG`**
    If set, the log includes debug messages.
