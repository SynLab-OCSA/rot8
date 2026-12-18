# CLI tools

Besides the orchestrator `rot8` ([Command reference](cli_command.md)), the
package installs three programs.

| Program | Purpose |
|---------|---------|
| `rotobond` | path search of the rotation of one or more conformers, without EnAn |
| `rot8_tscheck` | re-validates the TSs of a finished run and regenerates the report |
| `rot8_timing` | wall time spent in each phase of a run |

## rotobond

```bash
rotobond <input.xyz> -i i j k l [options]
```

Scans the rotation of **every conformer** of `input.xyz` by `--angle`
degrees and writes, for each, a `conf_NNN/` directory
([Output files](output.md#path-search-directories)). The result is a TS
guess, the highest point of the path, not a verified TS.

### Input

* **`input_file`** (path, required)
    XYZ file with one or more conformers.

* **`-i`**, **`--indices`** (4 int, required)
    Atoms $i$ $j$ $k$ $l$ of the dihedral angle, 0-based.

### Reaction and path

* **`-a`**, **`--angle`** (float)
    Rotation angle in degrees (default: `180`).

* **`--path-method`** (`scan` | `neb` | `gsm`)
    Path finder (default: `neb`).

* **`-im`**, **`--images`** (int)
    Number of intermediate images of the scan (default: `6`).

* **`-extend`**, **`--extend`**
    Insert one IDPP-interpolated image between each pair of images.

### Chemical system

* **`--charge`** (int), **`-m`**, **`--mult`** (int)
    Charge (default: `0`) and multiplicity (default: `1`).

* **`-s`**, **`-solv`**, **`--solvent`** (str)
    Implicit solvent, ignored by engines without a solvation model.

### Calculator

* **`-e`**, **`--engine`** (str)
    Engine (default: `aimnet`). Only the engines with models available are
    accepted; `rotobond --help` lists them with their methods. `orca` takes any
    functional as `--method` and needs `--basis`.

* **`-method`**, **`--method`** (str)
    Model file or method (default: `aimnet2_wb97m_d3_0.pt`). An unknown
    method for the engine is rejected.

* **`--task`** (str)
    UMA/FAIRChem task or MACE head.

* **`--basis`** (str)
    Basis set when ORCA drives the path search (`--engine orca`), e.g. `def2-SVP`.
    Required with `--engine orca`.

* **`--add-input`** (str)
    Extra ORCA input for the path search, as in the EnAn protocol: keywords
    after `!`, or `%` blocks (e.g. `'! D3BJ RIJCOSX def2/J'`).

* **`--fmax-prerelax`**, **`--fmax-ci`** (float)
    DyNEB thresholds in eV Å⁻¹ (defaults: `0.50`, `0.15`).

### Resources

* **`--cpu`** (int)
    Threads per conformer (default: `8`).

## rot8_tscheck

```bash
rot8_tscheck <workdir> -d i j k l [options]
```

Applies the [TS validation](ts_validation.md) to every `step_*_TS/` directory
of a finished run and regenerates `report_GS_TS.txt`, **without repeating any
calculation**. It also writes the animation of each valid imaginary mode
(`imag_mode_conf_N.xyz`). Frequency data written by older versions of EnAn,
which stored all $3N$ modes, are re-projected on the internal coordinates
and their thermochemistry is recomputed (the original checkpoint is saved as
`checkpoint.json.bak`).

### TS validation

* **`workdir`** (path, required)
    Working directory of the run.

* **`-d`**, **`--dihedral`** (4 int, required)
    The dihedral of the run, 0-based.

* **`--torsional-threshold`**, **`--no-dominance`**, **`--max-imag`**, **`--dgs-min`**
    As in `rot8` ([Command reference](cli_command.md#ts-validation)).

* **`--gs-threshold`** (float)
    Single GS-proximity threshold in degrees, replacing the
    hybridisation-dependent ones.

### Report

* **`-T`**, **`--temperature`** (float)
    Temperature in K (default: `298.15`).

* **`--pressure`** (float)
    Pressure in kPa (default: `101.325`).

* **`--cut-off`** (float), **`--alpha`** (int)
    qRRHO cut-off frequency (default: `100`) and damping exponent
    (default: `4`).

* **`--linear`**
    The molecule is linear.

* **`--mult`** (int)
    Spin multiplicity for the electronic entropy (default: `1`).

* **`--step`** (int)
    Take the energies from protocol step `N` (default: last step).

* **`-o`**, **`--output`** (path)
    Write the output to a file instead of standard output.

## rot8_timing

```bash
rot8_timing [workdir] [--detailed] [--json] [--log rot8.out]
```

Prints the wall time of each phase of a run (initial GS optimisation, and for
each step path search, frozen and TS optimisations, GS optimisation; final
PCA; total), read from its log.

* **`workdir`** (path)
    Working directory (default: current directory).

* **`--detailed`**
    Also parse the `rotobond` logs for a finer breakdown of the path search.

* **`--json`**
    Export the timing data as JSON.

* **`--log`** (str)
    Name of the `rot8` log inside `workdir` (default: `rot8.out`).
