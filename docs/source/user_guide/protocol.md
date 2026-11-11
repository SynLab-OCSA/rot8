# Protocol format

The **protocol** is a JSON file that defines the computational workflow for
every phase of the rot8 pipeline. It uses the same format as
ensemble-analyzer, which allows a single protocol file to drive the entire run.

## Structure

Steps are keyed by **string-integers** (`"0"`, `"1"`, …) and executed in
ascending order. The only required key per step is `functional`.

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
        "comment": "Single-point refinement"
    }
}
```

## Keys reference

### Calculation settings

| Key           | Type       | Default       | Description                                    |
|---------------|------------|---------------|------------------------------------------------|
| `functional`  | `str`      | *(required)*  | DFT functional or method (`"B97-3c"`, `"r2SCAN-3c"`, `"wB97X-D4rev"`, `"xtb"`, …) |
| `basis`       | `str`      | `""`          | Basis set (auto-set for composite methods)     |
| `calculator`  | `str`      | `"orca"`      | QM engine: `"orca"`, `"gaussian"`, `"nwchem"`, `"tblite"`, `"aimnet"`, `"uma"` |
| `method`      | `str`      | `""`          | Engine-specific method or weights file (ML engines: `"aimnet2_wb97m_d3_0.pt"`, `"GFN2-xTB"`, …) |
| `opt`         | `bool`     | `false`       | Perform geometry optimization                  |
| `freq`        | `bool`     | `false`       | Calculate frequencies (enables qRRHO)          |
| `ts`          | `bool`     | `false`       | Transition state optimization (implies `opt`)  |
| `charge`      | `int`      | `0`           | Molecular charge                               |
| `mult`        | `int`      | `1`           | Spin multiplicity                              |
| `fmax`        | `float`    | `0.01`        | Force convergence for optimization [eV/Å]      |
| `solvent`     | `dict`     | `null`        | Solvation: `{"solvent": "water", "smd": true}` |
| `add_input`   | `str`      | `""`          | Raw input passed to the QM engine              |

### Pruning and clustering

| Key         | Type         | Default  | Description                                |
|-------------|--------------|----------|--------------------------------------------|
| `cluster`   | `bool`/`int` | `false`  | `true` (auto k), `false` (off), or `int>1` |
| `thrG`      | `float`      | *auto*   | Energy duplicate threshold [kcal/mol]       |
| `thrB`      | `float`      | *auto*   | Rotational constant duplicate threshold     |
| `thrGMAX`   | `float`      | *auto*   | Maximum energy window [kcal/mol]            |
| `no_prune`  | `bool`       | `false`  | Disable all pruning for this step           |

### Constraints

| Key          | Type   | Default | Description                                     |
|--------------|--------|---------|-------------------------------------------------|
| `constraints` | `list` | `[]`    | Geometric constraints (2/3/4 atoms per entry). **Note the deliberate misspelling** |

### TS analysis

| Key                  | Type         | Default | Description                                     |
|----------------------|--------------|---------|-------------------------------------------------|
| `loc_freq`           | `list[list]` | `null`  | Atom groups for imaginary mode localization      |
| `auto_displace`      | `bool`       | `false` | Auto-displace + re-opt along imaginary mode      |
| `neg_freq_threshold` | `float`      | `20.0`  | |ν| below this → treated as noise [cm⁻¹]         |

### Advanced

| Key                  | Type         | Default | Description                                     |
|----------------------|--------------|---------|-------------------------------------------------|
| `monitor_internals`  | `list[list]` | `[]`    | Bond/angle/dihedral indices to track in logs     |
| `skip_opt_fail`      | `bool`       | `false` | Skip (don't crash) on failed optimizations       |
| `read_orbitals`      | `str`        | `""`    | Step index to read orbitals / guess from         |
| `nroots`             | `int`        | `null`  | Number of TD-DFT excited states                  |
| `comment`            | `str`        | `""`    | Human-readable step label                        |

## Protocol injection

The orchestrator never modifies the original protocol file. Instead, it
generates ephemeral copies depending on the phase:

### TS mode

When `mode="ts"` (default for TS optimization), the orchestrator creates
`protocol_ts.json`:

- Every step with `"opt": true` receives `"ts": true`.
- Non-optimization steps are left untouched.

```json
{
    "0": {
        "functional": "r2SCAN-3c",
        "opt": true,
        "ts": true,
        "fmax": 0.05
    }
}
```

### Frozen mode

When `mode="frozen"` (activated via the `--freeze` flag), the orchestrator
creates `protocol_frozen.json`. Each original optimization step is expanded
into two steps:

1. **Constrained step**: retains the original settings but adds the dihedral
   constraint (`"constraints": [[i, j, k, l]]`) and increases `fmax` by 125%
   (default 0.05 → 0.0625).
2. **TS step**: identical to the original step with `"ts": true` and the
   original `fmax`.

```json
{
    "0": {
        "functional": "r2SCAN-3c",
        "opt": true,
        "constraints": [[1, 2, 3, 4]],
        "fmax": 0.0625,
        "comment": "Constrained (frozen dihedral)"
    },
    "1": {
        "functional": "r2SCAN-3c",
        "opt": true,
        "ts": true,
        "fmax": 0.05,
        "comment": "TS from frozen dihedral"
    }
}
```

When reading these files for reporting, the `auto_map_step()` function in
`ReportGenerator` reconstructs the original step numbering:

- Non-opt step: `TS_idx = N + preceding_opts`
- Opt step: `TS_idx = N + preceding_opts + 1` (skip the constrained step,
  take the TS)
