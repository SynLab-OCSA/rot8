# Protocol

The protocol is the JSON file of **Ensemble Analyzer**: numbered steps (`"0"`,
`"1"`, …) executed in order, each requiring at least the key `functional`.
The same file drives **all the phases** of `rot8`: the optimisation of the
input ensemble, of the TS guesses and of the rotated GSs. The original file is
never modified; the phase-specific copies are written in the working
directories.

`rot8 -h-p` prints the EnAn help on the protocol format.

## Structure

```json
{
    "0": {
        "functional": "r2SCAN-3c",
        "opt": true,
        "freq": true
    },
    "1": {
        "functional": "wB97X-D4rev",
        "basis": "def2-QZVPP",
        "read_orbitals": "0"
    }
}
```

Step `0` optimises the geometries and computes the harmonic frequencies at the
r²SCAN-3c level; step `1` refines the electronic energies with single points.
At least one step must compute frequencies (`"freq": true`) for $E+\mathrm{ZPVE}$,
$H$ and $G$ to appear in the report.

## Main keys

| Key | Default | Meaning |
|-----|---------|---------|
| `functional` | required | method or model file (e.g. `r2SCAN-3c`, `aimnet2_wb97m_d3_0.pt`, `GFN2-xTB`) |
| `basis` | – | basis set (automatic for composite methods) |
| `calculator` | `orca` | `orca`, `gaussian`, `nwchem`, `tblite`, `aimnet`, `uma`, `fairchem`, `mace` |
| `task` | model default | UMA/FAIRChem task or MACE head (e.g. `omol`) |
| `opt`, `freq` | `false` | geometry optimisation; harmonic frequencies (needed for $H$ and $G$) |
| `ts` | `false` | saddle-point optimisation (set automatically by `rot8`) |
| `fmax` | `0.05` | force convergence of ASE optimisations (eV Å⁻¹) |
| `maxiter` | – | maximum number of optimisation steps |
| `charge`, `mult` | `0`, `1` | charge and multiplicity |
| `solvent` | – | implicit solvation, e.g. `{"solvent": "water", "smd": true}` |
| `constraints` | – | atoms, bonds, angles or dihedrals to freeze |
| `no_prune` | `false` | disable the energy-based pruning of the step |
| `read_orbitals` | – | step from which orbitals are read |
| `add_input` | – | raw input passed to the QM program |

The complete list of keys (pruning thresholds, clustering, dispersion,
excited states, …) is given in the
[Ensemble Analyzer documentation](https://github.com/andre-cloud/ensemble_analyzer).

## Calculator of the path search

Unless `--engine`, `--method` or `--task` are given on the command line,
`rotobond` uses the `calculator`, `functional` and `task` of the **first
optimisation step** of the protocol, provided that the calculator is an
engine supported by `rotobond` (`aimnet`, `uma`, `fairchem`, `mace`,
`tblite`) with models available. Otherwise, e.g. with a DFT protocol, the
command-line defaults are used (`--engine aimnet --method
aimnet2_wb97m_d3_0.pt`): set the path-search calculator explicitly.

```bash
rot8 ensemble.xyz --protocol protocol_dft.json -d 11 6 0 5 \
     --engine uma --method uma-s-1p2.pt
```

When both the protocol and the command line define a potential, the command
line wins and the difference is reported in the log.

## Protocol modifications

`rot8` derives a phase-specific copy of the protocol for the optimisation of
the TS guesses. Single-point steps are always left unchanged.

### TS mode (default)

`protocol_ts.json`: every optimisation step receives

```json
"ts": true,
"no_prune": true
```

so that it converges onto a saddle point and no candidate TS is removed by
the energy-based pruning.

### Frozen mode (`--freeze`)

`protocol_frozen.json`: every optimisation step is split in two.

1. A **constrained optimisation**, in which the $i$–$j$–$k$–$l$ dihedral
   (`--fix dihedral`, default) or its four atoms (`--fix atom`) are frozen and
   `fmax` is multiplied by 1.25. Existing `constraints` of the step are kept
   and extended.
2. A **TS optimisation** with `"ts": true`, `"no_prune": true` and
   `"maxiter": 1000`.

For example, the protocol

```json
{
    "0": {"functional": "r2SCAN-3c", "opt": true, "freq": true}
}
```

becomes, with `--freeze -d 11 6 0 5`,

```json
{
    "0": {"functional": "r2SCAN-3c", "opt": true, "freq": true,
          "constraints": [[11, 6, 0, 5]], "fmax": 0.0625},
    "1": {"functional": "r2SCAN-3c", "opt": true, "freq": true,
          "ts": true, "maxiter": 1000, "no_prune": true}
}
```

The constrained step brings the geometry close to the saddle point before the
TS search, which makes saddle-point optimisations with DFT more robust.

:::{note}
The input ensemble and the rotated GSs are always optimised with the protocol
as is.
:::
