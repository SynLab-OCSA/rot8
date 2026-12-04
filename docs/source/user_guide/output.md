# Output files

## Working directory of `rot8`

All files are written in the directory from which `rot8` is launched
(`NNN`: step number; `A`: rotation angle in degrees).

| Path | Content |
|------|---------|
| `corrected_ensemble.xyz` | input ensemble after the dihedral consistency check |
| `step_000_GS/` | EnAn optimisation of the input ensemble (`enan_min.log`, `final_ensemble.xyz`, `checkpoint.json`) |
| `step_NNN_ang_A_rot/` | path search: one `conf_NNN/` per conformer, `all_CI_structures.xyz` (TS guesses), `all_Prod_structures.xyz` (rotated GSs) |
| `step_NNN_ang_A_TS/` | EnAn TS optimisation (`protocol_ts.json` or `protocol_frozen.json`), `good_TS.xyz`, `imag_mode_conf_N.xyz` |
| `step_NNN_ang_A_GS/` | EnAn optimisation of the rotated GSs |
| `final_pca/` | PCA clustering of all GS and TS ensembles |
| `all_GS.xyz`, `all_TS.xyz` | all optimised GSs and all valid TSs |
| `report_GS_TS.txt` | barrier report |
| `rot8.out` | log of the run (`-o` to rename) |

For an sp²–sp² bond ($\Delta\theta = 180^\circ$) a run therefore contains

```text
corrected_ensemble.xyz
step_000_GS/
step_001_ang_180_rot/   step_001_ang_180_TS/   step_001_ang_180_GS/
step_002_ang_360_rot/   step_002_ang_360_TS/
final_pca/
all_GS.xyz  all_TS.xyz  report_GS_TS.txt  rot8.out
```

The product of the last step coincides with the starting configuration and is
not re-optimised, so the last step has no `_GS/` directory.

## Path-search directories

Inside each `conf_NNN/`, `rotobond` writes

| File | Content |
|------|---------|
| `reactant_opt.xyz` | optimised starting structure |
| `initial_path.xyz` | scan path (one frame per image) |
| `converged_MEP.xyz`, `converged_MEP.png` | converged DyNEB path and its energy profile (`non_converged_MEP.*` if the climbing-image phase fails) |
| `NEB_converged.dat` | relative energies along the converged path |
| `ts_opt.xyz` | TS guess (highest point of the path) |
| `product_opt.xyz` | rotated structure |
| `opt_converged_000.xyz`, `gsm.log` | converged string (Molden format) and log of pyGSM (SE-GSM only) |

`all_CI_structures.xyz` and `all_Prod_structures.xyz` collect the TS guesses
and the rotated structures of all conformers, and are the inputs of the EnAn
optimisations of the step.

## The report `report_GS_TS.txt`

The thermochemistry of every conformer is recomputed within the qRRHO
approximation at the temperature (`-T`) and pressure (`-P`) of the run
([Theory, §6](../theory.md#6-thermochemistry)). The report has three parts.

### 1. Conformer tables

For every GS and TS ensemble, one row per conformer with absolute (Eh) and
relative (kcal mol⁻¹) values of

* $E$, the electronic energy,
* $E+\mathrm{ZPVE}$,
* $H$,
* $G$.

Only the validated TSs are listed.

### 2. Summary

For every ensemble, the number of conformers, the **Boltzmann-weighted
averages** (`E_av`, `E+ZPVE_av`, `H_av`, `G_av`) and the **minima**
(`E_min`, …, `G_min`), in Eh.

### 3. Double-entry tables

For each quantity ($E$, $E+\mathrm{ZPVE}$, $H$, $G$) and for both the
Boltzmann-weighted averages and the minima, a table with the GS ensembles as
rows, the TS ensembles as columns and the TS − GS difference (kcal mol⁻¹) in
each cell.

The last table, *Min barrier across all GS/TS pairs*, reports for each
quantity the smallest TS − GS difference over all pairs of the double-entry
tables, from the minima (`Min barrier (min)`) and from the averages
(`Min barrier (avg)`).

:::{note}
Because it is the smallest difference over *all* pairs, the *Min barrier*
line corresponds to the lowest TS minus the **highest** GS ensemble. The
barrier of the lowest-energy pathway defined in
[Theory, §7](../theory.md#7-ensemble-barriers), lowest TS ensemble minus
lowest GS ensemble, is obtained from the averages of the summary table.
:::

The report can be regenerated at any time, e.g. at a different temperature or
from a different protocol step, with `rot8_tscheck`
([CLI tools](cli_tools.md)).
