# Command reference

## Calculator engines

Calculators are built by `get_ase_calculator()` from `enan_calculators`,
which ships with ensemble-analyzer.

### AIMNet2

Neural network potential using an equivariant architecture. rot8 loads
AIMNet2 ASE calculators from `.pt` or `.jpt` model files.

- **Model directory**: `~/.ensemble_analyzer/models/aimnet/` or `$ENAN_MODELS_DIR/aimnet/`
- **Thread control**: `torch.set_num_threads()` is set per worker
- **Protocol**: `"calculator": "aimnet"`, `"functional": "<model_file>.pt"`

### TBLite

Semi-empirical GFN-xTB methods (GFN1, GFN2, IPEA1). Built-in parameters, no
external model files needed.

- **Solvation**: ALPB solvation model via `"solvent": {"solvent": "water"}`
- **Protocol**: `"calculator": "tblite"`, `"functional": "GFN2-xTB"`

### UMA / FAIRChem

Universal ML potentials from fairchem-core. `uma` and `fairchem` are the same
backend and load `.pt` checkpoints (UMA, eSEN, AllScAIP).

- **Model directory**: `~/.ensemble_analyzer/models/uma/` or `.../fairchem/`
  (both are scanned), or the same under `$ENAN_MODELS_DIR`
- **Task**: `--task` (default `omol`); known checkpoints reject tasks they do
  not support
- **Protocol**: `"calculator": "uma"`, `"functional": "<model_file>.pt"`, optional `"task": "omol"`

### MACE

MACE foundation models (MACE-OFF, MACE-OMOL, MACE-MH, MACE-POLAR, Egret).

- **Model directory**: `~/.ensemble_analyzer/models/mace/` (`.model` or `.pt`)
- **Head**: `--task` selects the head of multi-head models (e.g. `omol`, `spice_wB97M`)
- **Protocol**: `"calculator": "mace"`, `"functional": "<model_file>.model"`, optional `"task"`

## Two-phase DyNEB

The NEB implementation in `NEBManager` uses a single LBFGS optimizer with
two phases:

```python
# Phase 1 — pre-relaxation
neb.climb = False
optimizer.run(fmax=fmax_prerelax, steps=100)

# Phase 2 — climbing image (in-place activation)
neb.climb = True
optimizer.run(fmax=fmax_ci, steps=400)
```

Key parameters:

| Parameter        | Default | Description                                      |
|------------------|---------|--------------------------------------------------|
| `fmax_prerelax`  | 0.50    | Force convergence for phase 1 [eV/Å]             |
| `fmax_ci`        | 0.15    | Force convergence for phase 2 [eV/Å]             |
| `n_images`       | 6       | Number of intermediate images                     |
| `extend`         | false   | Upsample by IDPP interpolation after initial path |

## Output structure

A typical rot8 run produces:

```
workdir/
├── step_000_GS/                  # Initial ground-state optimization
│   ├── checkpoint.json
│   └── final_ensemble.xyz
├── step_001_ang_120_rot/         # NEB rotation step
│   ├── conf_000/                 # Per-conformer NEB directories
│   ├── all_CI_structures.xyz     # Climbing-image TS structures
│   └── all_Prod_structures.xyz   # Product (rotated) structures
├── step_001_ang_120_TS/          # TS optimization
│   ├── checkpoint.json
│   ├── final_ensemble.xyz
│   ├── good_TS.xyz               # TS checker validated structures
│   └── bad_TS.xyz                # Rejected TS structures
├── step_001_ang_120_GS/          # Product optimization
│   └── checkpoint.json
├── final_pca/                    # Final PCA clustering
│   └── clustered.xyz
├── report_GS_TS.txt              # Comprehensive barrier report
├── filtered_ensemble.xyz         # Dihedral-filtered ensemble
└── rot8.out                      # Run log
```

## Environment variables

| Variable          | Description                                      |
|-------------------|--------------------------------------------------|
| `ENAN_MODELS_DIR` | Model directory (default `~/.ensemble_analyzer/models/`) |
| `ROT8_MODELS_DIR` | Fallback for `ENAN_MODELS_DIR`                   |
| `DEBUG`           | Set to `1` to enable debug logging               |
| `OMP_NUM_THREADS` | Set per worker process for OpenMP parallelism     |
| `MKL_NUM_THREADS` | Set per worker process for MKL parallelism        |

## Report output

The `rot8_tscheck` command (and `rot8` at the end of a run) generates `report_GS_TS.txt` with three sections:

### Section 1: Conformer tables

Each GS and TS ensemble is listed with conformer rows showing absolute energies (Eh) and relative energies (kcal/mol) for E, E+ZPVE, H, and G:

```
==========================================================================================================================================================================
  CONFORMER TABLES: ALL GS AND TS ENSEMBLES
==========================================================================================================================================================================

GS: GS_00  —  3 conformers
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Conf#    E (Eh)        Erel (kcal/mol)    E+ZPVE (Eh)    E+ZPVErel (kcal/mol)    H_total (Eh)    Hrel (kcal/mol)    G (Eh)        Grel (kcal/mol)
-------  -------------  -----------------  --------------  ---------------------  --------------  -----------------  -------------  -----------------
      0  -123.45670000   0.00              -123.12340000   0.00                   -123.12340000   0.00               -123.20000000   0.00
      1  -123.45600000   0.44              -123.12280000   0.38                   -123.12280000   0.38               -123.19900000   0.63
      2  -123.45550000   0.75              -123.12200000   0.88                   -123.12200000   0.88               -123.19850000   0.94

TS: TS_00  —  2 conformers
...
```

### Section 2: Boltzmann-weighted summary

Per-ensemble Boltzmann-weighted averages (`_av`) and minima (`_min`) in Eh:

```
==========================================================================================================================================================================
  SUMMARY: BOLTZMANN-WEIGHTED AVERAGES AND MINIMA (Eh)
==========================================================================================================================================================================

  GS
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Ensemble    nConf    E_av              E+ZPVE_av          H_av               G_av               E_min             E+ZPVE_min         H_min              G_min
---------  -------  -----------------  -----------------  -----------------  -----------------  -----------------  -----------------  -----------------  -----------------
GS_00            3  -123.45610000      -123.12300000      -123.12300000      -123.19950000      -123.45670000      -123.12340000      -123.12340000      -123.20000000

  TS
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  Ensemble    nConf    E_av              E+ZPVE_av          H_av               G_av               E_min             E+ZPVE_min         H_min              G_min
---------  -------  -----------------  -----------------  -----------------  -----------------  -----------------  -----------------  -----------------  -----------------
TS_00            2  -123.20000000      -122.78900000      -122.78900000      -122.88000000      -123.20050000      -122.78950000      -122.78950000      -122.88050000
```

### Section 3: Double-entry barrier tables

For each thermochemical property (E, E+ZPVE, H, G) and each mode (Boltzmann-weighted average and minimum), a matrix of TS–GS differences in kcal/mol. Rows are GS ensembles, columns are TS ensembles:

```
==================================================================================================================================
  DOUBLE-ENTRY TABLES: TS - GS  (kcal/mol)
==================================================================================================================================

  E — Averaged (Boltzmann-weighted)
  ----------------------------------
    Rows: GS  |  Columns: TS  |  Value = TS − GS (kcal/mol)

  GS \ TS    TS_00
----------  -------
GS_00           3.50

  E — Minimum
  -----------
    Rows: GS  |  Columns: TS  |  Value = TS − GS (kcal/mol)

  GS \ TS    TS_00
----------  -------
GS_00           3.45

  ...

  MIN BARRIER ACROSS ALL GS/TS PAIRS (kcal/mol)
  ------------------------------------------------------------

                    E    E+ZPVE    H    G
  -----------------  -------  --------  --------  --------
  Min barrier (min)  3.45     3.20      3.20      3.15
  Min barrier (avg)  3.50     3.25      3.25      3.20
```

## Performance considerations

**CPU allocation**: rot8 and rotobond use `ProcessPoolExecutor` with
CPU-aware resource allocation:

```
n_workers = min(n_jobs, cpus_total // min_cpu)
```

Each worker sets `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to `min_cpu` to
avoid thread oversubscription.

**Memory**: NEB images are kept in memory during the DyNEB run. For systems
with many atoms or small RAM, reduce the number of images (`-im 4`) or
increase `--min-cpu`.

**Disk**: each NEB job creates a `conf_NNN/` directory. The orchestrator
aggregates results into `all_CI_structures.xyz` and `all_Prod_structures.xyz`;
individual job directories can be removed after a successful run.
