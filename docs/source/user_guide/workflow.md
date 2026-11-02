# Workflow

## Architecture overview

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

## The orchestrator workflow

The `rot8` orchestrator drives a multi-step pipeline across the entire
conformer ensemble:

```
                        ┌─────────────────┐
                        │  Input ensemble  │
                        │  + protocol +    │
                        │  dihedral (i,j,k,l)│
                        └────────┬────────┘
                                 ▼
                    ┌────────────────────────┐
                    │ Dihedral consistency    │
                    │ check                   │
                    │  • hybridization class  │
                    │  • clustering           │
                    │  • filter / correct     │
                    └────────┬───────────────┘
                             ▼
                    ┌────────────────────────┐
                    │ Phase 1: Init GS opt   │
                    │ (EnAn, mode="min")     │
                    └────────┬───────────────┘
                             ▼
                    ┌────────────────────────┐
                    │   Rotation loop         │
                    │  for each angle step:   │
                    │                         │
                    │  1. Rotate fragment     │
                    │     (Rodrigues)         │
                    │  2. NEB (rotobond)      │
                    │  3. TS optimization     │
                    │     (EnAn, ts/frozen)   │
                    │  4. TS check            │
                    │  5. Product opt (EnAn)  │
                    └────────┬───────────────┘
                             ▼
                    ┌────────────────────────┐
                    │ Final PCA (EnAn)        │
                    └────────┬───────────────┘
                             ▼
                    ┌────────────────────────┐
                    │ Report generation       │
                    │ (Boltzmann avg,         │
                    │  barrier tables)        │
                    └────────────────────────┘
```

### 1. Dihedral consistency check

The input ensemble is analysed to confirm all conformers are in a consistent
rotameric state:

- The four dihedral atoms are identified and the central bond is classified by
  hybridization (sp³–sp³, sp³–sp², sp²–sp², sp–sp).
- Dihedral angles are computed for every conformer and clustered with circular
  statistics.
- Conformers outside the expected tolerance are removed. Optionally, the
  orchestrator can **correct** them by rotating the moving fragment back into
  the expected cluster via a Rodrigues rotation followed by constrained
  relaxation.

### 2. Initial ground-state optimization

Each retained conformer is optimized with the protocol as-is (mode `"min"`).
The ensemble-analyzer handles the QM/ML calculation, geometry optimization,
and frequency analysis per protocol step.

### 3. Rotation loop

For each angular step determined by the hybridization class:

**a) NEB (rotobond)**

The `rotobond` standalone engine is invoked for every conformer:

1. **Topology analysis**: identifies the chemical bonds, the dihedral cluster,
   and the moving fragment (BFS from pivot atom k, avoiding pivot j).
2. **Reactant optimization**: BFGS optimization of the reactant geometry.
3. **Image path construction**: sequential Rodrigues rotation of the moving
   fragment followed by relaxation for each intermediate image. The last image
   (product) is fully relaxed.
5. **Two-phase DyNEB**: the band is relaxed with `climb=False` first, then
   `climb=True` is activated in-place on the same optimizer.
6. **TS extraction**: the climbing image with the highest energy is saved as
   the transition state candidate.

**b) TS optimization (ensemble-analyzer)**

The NEB transition state is refined via ensemble-analyzer with protocol
injection:

- **`mode="ts"`**: `"ts": true` is injected into every optimized step.
- **`mode="frozen"`** (with `--freeze`): each opt step is duplicated into a
  constrained step (with the dihedral frozen) followed by a true TS step.

**c) TS check**

The `TSChecker` validates all TS structures:

- Computes the overlap between the imaginary frequency normal mode and the
  Rodrigues rotation direction.
- Marks structures with non-torsional imaginary modes as invalid.
- Writes `good_TS.xyz` with validated structures only.

**d) Product optimization**

The NEB product endpoint is fully relaxed with the protocol as-is.

### 4. Final PCA

All collected structures (GS, TS, and product from every angle step) are
combined and clustered via ensemble-analyzer's PCA pipeline. This provides a
global view of conformational sampling.

### 5. Report generation

The `ReportGenerator` scans the working directory and produces a comprehensive
text report (`report_GS_TS.txt`) with:

- Per-conformer energy tables for each phase (E, E+ZPVE, H, G).
- Boltzmann-weighted averages and minima per ensemble.
- Double-entry TS–GS barrier matrices for each thermodynamic property.
- Identification of the minimum barrier across all conformer pairs.

## Standalone NEB (rotobond)

When invoked directly (not through the orchestrator), `rotobond` runs a single
rotational barrier search:

1. Read a single conformer from an XYZ file.
2. Perform topology analysis.
3. Optimize the reactant geometry.
4. Construct the NEB image band by rotating the moving fragment in steps.
5. Run two-phase DyNEB.
6. Extract and save the transition state with an MEP plot.

This is useful for testing, benchmarking, or running on individual structures
without the full orchestrator overhead.
