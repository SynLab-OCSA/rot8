# Workflow

## Architecture

Rot8 acts as an orchestrator between two frameworks:

* **Ensemble Analyzer** (EnAn), which carries out every optimisation,
  frequency calculation and ensemble refinement. The level of theory is set by
  a single user-supplied [protocol](protocol.md), reused unchanged or
  automatically modified in all the phases; through EnAn it can use
  quantum-chemical programs, MLIPs and tight-binding methods alike.
* **RotoBond** (`rotobond`), the path-search engine distributed with Rot8,
  restricted to MLIPs (AIMNet2, UMA/FAIRChem, MACE) and GFN$n$-xTB (`tblite`)
  because it needs many cheap energy and gradient evaluations. Unless
  `--engine` and `--method` are given, it uses the calculator and model of the
  first optimisation step of the protocol.

The path search only has to provide reasonable TS guesses: their final
accuracy is set by the EnAn optimisations.

```{figure} ../_static/workflow.png
:width: 100%
:alt: Workflow of the rot8 orchestrator

Workflow of the `rot8` orchestrator.
```

## Inputs

A run requires three inputs:

1. a multi-frame **XYZ file** with the conformers (e.g. from CREST, GOAT or
   RDKit);
2. a **protocol file** (JSON) describing the level of theory;
3. the four atoms **$i$ $j$ $k$ $l$** (0-based) of the rotating dihedral
   angle; the rotating bond is $j$–$k$.

```bash
rot8 ensemble.xyz --protocol protocol.json -d i j k l [options]
```

## Steps of the `rot8` workflow

### 1. Dihedral consistency check

The hybridisation of $j$ and $k$ is assigned from their steric numbers
(planar three-coordinate centres are treated as sp²). This fixes the
tolerance and the rotation step $\Delta\theta$
([Theory, §2](../theory.md#2-classification-of-the-rotating-bond)).

The $i$–$j$–$k$–$l$ dihedral angles of all conformers are clustered on the
circle with the hybridisation-dependent tolerance, and the cluster containing
the **first conformer** defines the reference configuration about the axis.
Conformers outside it are **not discarded but converted**: the moving fragment
is rotated back in four increments, each followed by a constrained relaxation,
with a final tighter optimisation. Conformers for which the correction fails
are removed. With a single conformer the check is skipped.

Output: `corrected_ensemble.xyz`.

### 2. Ground-state optimisation

The ensemble is optimised by EnAn with the protocol as is
(`step_000_GS/`). The result is the starting GS ensemble.

### 3. Rotation loop

The full turn is covered in $360^\circ/\Delta\theta$ steps (two, six and three
for sp²–sp², sp²–sp³ and sp³–sp³ bonds). At each step:

1. **Path search.** `rotobond` processes every conformer of the current GS
   ensemble (`step_NNN_ang_A_rot/`): it identifies the moving fragment,
   optimises the starting structure and follows the rotation by $\Delta\theta$
   with the chosen [path finder](../theory.md#4-path-finders) (`scan`, `neb` or
   `gsm`). It returns an ensemble of **TS guesses** and an ensemble of
   **rotated GSs**.
2. **TS optimisation.** The TS guesses are optimised by EnAn with a modified
   protocol, in which every optimisation step converges onto a saddle point
   and energy-based pruning is disabled (`step_NNN_ang_A_TS/`). With
   `--freeze`, each optimisation is preceded by a constrained one in which the
   dihedral (or its four atoms) is frozen ([Protocol](protocol.md#protocol-modifications)).
3. **GS optimisation.** The rotated GSs are optimised with the protocol as is
   (`step_NNN_ang_A_GS/`) and become the input of the next step. The product
   of the last step, which coincides with the starting configuration, is not
   re-optimised.

The conformers are processed one after the other, each with `--cpu` threads.

### 4. TS validation

All the TS ensembles are validated through their imaginary normal mode
([Transition-state validation](ts_validation.md)). Valid structures are
written to `good_TS.xyz` in each TS directory, and an animation of each
imaginary mode to `imag_mode_conf_N.xyz`.

### 5. PCA clustering

All GS and validated TS ensembles are merged and submitted to the PCA
clustering of EnAn (`final_pca/`), which maps the conformational space
explored along the rotation.

### 6. Report

The thermochemistry is recomputed (qRRHO) at the chosen temperature and
pressure, and the barriers are written to `report_GS_TS.txt`, together with
the combined ensembles `all_GS.xyz` and `all_TS.xyz`
([Output files](output.md)).

## The `rotobond` engine on its own

`rotobond` can also be run directly on one or more conformers, without EnAn,
to explore a single rotation:

```bash
rotobond conformer.xyz -i 11 6 0 5 -a 180 --path-method gsm
```

For each conformer it performs

1. **topology analysis**: chemical bonds, frozen atoms and moving fragment;
2. **reactant optimisation**;
3. **path search**: scan (+ DyNEB), or SE-GSM;
4. writing of the TS guess, rotated product, path and energy profile.

No frequency calculation, TS optimisation or validation is performed: the
result is a **TS guess**, the highest point of the path. Unlike `rot8`, the
rotation angle is an input (`-a`, default 180°). See
[CLI tools](cli_tools.md#rotobond) and the [ChimeraX interface](chimerax.md).
