# Quickstart

This tutorial runs the complete workflow on the conformational ensemble of an
atropisomeric compound, with AIMNet2 for both the path search and the
optimisations.

## Prerequisites

1. Rot8 installed, with the AIMNet2 model `aimnet2_wb97m_d3_0.pt` in
   `~/.ensemble_analyzer/models/aimnet/` ([Installation](../installation.md)).
2. `ensemble.xyz`: the conformers of the molecule in a multi-frame XYZ file
   (e.g. from CREST, GOAT or RDKit). The first conformer defines the reference
   configuration about the axis.

## Step 1: check the setup

```bash
rotobond --help
```

The help of `--engine` lists the engines and models that were found.

## Step 2: choose the dihedral

Identify the four atoms $i$–$j$–$k$–$l$ of the dihedral angle, where $j$–$k$
is the rotating bond and $i$, $l$ are substituents of $j$ and $k$. Indices
are **0-based**: subtract 1 from the numbering of viewers that count from 1
(GaussView, Avogadro, ChimeraX serial numbers).

:::{tip}
The ChimeraX interface ([ChimeraX](../user_guide/chimerax.md)) shows the
dihedral value of the picked atoms and checks that $j$–$k$ is a rotatable
bond.
:::

## Step 3: define the protocol

Create `protocol.json`:

```json
{
    "0": {
        "calculator": "aimnet",
        "functional": "aimnet2_wb97m_d3_0.pt",
        "opt": true,
        "freq": true
    }
}
```

The path search uses the same model, taken from the first optimisation step.

## Step 4: run

```bash
rot8 ensemble.xyz --protocol protocol.json -d 11 6 0 5 --cpu 8
```

Rot8 optimises the ensemble, rotates the dihedral through a full turn, with a
step that follows from the hybridisation of $j$ and $k$, validates the TSs and
writes the report. The progress is written to `rot8.out`.

## Step 5: read the results

* `report_GS_TS.txt`: energies of every conformer, Boltzmann-weighted averages
  and minima of every ensemble, TS − GS tables
  ([Output files](../user_guide/output.md)).
* `all_GS.xyz`, `all_TS.xyz`: all GS and validated TS structures.
* `step_*_TS/imag_mode_conf_N.xyz`: animations of the imaginary modes.

Compare $\Delta H^{\ddagger}$ with experimental barriers and use it to assign
the LaPlante class ([Theoretical Background](../theory.md)).
