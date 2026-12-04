# Example 1: a biaryl with AIMNet2

The rotation of an *ortho*-substituted biphenyl (sp²–sp² axis) computed
entirely with an MLIP: AIMNet2 drives both the path search and the
optimisations, with the scan-only path finder. This is the fastest setup and
is suited to the screening of many compounds.

## Setup

`protocol_aimnet.json`:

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

In `ensemble.xyz`, atoms 6 and 0 are the two carbon atoms of the biaryl axis,
11 and 5 two *ortho* carbon atoms on either side.

## Run

```bash
rot8 ensemble.xyz --protocol protocol_aimnet.json -d 11 6 0 5 \
     --path-method scan --cpu 16
```

## What happens

1. The bond 6–0 is classified as sp²–sp²: tolerance 90°, rotation step 180°.
2. Conformers whose 11–6–0–5 dihedral lies in the other configuration about
   the axis are rotated back; the ensemble is optimised (`step_000_GS/`).
3. Two rotation steps, of 180° each, cover the full turn:

   ```text
   step_001_ang_180_rot/  step_001_ang_180_TS/  step_001_ang_180_GS/
   step_002_ang_360_rot/  step_002_ang_360_TS/
   ```

   For an *ortho*-substituted biaryl the two steps sample the two planar TSs,
   in which the *ortho* substituent passes the other ring on one side or the
   other.
4. The TSs are validated, the ensembles clustered and the report written.

## Reading the barrier

In `report_GS_TS.txt`, the summary table lists the Boltzmann-weighted
averages of every ensemble. The barrier of the lowest-energy pathway is

$$
\Delta H^{\ddagger} = \min\left(H_{\mathrm{TS},180}, H_{\mathrm{TS},360}\right) - \min\left(H_{\mathrm{GS},0}, H_{\mathrm{GS},180}\right),
$$

converted from Eh to kcal mol⁻¹ (× 627.51). The double-entry tables give the
same differences directly for every pair of ensembles.

:::{tip}
For more accurate barriers, replace `--path-method scan` with
`--path-method gsm` (requires pyGSM, [Installation](../installation.md)).
:::
