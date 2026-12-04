# Example 4: one conformer with `rotobond`

`rotobond` explores the rotation of single conformers, without EnAn
optimisations, frequency calculations or TS validation. It is useful to
inspect a rotation before a full `rot8` run, or to compare path finders and
potentials on the same structure.

## Run

```bash
rotobond conformer.xyz -i 11 6 0 5 -a 180 --path-method gsm \
     --engine aimnet --method aimnet2_wb97m_d3_0.pt
```

Unlike `rot8`, the rotation angle is an input (`-a`, default 180°). Every
conformer of `conformer.xyz` gets its own `conf_NNN/` directory.

## Comparing path finders

```bash
for pm in scan neb gsm; do
    mkdir -p $pm && cp conformer.xyz $pm/ && cd $pm
    rotobond conformer.xyz -i 11 6 0 5 -a 180 --path-method $pm \
             --engine tblite --method GFN2-xTB --cpu 4
    cd ..
done
```

Each `conf_000/` contains the optimised reactant (`reactant_opt.xyz`), the TS
guess (`ts_opt.xyz`), the rotated product (`product_opt.xyz`) and the path:

| Path finder | Path files |
|-------------|------------|
| `scan` | `initial_path.xyz` |
| `neb` | `initial_path.xyz`, `converged_MEP.xyz`, `converged_MEP.png`, `NEB_converged.dat` |
| `gsm` | `opt_converged_000.xyz` (pyGSM string, Molden format), `gsm.log` |

The log reports the energy of the optimised reactant and, for each job, the
energy of the TS guess (`[JOB N] CONVERGED. TS Energy: … eV`); their
difference is the electronic barrier of the guess,
$\Delta E^{\ddagger} = E(\mathrm{guess}) - E(\mathrm{reactant})$
(1 eV = 23.06 kcal mol⁻¹).

:::{note}
The guess is the highest point of the path, not a verified TS. For barriers
to be compared with experiment, run `rot8` on the whole ensemble.
:::

## Interactive alternative

The same calculation can be launched from UCSF ChimeraX, picking the four
atoms on the model and opening the results directly in the viewer
([ChimeraX](../user_guide/chimerax.md)).
