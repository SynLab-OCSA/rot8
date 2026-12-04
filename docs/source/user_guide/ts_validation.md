# Transition-state validation

A saddle-point optimisation can converge onto the wrong structure: a
higher-order saddle point, the TS of another soft rotor (methyl, CF₃, PPh₂,
…), or back onto a minimum. Once the rotation loop is complete, every
optimised TS is therefore validated by analysing the normal mode of its
imaginary frequency. Together, the criteria confirm the rotational nature of
the TS about the target bond $j$–$k$.

## Criteria

A TS conformer is kept only if **all** of the following hold.

1. **One imaginary frequency.** The conformer has an imaginary frequency below
   −20 cm⁻¹, and at most `--max-imag` of them (default 1): higher-order saddle
   points are discarded. `--max-imag 0` disables the check on their number.
2. **Torsional mode.** The geometry is displaced by ±0.4 Å along the
   (normalised Cartesian) imaginary mode. The change of the dihedral angles
   $x$–$j$–$k$–$y$ ($x$, $y$ neighbours of $j$ and $k$) between the two
   displaced geometries must exceed `--torsional-threshold` (default 3°).
3. **Dominance.** The $j$–$k$ torsion must be the one that changes **most**
   along the mode, among all the bonds of the molecule. Otherwise the mode
   belongs to another rotor and the TS is rejected. `--no-dominance` disables
   the check.
4. **Far from the ground states.** The $i$–$j$–$k$–$l$ dihedral of the TS must
   be
   * far from the idealised GS references of the bond type, and
   * farther than `--dgs-min` (default 10°) from the dihedral of **every**
     GS conformer computed along the loop (`0` disables this check);

   otherwise the TS optimisation collapsed onto a minimum.

| Bond | Idealised GS dihedrals | Threshold |
|------|------------------------|-----------|
| sp²–sp² | 90°, 270° | 10° |
| sp²–sp³ | 30°, 90°, 150°, 210°, 270°, 330° | 2° |
| sp³–sp³ | 60°, 180°, 300° | 15° |

`rot8_tscheck --gs-threshold` replaces the hybridisation-dependent threshold
with a single value.

## Outputs

For every TS directory `step_NNN_ang_A_TS/`:

* `good_TS.xyz`: the validated conformers;
* `imag_mode_conf_N.xyz`: an animation of the imaginary mode of each valid
  TS, to be opened in any molecular viewer;
* `.checkpoint_filtered.json`: a copy of the EnAn checkpoint in which the
  rejected conformers are deactivated, so that they do not enter the report.
  The validation never modifies `checkpoint.json`, so a run can be
  re-validated with stricter or looser criteria.

The log reports, for each conformer, the imaginary frequency, the dihedral
change along the mode, the dominant bond and the reason of a rejection.

## Re-validating a finished run

The thresholds can be changed **without repeating any calculation** with
`rot8_tscheck`, which re-applies the validation to every `step_*_TS/`
directory and regenerates the report:

```bash
rot8_tscheck . -d 11 6 0 5 --torsional-threshold 1 --dgs-min 15
```

See [CLI tools](cli_tools.md#rot8_tscheck) and
[Example 3](../tutorials/example_3.md).

:::{tip}
If many candidates are rejected because their dihedral lies too close to a GS,
the saddle-point optimisations are collapsing onto minima: try `--freeze`,
or a path finder that gives better guesses (`neb`, `gsm`).
:::
