# Example 3: re-validating and re-analysing a finished run

The TS validation and the report can be repeated on a finished run, with
different criteria or conditions, **without repeating any calculation**.

## Stricter TS criteria

```bash
rot8_tscheck . -d 11 6 0 5 --torsional-threshold 1 --dgs-min 15
```

* `--torsional-threshold 1`: a TS is accepted if the 11–6–0–5 dihedral
  changes by more than 1° along the imaginary mode (default 3°);
* `--dgs-min 15`: the TS dihedral must be at least 15° away from every
  computed GS dihedral (default 10°).

`rot8_tscheck` re-validates every `step_*_TS/` directory, rewrites
`good_TS.xyz` and the imaginary-mode animations, and regenerates
`report_GS_TS.txt`. Use the same dihedral as the original run.

:::{tip}
Look at the reasons of the rejections in the output: TSs *dominated by*
another bond are rotations of other groups (methyl, CF₃, …); TSs too close to
a GS are optimisations that collapsed onto a minimum.
:::

## Report at another temperature

Barriers measured by dynamic NMR or by racemisation kinetics refer to a given
temperature. The thermochemistry is recomputed with the qRRHO treatment at
the requested conditions:

```bash
rot8_tscheck . -d 11 6 0 5 -T 333.15 -o tscheck_333K.txt
```

The report is written to `report_GS_TS.txt` (overwriting the previous one),
and the whole output, validation and report, to `tscheck_333K.txt`.

## Energies of a given protocol step

By default the report uses the last step of the protocol. To compare the
optimisation level with the single-point level of a two-step protocol:

```bash
rot8_tscheck . -d 11 6 0 5 --step 0
```

## Timing

```bash
rot8_timing .
rot8_timing . --detailed --json
```

The first command prints the wall time of each phase; `--detailed` adds the
sub-steps of the path search, `--json` exports the data.
