# Interactive TS guess in ChimeraX

When only a preliminary estimate of the TS of a given rotation is needed,
`rotobond` can be used from **UCSF ChimeraX** (1.8 or later) through a
standalone script distributed with Rot8,
`src/rot8/chimerax/chimerax_rotobond.py`.

The user picks the four atoms of the dihedral on the displayed model, chooses
the rotation angle, the path finder and the potential, and launches the
search. The current coordinates of the model are taken as a **single
conformer**.

:::{important}
This mode performs **only the path search** of one conformer: no
conformational ensemble, no EnAn optimisation, no frequency calculation and
no TS validation. The reported barrier is that of a **TS guess**. It is meant
for a fast, visual inspection of a rotation before running the full `rot8`
workflow.
:::

## How it works

ChimeraX never imports `rotobond` or the calculation engines: no MLIP or
tight-binding library has to be installed in the ChimeraX Python.

1. The whole model is exported, with its current coordinates, to
   `input.xyz` in a time-stamped run directory (default `~/rotobond_runs`).
2. `rotobond` is launched there as a subprocess of an **external Python
   interpreter**, the one in which Rot8 and the chosen engine are installed:

   ```bash
   python -c "from rotobond.cli import main; main()" input.xyz -i i j k l ...
   ```

3. The folder of the model weights is passed as `ENAN_MODELS_DIR`.
4. At the end of the run the results are read back and can be opened in
   ChimeraX.

Settings (interpreter, model folder, last parameters) are stored in
`~/.chimerax_rotobond.json`.

## Starting the tool

In the ChimeraX command line:

```text
open "/path/to/chimerax_rotobond.py"
rotobond
```

The first command opens the window and registers the ChimeraX command
`rotobond`, which reopens (or raises) it later.

## The window

The window has five tabs.

### Setup

Model, dihedral atoms and parameters.

* **Pick 4 atoms in order** records the next four clicked atoms as $i$, $j$,
  $k$, $l$.
* **Use current selection** takes exactly four selected atoms, but in model
  order.
* $i$–$j$, $j$–$k$ and $k$–$l$ must be bonded and $j$–$k$ must not belong to
  a ring; the current value of the dihedral is shown.
* The parameters are those of `rotobond`: angle, number of images, path
  method, engine and method, charge, multiplicity, solvent, CPU cores,
  `--fmax-ci`, `--fmax-prerelax`, `--extend`. Defaults: 180°, 6 images,
  `neb`, `tblite` GFN2-xTB.

```{figure} ../_static/chimerax_setup.png
:width: 100%
:alt: Setup tab

Setup tab, with the four atoms $i$–$j$–$k$–$l$ picked on
2-*tert*-butylbiphenyl and the parameters of the path search.
```

### Environment

* Absolute path of the external Python interpreter that contains `rotobond`
  and the chosen engine (common conda/miniforge installations are detected
  automatically).
* Folder of the model weights, passed as `ENAN_MODELS_DIR`
  (default `~/.ensemble_analyzer/models`).
* Extra environment variables, one `NAME=value` per line.
* A **test** button reports the engines and methods available in the chosen
  environment.

```{figure} ../_static/chimerax_environment.png
:width: 50%
:alt: Environment tab

Environment tab, with the external interpreter, the model folder and the
result of the environment test.
```

### Log

Live output of the run, which can be cancelled.

```{figure} ../_static/chimerax_log.png
:width: 80%
:alt: Log tab

Log tab during a run.
```

### Results

* Electronic barrier of the guess,
  $\Delta E^{\ddagger} = E(\mathrm{guess}) - E(\mathrm{reactant})$, in
  kcal mol⁻¹. The guess is the highest point of the path (`ts_opt.xyz`), not
  a verified TS.
* Energy profile along the path.
* Buttons to open the reactant, guess, product and path in ChimeraX.

```{figure} ../_static/chimerax_results.png
:width: 100%
:alt: Results tab

Results tab after a GFN2-xTB scan-only run, with the electronic barrier of the
TS guess, the energy profile and the buttons that open the optimised
structures.
```

### Help

Summary of the conventions.
