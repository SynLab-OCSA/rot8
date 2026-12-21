# Changelog

All notable changes to this project will be documented in this file.
Versions follow the git release tags (no "v": 1.0.0).


## [1.1.0] - Unreleased

### Added
- `-v` / `--version` for `rot8` and `rotobond`. Between releases the version is
  `X.Y+1.0.devN` (N = commits after the last tag), e.g. `1.1.0.dev3`.

- `--ts-mode`: ORCA TS optimisations follow the rotating dihedral (`TS_Mode {D i j k l}`)
  instead of the lowest Hessian eigenmode, which could belong to another soft motion.
- `--recalc-hess N`: ORCA TS optimisations recompute the exact Hessian every N cycles.
- ORCA as path-search engine (`--engine orca --method <functional> --basis <basis>`,
  optional `--add-input`) in `rot8` and `rotobond`, through the EnAn calculator:
  scan, DyNEB and SE-GSM on the DFT surface (e.g. B3LYP relaxed scan + TS optimisation).

### Fixed
- `rot8 --engine orca`: the dihedral-consistency correction built ORCA without `--basis`,
  `--cpu`, `--add-input` and `EnGrad` (input `! <functional> None nopop`), so every flipped
  conformer failed with ORCA exit status 4 and was discarded. It now uses the same calculator
  as the path search, running in `dihedral_correction/orca`.
- A path search that breaks a bond of the reactant (in the TS guess or the product) is now a
  failure for that conformer, instead of handing a fragmented molecule to the TS optimisation
  and to the next rotation step (e.g. SE-GSM opening the ring of roussel/Me with UMA).
- SE-GSM with no torsion to drive (atom j or k without other bonded neighbours) stops with a
  clear error instead of running pyGSM with empty driving coordinates.

### Changed
- README for PyPI: `pip install rot8`, ensemble-analyzer from PyPI, absolute logo URL.


## [1.0.0] - 2026-12-04

### Added
- First release on PyPI: version from the git tag (setuptools-scm), CI on `bleed` and `main`, publication to PyPI when a GitHub Release is published.
