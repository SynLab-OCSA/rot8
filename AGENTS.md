# rot8 — Automated Rotational Barrier Search

## Entrypoints (from `pyproject.toml`)

- `rot8 <ensemble.xyz> --protocol P -d i j k l` — `rot8.main:main`
- `rotobond <input.xyz> -i j k l` — `rotobond.cli:main`
- `rot8_tscheck <workdir> -d i j k l [opzioni report...]` — TS check + GS/TS report (rimpiazza `rot8_report`)
- `rot8_timing <workdir> [--log rot8.out]` — `rot8.analysis.timing:main`

## Testing

```bash
pip install -r tests/requirements-test.txt
make check                         # ruff + pytest
pytest tests/ -v
pytest tests/unit/ -v              # unit only
pytest tests/integration/ -v       # integration only
pytest --cov=src tests/            # coverage
```

`tests/fixtures/` has test XYZ and protocol JSON. `tests/conftest.py` has shared fixtures (h2o, ethanol, mock logger, WorkflowSettings, tmp models dir).

Tests must not depend on `~/.rot8/models`: use the `aimnet_models_dir` fixture (sets `ROT8_MODELS_DIR` to a tmp dir with the default aimnet weights). Linter: `ruff` with `E9,F` only (config in `pyproject.toml`; `__init__.py` re-exports exempt). No typechecker or CI. VS Code uses conda (`.vscode/settings.json`). Docs: Sphinx via `.readthedocs.yaml`.

## Packages (`src/`)

- **`rot8/`** — orchestrator: CLI → dihedral consistency check → EnAn init opt → rotation loop (rotobond NEB + EnAn TS/prod opt) → final PCA → report
- **`rotobond/`** — standalone NEB: topology → reactant opt → two-phase DyNEB → TS extraction

Both installable as `pip install -e .` (setuptools, `pyproject.toml`).

## Protocol model

Single `--protocol` file drives all phases. Never modified; ephemeral copies per step directory:
- `mode="ts"` — injects `"ts": true`, `"no_prune": true` into every opt step
- `mode="frozen"` — each opt step → constrained (constraints `[i,j,k,l]`, `fmax` × 1.25) then TS step
- `mode="min"` — used as-is

`--freeze` uses frozen protocol. `--fix {atom,dihedral}` controls constraint type (default: `dihedral`).
`"constraints"` is a deliberate misspelling and must match exactly in protocol JSON.

Calculator engines: `aimnet`, `tblite`, `uma` via `CalculatorFactory`. Models in `~/.rot8/models/<engine>/` or `$ROT8_MODELS_DIR/<engine>/`. If `--engine`/`--method` omitted, values read from step 0 of protocol file.

## NEB quirks

- Two-phase DyNEB on a **single LBFGS**: Phase 1 (`climb=False`, `fmax=0.50`), Phase 2 (`climb=True` activated in-place, `fmax=0.15`)
- `--extend` adds one image between each original NEB image
- `threadpool_limits` (threadpoolctl): one worker per conformer, set per-job
- `--path-method {scan,neb,gsm}` (default `neb`; replaces `--no-neb` → `scan`). `gsm` = pyGSM SE-GSM driving the dihedral (`_run_gsm` in `rotobond/core/workflow.py`), optional dep: fork `SynLab-OCSA/pyGSM` as git submodule `pygsm/` (clone with `--recurse-submodules`, or `git submodule update --init`), install `pip install --no-deps -e pygsm` (its pyproject pulls `xtb`/`sphinx`; deps actually needed: `networkx six`). Fork branch `numpy2` makes pyGSM work on NumPy ≥ 2 (upstream master does not: `tostring`, 1×1-array → scalar). Drives all a-j-k-m torsions together (rigid rotation). Log in `conf_*/gsm.log`

## ensemble-analyzer integration

Local editable install: `pip install -e ~/Desktop/ensemble_analyzer`. **Private API usage** (fragile): `sys.argv` monkeypatched in `rot8/runners/enan.py:147`. Also imports `from ensemble_analyzer._parser_arguments import print_help_protocol, print_help_threshold` in `rot8/cli.py`. Don't refactor these.

## Logging

- `DEBUG=1` env var enables debug logging
- Custom multiprocess logging via `Manager().Queue()` + listener thread — terminated with `log_queue.put(None)`

## Miscellaneous

- `multiprocessing.set_start_method("spawn", force=True)` in `rot8/main.py` only
- Python ≥ 3.11: no backslashes inside f-string expressions (3.12+ only); `ruff check` catches it
- Optimization failures propagate (`track_optimization` re-raises); non-converged runs log a warning. Don't reintroduce silent "partial geometry" fallbacks
- `rot8 -o/--output` names the log file (default `rot8.out`)
- Gitignored: `*xyz` (except `tests/fixtures/*.xyz`), `*.out`, `conf_*/`, `last_protocol`, `*dat`, `*pickle`
