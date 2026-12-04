# Example 2: DFT protocol with an MLIP path search

The TS guesses are generated with UMA, whereas geometries and frequencies are
computed at the r²SCAN-3c level and the electronic energies are refined with
$\omega$B97X-D4rev/def2-QZVPP single points. This is the setup of the DFT
references of the Rot8 benchmark.

## Setup

`protocol_dft.json`:

```json
{
    "0": {"functional": "r2SCAN-3c", "opt": true, "freq": true},
    "1": {"functional": "wB97X-D4rev", "basis": "def2-QZVPP",
          "read_orbitals": "0"}
}
```

Both steps run with ORCA (the default `calculator`), configured as described
in the Ensemble Analyzer documentation. The zero-point, thermal and entropic
corrections of step 1 come from the r²SCAN-3c frequencies of step 0.

## Run

```bash
rot8 ensemble.xyz --protocol protocol_dft.json -d 11 6 0 5 \
     --engine uma --method uma-s-1p2.pt --freeze --cpu 44
```

* `--engine uma --method uma-s-1p2.pt`: the protocol contains no MLIP, so the
  path-search calculator is set explicitly (the UMA checkpoint must be in
  `models/uma/`).
* `--freeze`: every TS optimisation is preceded by a constrained
  optimisation with the dihedral frozen, which makes the DFT saddle-point
  searches more robust.

## The TS protocol

In each `step_NNN_ang_A_TS/` directory Rot8 writes `protocol_frozen.json`:

```json
{
    "0": {"functional": "r2SCAN-3c", "opt": true, "freq": true,
          "constraints": [[11, 6, 0, 5]], "fmax": 0.0625},
    "1": {"functional": "r2SCAN-3c", "opt": true, "freq": true,
          "ts": true, "maxiter": 1000, "no_prune": true},
    "2": {"functional": "wB97X-D4rev", "basis": "def2-QZVPP",
          "read_orbitals": "0"}
}
```

The single-point step is unchanged. Without `--freeze`, `protocol_ts.json`
only adds `"ts": true` and `"no_prune": true` to step 0
([Protocol](../user_guide/protocol.md#protocol-modifications)).

:::{note}
Steps are renumbered, but the single-point step is copied unchanged: its
`read_orbitals` still points to step `"0"`, which is now the constrained
optimisation. The orbitals are only used as the SCF guess.
:::

## Variants

* `--fix atom` freezes the four atoms of the dihedral instead of the
  dihedral itself.
* `--path-method gsm` or `neb` give TS guesses closer to the DFT saddle
  points, which mainly increases the fraction of molecules for which the
  DFT TS optimisations converge.
