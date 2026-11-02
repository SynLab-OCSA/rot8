# Example 2: Multi-conformer ensemble with --freeze

This example demonstrates a full orchestrator run with the `--freeze` flag on a
multi-conformer ensemble. The frozen dihedral constraint ensures that each TS
optimization starts from precisely the NEB geometry.

## Setup

Prepare an ensemble of three butane conformers in `butane.xyz`:

```text
14
Butane anti
C         -1.000000        0.000000        0.000000
C          0.000000        0.000000        0.000000
C          1.500000        0.000000        0.000000
C          2.500000        0.000000        0.000000
H         -1.390000       -0.890000        0.500000
...
14
Butane gauche+
...
14
Butane gauche-
...
```

Create `protocol.json` with two steps — geometry optimisation with frequencies
followed by a single-point energy:

```json
{
    "0": {
        "calculator": "aimnet",
        "functional": "aimnet2_wb97m_d3_0.pt",
        "opt": true,
        "freq": true,
        "fmax": 0.05
    },
    "1": {
        "calculator": "aimnet",
        "functional": "aimnet2_wb97m_d3_0.pt"
    }
}
```

## Run

The C–C–C–C dihedral uses atoms 1-2-3-4 (0-based). Butane has an sp³–sp³
central bond, so the angle step is 120°.

```bash
rot8 butane.xyz --protocol protocol.json -d 1 2 3 4 \
    --freeze --engine aimnet --cpu 8 -im 8
```

## What --freeze changes

Without `--freeze`, the TS optimisation is a single step with `"ts": true`.
With `--freeze`, each optimisation step in the protocol is split into two:

```
Original protocol step 0 (opt + freq)
  → Constrained step (freeze dihedral, fmax × 1.25)
  → TS step (ts: true, original fmax)

Original protocol step 1 (single point)
  → Left unchanged
```

The frozen protocol is written to `protocol_frozen.json` inside each TS
directory.

## Report with --freeze

The report generator auto-maps step indices through the frozen protocol:

- An `opt` step at index N maps to TS index `N + preceding_opts + 1`.
- A non-opt step maps to TS index `N + preceding_opts`.

This allows comparing the same protocol step across different functionals or
methods in benchmarking scenarios.
