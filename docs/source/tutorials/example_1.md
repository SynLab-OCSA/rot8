# Example 1: Ethanol C–C bond rotation

This example performs a full rotational barrier scan on ethanol, rotating the
C–C bond with AIMNet2.

## Setup

```bash
mkdir ethanol_rot8 && cd ethanol_rot8
```

Create `ethanol.xyz` with a single conformer:

```text
9
Ethanol C-C rotation
C         -0.050000        0.000000        0.000000
C          1.459000        0.000000        0.000000
O         -0.530000        1.278000        0.000000
H         -0.410000       -0.530000        0.889000
H         -0.410000       -0.530000       -0.889000
H          1.829000       -0.520000        0.889000
H          1.829000       -0.520000       -0.889000
H          1.829000        1.020000        0.000000
H         -0.210000        1.730000        0.000000
```

Create `protocol.json`:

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
        "functional": "aimnet2_wb97m_d3_0.pt",
        "comment": "Single-point energy"
    }
}
```

## Run

The ethanol C–C bond uses atoms 0-1-2-3 for the dihedral (C–C–O–H). The
central C–C bond is sp³–sp³, so the step is 120°.

```bash
rot8 ethanol.xyz --protocol protocol.json -d 0 1 2 3 -im 4 --cpu 4
```

## Expected output

The run creates the following structure:

```
ethanol_rot8/
├── step_000_GS/
│   └── checkpoint.json
├── step_001_ang_120_rot/
│   ├── conf_000/
│   ├── all_CI_structures.xyz
│   └── all_Prod_structures.xyz
├── step_001_ang_120_TS/
│   ├── checkpoint.json
│   └── good_TS.xyz
├── step_001_ang_120_GS/
│   └── checkpoint.json
├── step_002_ang_240_rot/
│   ...
├── final_pca/
├── report_GS_TS.txt
└── rot8.out
```

## Report

The report shows:

- **GS energies**: ~0.0 kcal/mol (minimum), ~0.8 kcal/mol (other conformers)
- **TS barriers**: ~3.5–4.0 kcal/mol for the C–C rotation
- **Boltzmann-weighted averages**: populations dominated by the lowest-energy
  conformer
