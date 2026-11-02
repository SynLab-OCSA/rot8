# Quickstart

This tutorial walks through a complete rot8 run, from setup to report
generation, using a small organic molecule.

## Prerequisites

- A working Python environment with rot8 installed
- Model weights for your chosen ML engine (or a functional QM program for
  ensemble-analyzer)
- An input ensemble XYZ file and a protocol JSON file

## 1. Prepare your files

### Ensemble XYZ file

Create a multi-frame XYZ file with your conformers. Each frame must have a
comment line (typically blank or with energy information):

```text
12
comment line 1
C         -0.500000        0.000000        0.000000
C          0.500000        0.000000        0.000000
H         -1.000000        0.000000        0.890000
...
12
comment line 2
C         -0.450000        0.100000        0.050000
...
```

### Protocol file

Create `protocol.json`:

```json
{
    "0": {
        "calculator": "aimnet",
        "functional": "aimnet2_wb97m_d3_0.pt",
        "opt": true,
        "freq": true,
        "fmax": 0.05
    }
}
```

## 2. Run rot8

```bash
rot8 ensemble.xyz --protocol protocol.json -d 1 2 3 4 \
    -a 120 -im 6 --engine aimnet --cpu 8
```

This scans the dihedral 1-2-3-4 with 120° steps, using 6 NEB images per step
and AIMNet2 as the calculator.

## 3. Monitor the run

rot8 logs progress to the console and to `rot8.out`. Key phases are colour-
coded:

- `[STARTUP]` — initial configuration
- `[INIT_OPT]` — initial ground-state optimization
- `[ROTATION]` — NEB rotation steps
- `[TS_OPT]` — transition state optimization
- `[TS_CHECK]` — transition state validation
- `[PCA]` — principal component analysis
- `[REPORT]` — report generation

## 4. Generate report

After the run completes, the report is automatically written to
`report_GS_TS.txt`. To regenerate it later:

```bash
rot8_tscheck . -d <i> <j> <k> <l>
```

## 5. View results

The key output files:

| File | Description |
|------|-------------|
| `report_GS_TS.txt` | Full barrier report |
| `step_*_TS/good_TS.xyz` | Validated TS structures |
| `step_*_TS/final_ensemble.xyz` | TS optimization results |
| `step_*_GS/final_ensemble.xyz` | Product optimization results |
| `final_pca/clustered.xyz` | PCA-clustered structures |
| `rot8.out` | Detailed run log |
