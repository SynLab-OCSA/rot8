# Example 3: Standalone rotobond + benchmarking

This example uses `rotobond` directly to scan a single conformer, then
benchmarks different calculator engines on the same system.

## Standalone NEB

```bash
rotobond input.xyz -i 1 2 3 4 -a 180 -im 6 --engine tblite --method GFN2-xTB
```

This runs a single rotational barrier:

1. Topology analysis of the dihedral.
2. Reactant optimisation with BFGS.
3. Image path construction (6 intermediates).
4. Two-phase DyNEB (pre-relax + climbing image).
5. TS extraction and MEP plot (`mep.png`).

Output files:

```
conf_000/
├── mep.png                # MEP energy profile
├── neb_trajectory.xyz     # Full NEB trajectory
└── ts.xyz                 # Extracted TS structure
all_CI_structures.xyz      # All climbing-image TS structures
all_Prod_structures.xyz    # All product structures
```

## Benchmarking engines

Create a helper script to compare engines:

```bash
#!/bin/bash
METHODS=("aimnet:aimnet2_wb97m_d3_0.pt" "tblite:GFN2-xTB" "uma:fairchem.pt")
for entry in "${METHODS[@]}"; do
    ENGINE="${entry%%:*}"
    METHOD="${entry##*:}"
    echo "=== $ENGINE / $METHOD ==="
    rotobond input.xyz -i 1 2 3 4 -a 180 -im 6 \
        --engine "$ENGINE" --method "$METHOD" --cpu 4 \
        -o "bench_${ENGINE}.out"
done
```

## Comparing results

The report generator can use the same protocol step index across different
methods:

```bash
rot8_tscheck benchmark_workdir -d <i> <j> <k> <l> --step 0
```

This extracts energy from protocol step 0 for both GS and TS, allowing a
consistent comparison of barrier heights across different functionals without
the step-index mismatch that would occur if TS protocols had different
lengths.
