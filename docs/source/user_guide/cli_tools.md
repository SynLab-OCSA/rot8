# CLI tools

rot8 provides four command-line entry points:

| Command        | Entry point                    | Description                                        |
|----------------|--------------------------------|----------------------------------------------------|
| `rot8`         | `rot8.main:main`              | Orchestrator. Full ensemble rotational barrier scan |
| `rotobond`     | `rotobond.cli:main`           | Standalone NEB barrier search on a single conformer |
| `rot8_tscheck` | `rot8.analysis.ts_cli:main`   | TS check + GS/TS report for completed rot8 workdirs |
| `rot8_timing`  | `rot8.analysis.timing:main`   | Timing breakdown of a rot8 run                      |

## rot8 — orchestrator

```bash
rot8 <ensemble.xyz> --protocol <protocol.json> -d <i> <j> <k> <l> [options]
```

### Positional arguments

| Argument       | Description                                    |
|----------------|------------------------------------------------|
| `ensemble.xyz` | Multi-frame XYZ file with input conformers      |

### Required options

| Option                  | Description                                      |
|-------------------------|--------------------------------------------------|
| `--protocol` `-p`       | Protocol JSON file defining all calculation steps |
| `-d i j k l`           | Dihedral atom indices (0-based)                   |

### Optional options

| Option                 | Default       | Description                                    |
|------------------------|---------------|------------------------------------------------|
| `--freeze`             | `False`       | Use constrained + TS two-step protocol         |
| `-im` `--images`       | `6`           | Number of NEB intermediate images              |
| `--extend`             | `False`       | Add one image between each NEB image           |
| `--engine`             | `aimnet`      | Calculator engine (`aimnet`, `tblite`, `uma`, `fairchem`, `mace`) |
| `--method`             | *(auto)*      | Engine-dependent method/weights file           |
| `--task`               | *(model)*     | UMA/FAIRChem task or MACE head                 |
| `--charge`             | `0`           | Molecular charge                               |
| `-m` `--mult`          | `1`           | Spin multiplicity                              |
| `-s` `--solvent`       | `""`          | Solvent model (engine-dependent)               |
| `-T` `--temperature`   | `298.15`      | Temperature [K]                                |
| `-P` `--pressure`      | `1.0`         | Pressure [atm]                                 |
| `--linear`             | `False`       | Treat molecule as linear                       |
| `--alpha`              | `auto`        | Dihedral angle step [degrees]                  |
| `--cut-off`            | `auto`        | Dihedral tolerance for clustering              |
| `--exclude-H`          | `False`       | Exclude hydrogen atoms from constraints        |
| `--fmax-ci`            | `0.15`        | CI phase force convergence [eV/Å]              |
| `--fmax-prerelax`      | `0.50`        | Pre-relaxation force convergence [eV/Å]        |
| `--torsional-threshold`| `3.0`         | TS check: min j-k dihedral change along the imaginary mode [°] |
| `--no-dominance`       | `False`       | TS check: keep TS whose mode twists another bond more than j-k |
| `--max-imag`           | `1`           | TS check: max imaginary frequencies (`0` disables) |
| `--dgs-min`            | `10`          | TS check: min distance from computed GS dihedrals [°] (`0` disables) |
| `--cpu`                | `8`           | Maximum total CPUs                             |
| `--min-cpu`            | `4`           | Maximum CPUs per NEB job                       |
| `-o` `--output`        | `rot8.out`    | Log file                                       |
| `--disable-color`      | `False`       | Disable colored log output                     |

## rotobond — standalone NEB

```bash
rotobond <input.xyz> -i <j> <k> <l> [options]
```

### Positional arguments

| Argument     | Description                              |
|--------------|------------------------------------------|
| `input.xyz`  | Single-conformer XYZ file                |

### Required options

| Option            | Description                              |
|-------------------|------------------------------------------|
| `-i j k l`       | Dihedral atom indices (0-based)          |

### Optional options

| Option                 | Default       | Description                              |
|------------------------|---------------|------------------------------------------|
| `-a` `--angle`         | `180`         | Rotation angle [degrees]                 |
| `-im` `--images`       | `6`           | Number of NEB intermediate images        |
| `--extend`             | `False`       | Add one image between each NEB image     |
| `--engine`             | `aimnet`      | Calculator engine                        |
| `--method`             | *(auto)*      | Engine-specific method/weights file      |
| `--task`               | *(model)*     | UMA/FAIRChem task or MACE head           |
| `--charge`             | `0`           | Molecular charge                         |
| `-m` `--mult`          | `1`           | Spin multiplicity                        |
| `-s` `--solvent`       | `""`          | Solvent model                            |
| `--fmax-ci`            | `0.15`        | CI phase force convergence [eV/Å]        |
| `--fmax-prerelax`      | `0.50`        | Pre-relaxation force convergence [eV/Å]  |
| `--cpu`                | `8`           | Maximum total CPUs                       |
| `--min-cpu`            | `4`           | Maximum CPUs per NEB job                 |

## rot8_tscheck — TS check + report generator

```bash
rot8_tscheck <workdir> -d <i> <j> <k> <l> [options]
```

Re-validates the TS conformers in every `step_*_TS/` directory, deactivates
the invalid ones, then regenerates `report_GS_TS.txt`. A TS conformer is kept
only if:

- it has an imaginary frequency below −20 cm⁻¹, and at most `--max-imag` of them
  (higher-order saddle points are excluded);
- along that mode the j–k dihedral changes by more than `--torsional-threshold`;
- j–k is the bond that twists most along the mode (otherwise the mode belongs to
  another rotor, e.g. a methyl or a PPh₂; disable with `--no-dominance`);
- its i–j–k–l dihedral is farther than the hybridization threshold (or
  `--gs-threshold`) from the idealized GS references, and farther than
  `--dgs-min` from the dihedral of every computed GS conformer (`step_*_GS/`):
  otherwise the TS optimization fell back onto a minimum.

`rot8` applies the same check at the end of the rotation loop. To reproduce the
behaviour before these criteria: `--no-dominance --max-imag 0 --dgs-min 0`.

### Positional arguments

| Argument  | Description                              |
|-----------|------------------------------------------|
| `workdir` | rot8 working directory to analyse        |

### Optional options

| Option | Default | Description |
|--------|---------|-------------|
| `-d I J K L` | *(required)* | Dihedral atom indices (0-based) |
| `--gs-threshold` | *per hybridization* | Single override for the GS-proximity threshold [°] |
| `--torsional-threshold` | `3.0` | Minimum dihedral change for a mode to count as torsional [°] |
| `--no-dominance` | `False` | Keep TS whose imaginary mode twists another bond more than j–k |
| `--max-imag` | `1` | Max imaginary frequencies below −20 cm⁻¹ (`0` disables) |
| `--dgs-min` | `10` | Min distance from every computed GS dihedral [°] (`0` disables) |
| `-o` `--output` | *stdout* | Write console output to a file |
| `-T` `--temperature` | `298.15` | Temperature for Boltzmann weighting [K] |
| `--step` | *(last)* | Protocol step index to use for energies |
| `--pressure` | `101.325` | Pressure for thermochemistry [kPa] |
| `--cut-off` | `100` | qRRHO cut-off frequency [cm⁻¹] |
| `--alpha` | `4` | qRRHO damping exponent |
| `--linear` | `False` | Molecule is linear |
| `--mult` | `1` | Spin multiplicity for electronic entropy |

## rot8_timing — timing breakdown

```bash
rot8_timing [workdir] [--detailed] [--json] [--log rot8.out]
```

Parses the rot8 log in `workdir` and prints the time spent in each phase.
