# Theoretical Background

## Nudged Elastic Band (NEB)

The Nudged Elastic Band method finds the minimum energy path (MEP) between two
known minima: the reactant and product geometries. A chain of **images**
(intermediate molecular geometries) is connected by spring forces and relaxed
perpendicular to the path.

### Two-phase DyNEB

rot8 implements a **two-phase Doubly Nudged Elastic Band (DyNEB)** on a single
LBFGS optimizer:

1. **Phase 1 — Pre-relaxation** (`climb=False`, loose convergence): the
   entire band relaxes with no climbing image, bringing all images close to
   the MEP. Convergence criterion: `fmax_prerelax` (default 0.50 eV/Å).
2. **Phase 2 — Climbing Image** (`climb=True`, tight convergence): the
   climbing image (CI) flag is activated **in-place** on the same optimizer.
   The image with the highest energy is driven uphill along the band to the
   saddle point. Convergence criterion: `fmax_ci` (default 0.15 eV/Å).

This approach avoids the overhead of two separate optimizer instances and
ensures smooth transition between phases.

## Dihedral consistency

The orchestrator performs a **dihedral consistency check** on the input
ensemble before starting the workflow:

1. **Hybridization classification**: the central bond atoms are classified by
   steric number (σ bonds + VSEPR lone pairs) to determine the bond type,
   dihedral tolerance, and expected rotation step:

   - sp³–sp³ (both steric number 4): 60° tolerance, 120° step
   - sp³–sp² (one 4, one 3): 30° tolerance, 60° step
   - sp²–sp² (both steric number 3): 90° tolerance, 180° step
   - sp–sp (both steric number 2): 120° tolerance, 180° step

2. **Circular clustering**: dihedral angles are clustered on a circle using the
   tolerance to determine whether multiple conformers share the same rotamer
   state.

3. **Filtering and correction**: conformers outside tolerance are either
   filtered out or corrected via Rodrigues rotation with constrained
   relaxation.

## Transition State validation

The `TSChecker` validates that each TS structure found by the NEB has a
genuine torsional imaginary mode:

1. Extract the most significant imaginary frequency and its normal mode
   displacement vector.
2. Compute the Rodrigues rotation axis vector for atoms on both sides of the
   dihedral bond.
3. Compute the overlap between the normal mode displacement and the Rodrigues
   direction.
4. Score:
   - **Torsional strength**: the mean overlap on one fragment should be
     opposite in sign to the mean overlap on the other fragment.
   - **Directional consistency**: the angular deviation from ideal torsional
     motion.

A TS is marked as valid when the score exceeds a threshold, indicating the
imaginary mode genuinely corresponds to rotation around the target bond.

## qRRHO thermochemistry

rot8 recomputes thermochemical corrections using the **quasi-Rigid Rotor
Harmonic Oscillator (qRRHO)** approximation by Grimme. This method:

- Treats low-frequency vibrational modes (below 100 cm⁻¹) as a free rotor
  rather than a harmonic oscillator to avoid the well-known breakdown of the
  harmonic approximation for soft torsional modes.
- Smoothens the transition between rotor and harmonic regimes with a damping
  function.

The qRRHO correction is applied via the ensemble-analyzer's `rrho` module to
obtain Gibbs free energies, enthalpies, and entropies at the specified
temperature and pressure.
