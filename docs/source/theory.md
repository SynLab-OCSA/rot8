# Theoretical Background

Rot8 automates the computation of rotational barriers about a single bond on
the **whole conformational ensemble** of both the ground state (GS) and the
transition state (TS). This section describes the chemical problem and the
models implemented in the workflow.

## 1. Atropisomerism and rotational barriers

Atropisomerism is a form of axial chirality that arises from hindered rotation
about a $\sigma$ bond: the two stereoisomers can be isolated when their
interconversion is slow enough. The rate of interconversion is set by the
rotational free-energy barrier through the Eyring equation,

$$
k_{\mathrm{rot}} = \frac{k_\mathrm{B} T}{h}\, e^{-\Delta G^{\ddagger}_{\mathrm{rot}}/RT}.
$$

According to the classification of LaPlante and co-workers, atropisomers fall
in three classes:

| Class | $\Delta G^{\ddagger}_{\mathrm{rot}}$ (kcal mol⁻¹) | Behaviour |
|-------|------------------------------------------|-----------|
| 1 | < 20 | interconvert within seconds at room temperature; treated as rapidly equilibrating conformers |
| 2 | ≈ 20–30 | stereochemical integrity may be lost during manufacturing, storage or administration |
| 3 | > 30 | configurationally stable for years; can be developed as single stereoisomers |

In the Rot8 benchmark, computed barriers are assigned to the classes with
thresholds of 20.9 and 30.0 kcal mol⁻¹, the former corresponding to a
racemisation half-life of 1 min at 37 °C.

### Why the ensemble matters

Flexible molecules exist as mixtures of conformers that differ in the
arrangement of substituents remote from the stereogenic axis. These conformers
can have substantially different torsional profiles, and therefore different
barriers and predicted classes. In scaffolds with several stereogenic elements
the asymmetry of the framework may also give rise to several TSs, only some of
which are kinetically relevant. Rot8 therefore follows **every** conformer
along the rotation and refines both GS and TS ensembles.

## 2. Classification of the rotating bond

The user supplies the dihedral angle $i$–$j$–$k$–$l$; the rotating bond is
$j$–$k$. The hybridisation of $j$ and $k$ is assigned from their **steric
numbers** ($\sigma$ bonds + VSEPR lone pairs), with a geometric override that
treats planar three-coordinate centres as sp². The bond type fixes two
quantities:

* the **tolerance** used to decide whether two conformers share the same
  configuration about the axis;
* the **rotation step** $\Delta\theta$, i.e. the angle between two consecutive
  minima of the torsional profile. The full turn is covered in
  $360^\circ/\Delta\theta$ steps.

| Bond | Tolerance | $\Delta\theta$ | Steps per turn |
|------|-----------|----------------|----------------|
| sp²–sp² | 90° | 180° | 2 |
| sp²–sp³ | 30° | 60° | 6 |
| sp³–sp³ | 60° | 120° | 3 |

The rotation step is **not an input**: it always follows from this
classification.

## 3. The moving fragment

The moving fragment is the set of atoms connected to $k$ once the central
$j$–$k$ bond is removed (breadth-first search from $k$ that never crosses $j$).
A bond that belongs to a ring has no separable fragment and cannot be rotated.
Geometric rotations of the fragment about the $j$–$k$ axis use **Rodrigues'
rotation formula**: for a unit axis $\hat{\mathbf{u}}$ and an angle $\theta$,

$$
\mathbf{r}' = \mathbf{r}\cos\theta + (\hat{\mathbf{u}}\times\mathbf{r})\sin\theta
+ \hat{\mathbf{u}}\,(\hat{\mathbf{u}}\cdot\mathbf{r})(1-\cos\theta),
$$

where $\mathbf{r}$ is the position of an atom of the fragment relative to $k$.

## 4. Path finders

The path search (carried out by `rotobond`) only has to provide **reasonable TS
guesses**: their accuracy is set by the subsequent optimisations at the level
of theory of the protocol. It requires many cheap energy and gradient
evaluations and is therefore restricted to MLIPs (AIMNet2, UMA/FAIRChem, MACE)
and to GFN$n$-xTB through `tblite`. Three path finders are available
(`--path-method`).

### 4.1 Scan (`scan`)

The moving fragment is rotated along the $i$–$j$–$k$–$l$ dihedral angle in $N$
equal increments (`--images`, six by default). Each image is loosely relaxed
with the atoms bonded to $j$ and $k$ kept frozen, whereas the final, rotated
structure is fully optimised. The **highest-energy image** is the TS guess and
the final structure is the rotated GS. The path is a rotation about $j$–$k$
by construction.

### 4.2 Dynamic NEB (`neb`, default)

The scan path, optionally densified by inserting one image-dependent pair
potential (IDPP) interpolated image between each pair of consecutive images
(`--extend`), is refined with a **dynamic nudged elastic band** (DyNEB) with
improved tangents, as implemented in ASE, in two phases on a single L-BFGS
optimiser:

1. **Pre-relaxation** without the climbing image condition, up to
   $f_\mathrm{max} = 0.50$ eV Å⁻¹ (`--fmax-prerelax`, at most 100 steps);
2. **Climbing image** switched on *in place* on the same optimiser: the
   highest image is driven uphill along the band to the saddle point, up to
   $f_\mathrm{max} = 0.15$ eV Å⁻¹ (`--fmax-ci`, at most 400 steps).

The climbing image is the TS guess and the endpoint is the rotated GS. The
images are relaxed in Cartesian coordinates, so the path is no longer
constrained to a rotation.

### 4.3 Single-ended growing string method (`gsm`)

Starting directly from the optimised structure, with **no preliminary scan**,
an SE-GSM calculation (pyGSM) grows the path in delocalised internal
coordinates. All the $a$–$j$–$k$–$m$ torsions, where $a$ runs over the
neighbours of $j$ other than $k$ and $m$ over the neighbours of $k$ other than
$j$, are driven simultaneously by $\Delta\theta$. This enforces a rigid
rotation of the two fragments about the bond; driving the single
$i$–$j$–$k$–$l$ torsion would move atoms $i$ and $l$ alone and distort the
fragments. The highest-energy node is the TS guess and the last node the
rotated GS.

### 4.4 Choosing a path finder

The scan and SE-GSM keep the path a rotation about $j$–$k$: the former by
construction, the latter by driving the torsions in internal coordinates.
NEB relaxes a chain of images joined by springs along the **straight**
segments between them, whereas a rotation traces **arcs** in Cartesian space:
the tangent estimate and the spring forces can distort the rotating fragment,
and the climbing image may converge onto the saddle point of another soft
motion (rotation of a methyl, CF₃ or SMe group). Such TSs are caught by the
dominance criterion of the TS validation ([TS validation](user_guide/ts_validation.md)),
but they reduce the number of useful candidates.

:::{tip}
Use `scan` for a fast classification of many compounds and `gsm` when
accurate barriers are needed. With DFT protocols, better guesses (DyNEB,
SE-GSM) mainly increase the fraction of runs in which the saddle-point
optimisations converge.
:::

## 5. Transition-state validation

Every optimised TS is accepted only if its imaginary normal mode corresponds
to the rotation about $j$–$k$: a single imaginary frequency, a significant
change of the $i$–$j$–$k$–$l$ dihedral along the mode, dominance of that
torsion over all the others, and a dihedral far from every GS. The criteria are
detailed in [Transition-state validation](user_guide/ts_validation.md).

## 6. Thermochemistry

The thermochemical corrections of every conformer are recomputed by Rot8 at
the user-defined temperature and pressure within the **quasi-rigid-rotor
harmonic-oscillator** (qRRHO) approximation of Grimme. Low-frequency modes,
for which the harmonic entropy diverges, are smoothly replaced by free rotors
through the damping function

$$
w(\nu) = \frac{1}{1 + (\nu_0/\nu)^{\alpha}},
\qquad
S = w(\nu)\, S_\mathrm{V} + \left[1 - w(\nu)\right] S_\mathrm{R},
$$

with cut-off frequency $\nu_0$ (`--cut-off`, 100 cm⁻¹) and exponent $\alpha$
(`--alpha`, 4). For every conformer Rot8 reports $E$, $E+\mathrm{ZPVE}$, $H$
and $G$.

## 7. Ensemble barriers

Each GS and TS directory produced along the rotation is a conformational
ensemble $X$. Its free energy is the Boltzmann-weighted average over its
conformers (for a TS ensemble, only the validated ones):

$$
G_{X} = \sum_{a\in X} \frac{e^{-G_{a}/RT}}{\sum_{b\in X} e^{-G_{b}/RT}}\, G_{a}.
$$

The barrier of the lowest-energy rotational pathway is the difference between
the lowest TS ensemble and the lowest GS ensemble,

$$
\Delta G^{\ddagger}_{\mathrm{calc}} = \min_{c} G_{\mathrm{TS}_{c}} - \min_{d} G_{\mathrm{GS}_{d}},
$$

so that each ensemble contributes with its whole conformational population.
$\Delta H^{\ddagger}$ and $\Delta E^{\ddagger}$ are obtained in the same way
from enthalpies and electronic energies. The report also lists the
lowest-energy conformer of each ensemble and the TS − GS differences between
every pair of ensembles ([Output files](user_guide/output.md)).

## 8. $\Delta H^{\ddagger}$ or $\Delta G^{\ddagger}$?

Computed barriers should be compared with experiment as $\Delta H^{\ddagger}$
(or, equivalently, $\Delta E^{\ddagger}$) rather than $\Delta G^{\ddagger}$.

The rotation about a single bond is a unimolecular process in which the TS is
structurally very similar to the GS, and experimental activation entropies of
atropisomer interconversions are close to zero. In the harmonic (or qRRHO)
treatment, however, the torsion about the stereogenic axis is the softest
vibrational mode of the GS and gives the largest contribution to its
vibrational entropy, whereas in the TS the same motion is the reaction
coordinate and, as an imaginary mode, is removed from the partition function.
Only the GS benefits from the entropic stabilisation of this mode, which
results in a **spurious negative** $\Delta S^{\ddagger}$ and in overestimated
free-energy barriers. The effect is larger with MLIPs, whose low-frequency
modes are less accurate than DFT ones.

:::{important}
Use $\Delta H^{\ddagger}$ to estimate rotational barriers and assign
atropisomeric classes, and report $\Delta G^{\ddagger}$ only with this caveat.
:::
