"""Dihedral analysis of conformer ensembles: hybridization, clustering, filtering and correction plans."""

import math
import os
from dataclasses import dataclass, field

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.io import write
from ase.neighborlist import natural_cutoffs

_PERIOD_Z_LIMIT = [0, 2, 10, 18, 36, 54, 86, 118]

_PBLOCK_START = {2: 5, 3: 13, 4: 31, 5: 49, 6: 81, 7: 113}


def _main_group(z: int) -> int:
    """Return the main-group column (1-18) for a given atomic number.

    Args:
        z: Atomic number.

    Returns:
        Group number 1-18 for main-group elements, 0 for transition metals,
        lanthanides, actinides, or unknown elements.

    """
    if z <= 0:
        return 0
    if z == 1:
        return 1
    if z in (2, 10, 18, 36, 54, 86, 118):
        return 18

    for period in range(2, 8):
        if z <= _PERIOD_Z_LIMIT[period]:
            p_start = _PBLOCK_START.get(period, 0)
            if z < p_start:
                return 0
            return z - p_start + 13
    return 0


def _steric_number(element: str, n_bonds: int) -> int:
    """Return the steric number of a main-group element given its sigma bond count.

    Accounts for VSEPR lone pairs on groups 15-17, capped at 4 sigma bonds
    to handle hypervalent species (e.g. S in SF6 returns 6, not 8).

    Args:
        element: Element symbol (e.g. ``"O"``, ``"N"``, ``"S"``).
        n_bonds: Number of sigma-bonded neighbors.

    Returns:
        Steric number (sigma bonds + lone pairs).

    """
    group = _main_group(atomic_numbers.get(element, 6))

    if group == 15:
        return n_bonds if n_bonds >= 4 else n_bonds + 1
    elif group == 16:
        return n_bonds if n_bonds >= 4 else n_bonds + 2
    elif group == 17:
        return n_bonds if n_bonds >= 4 else n_bonds + 3
    else:
        return n_bonds


@dataclass
class DihedralCheckResult:
    """Result of a dihedral consistency filter on an ensemble.

    Attributes:
        hybrid: Hybridization type string (e.g. ``"sp3-sp3"``).
        tolerance: Dihedral tolerance in degrees.
        dihedrals: Computed dihedral angles for all conformers.
        diffs: Signed differences from the reference dihedral.
        n_clusters: Number of dihedral clusters detected.
        clusters: Dihedral values grouped by cluster.
        dih_norm: Dihedral angles normalized to [0, 360).
        mean_dih: Circular mean of the primary cluster in degrees.
        before_filter: Indices of the primary cluster before tolerance filtering.
        n_kept: Number of conformers kept within tolerance.
        n_removed: Number of conformers removed outside tolerance.
        keep_idx: Indices of conformers that passed the filter.
        filtered_path: Path to the filtered XYZ file, if any.
        all_filtered: Whether all conformers were filtered out.
        multi_cluster: Whether multiple dihedral clusters were found.
        skipped: Whether the check was skipped (ensemble too small).

    """

    hybrid: str = ""
    tolerance: float = 0.0
    dihedrals: list[float] = field(default_factory=list)
    diffs: list[float] = field(default_factory=list)
    n_clusters: int = 0
    clusters: list[list[float]] = field(default_factory=list)
    dih_norm: list[float] = field(default_factory=list)
    mean_dih: float = 0.0
    before_filter: list[int] = field(default_factory=list)
    n_kept: int = 0
    n_removed: int = 0
    keep_idx: list[int] = field(default_factory=list)
    filtered_path: str | None = None
    all_filtered: bool = False
    multi_cluster: bool = False
    skipped: bool = False


@dataclass
class CorrectionPlan:
    """Plan for correcting dihedral angles in an ensemble.

    Attributes:
        hybrid: Hybridization type string.
        tolerance: Dihedral tolerance in degrees.
        dihedrals: Computed dihedral angles for all conformers.
        diffs: Signed differences from the reference dihedral.
        n_clusters: Number of dihedral clusters detected.
        clusters: Dihedral values grouped by cluster.
        n_kept: Number of conformers within tolerance.
        n_corrected: Number of conformers requiring correction.
        corrections: Mapping from conformer index to correction angle.
        reference_dihedral: Reference dihedral angle used for corrections.
        skipped: Whether the plan was skipped (ensemble too small).

    """

    hybrid: str = ""
    tolerance: float = 0.0
    dihedrals: list[float] = field(default_factory=list)
    diffs: list[float] = field(default_factory=list)
    n_clusters: int = 0
    clusters: list[list[float]] = field(default_factory=list)
    n_kept: int = 0
    n_corrected: int = 0
    corrections: dict[int, float] = field(default_factory=dict)
    reference_dihedral: float = 0.0
    skipped: bool = False


def _get_neighbors(atoms: Atoms, idx: int) -> list[int]:
    """Return the bonded neighbor indices for an atom.

    Uses natural cutoffs with a 1.15 multiplier.

    Args:
        atoms: ASE Atoms object.
        idx: Atom index.

    Returns:
        List of indices of neighboring atoms within bonding distance.

    """
    cutoffs = natural_cutoffs(atoms, mult=1.15)
    pos = atoms.positions
    return [i for i in range(len(atoms)) if i != idx
            and np.linalg.norm(pos[idx] - pos[i]) < cutoffs[idx] + cutoffs[i]]


def neighbor_lists(atoms: Atoms) -> list[list[int]]:
    """Return the bonded neighbors of every atom (same rule as :func:`_get_neighbors`).

    Args:
        atoms: ASE Atoms object.

    Returns:
        One list of neighbor indices per atom.

    """
    cut = np.array(natural_cutoffs(atoms, mult=1.15))
    pos = atoms.positions
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    bonded = dist < cut[:, None] + cut[None, :]
    np.fill_diagonal(bonded, False)
    return [[int(n) for n in np.where(row)[0]] for row in bonded]


def _count_neighbors(atoms: Atoms, idx: int) -> int:
    """Count the number of bonded neighbors for an atom.

    Uses natural cutoffs with a 1.15 multiplier.

    Args:
        atoms: ASE Atoms object.
        idx: Atom index.

    Returns:
        Number of neighboring atoms within bonding distance.

    """
    return len(_get_neighbors(atoms, idx))


def _is_planar(atoms: Atoms, idx: int) -> bool:
    """Check if an atom has planar (sp\u00b2) geometry.

    An atom with exactly three bonded neighbors is planar if the sum
    of its bond angles is within 5\u00b0 of 360\u00b0. This handles
    cases where the VSEPR lone-pair count is wrong because the lone
    pair is delocalised in a conjugated pi system (e.g. N in an N=N
    double bond or an aromatic ring).

    Args:
        atoms: ASE Atoms object.
        idx: Atom index.

    Returns:
        True if the atom is planar.

    """
    bonded = _get_neighbors(atoms, idx)
    if len(bonded) != 3:
        return False

    pos = atoms.positions
    c = pos[idx]
    v = [pos[n] - c for n in bonded]
    angles: list[float] = []
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        cos_a = np.dot(v[i], v[j]) / (np.linalg.norm(v[i]) * np.linalg.norm(v[j]) + 1e-10)
        angles.append(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))

    return abs(sum(angles) - 360.0) < 5.0


def _classify_hybridization(atoms: Atoms, j: int, k: int) -> tuple[str, float, float]:
    """Classify the hybridization of a central bond.

    Computes the steric number of atoms *j* and *k* via VSEPR
    (sigma bonds + lone pairs), then maps steric-number pairs to
    hybridisation labels, dihedral tolerances, and rotation step sizes.

    A geometric override is applied: if an atom with three bonded
    neighbours is planar (sum of angles \u2248 360\u00b0), its steric
    number is set to 3 (sp\u00b2) regardless of the VSEPR count.
    This correctly handles conjugated systems where the "lone pair"
    is delocalised (e.g. planar N in N=N or aromatic rings).

    Args:
        atoms: ASE Atoms object.
        j: Index of the first central atom.
        k: Index of the second central atom.

    Returns:
        Tuple of (hybridization_label, tolerance, angle_step).
        The hybridization label is a string like ``"sp3-sp3"``,
        tolerance is the dihedral tolerance in degrees, and angle_step
        is the recommended rotation step in degrees.

    """
    sn_j = _steric_number(atoms[j].symbol, _count_neighbors(atoms, j))
    sn_k = _steric_number(atoms[k].symbol, _count_neighbors(atoms, k))

    # Geometric override: planar 3-coordinate → sp²
    if sn_j == 4 and _is_planar(atoms, j):
        sn_j = 3
    if sn_k == 4 and _is_planar(atoms, k):
        sn_k = 3

    if sn_j == 4 and sn_k == 4:
        return "sp3-sp3", 60.0, 120.0
    elif (sn_j == 4 and sn_k == 3) or (sn_j == 3 and sn_k == 4):
        return "sp3-sp2", 30.0, 60.0
    elif sn_j == 3 and sn_k == 3:
        return "sp2-sp2", 90.0, 180.0
    elif sn_j == 2 and sn_k == 2:
        return "sp-sp", 120.0, 180.0
    else:
        return "sp3-sp3", 60.0, 120.0


def _compute_dihedrals(atoms_list: list[Atoms], indices: list[int]) -> list[float]:
    """Compute the dihedral angle for a list of ASE Atoms objects.

    Args:
        atoms_list: List of ASE Atoms objects.
        indices: Four atom indices [i, j, k, l] defining the dihedral.

    Returns:
        List of dihedral angles in degrees.

    """
    i, j, k, l = indices
    return [atoms.get_dihedral(i, j, k, l) for atoms in atoms_list]


def _circular_mean(angles_deg: list[float]) -> float:
    """Compute the circular mean of a list of angles in degrees.

    Args:
        angles_deg: List of angles in degrees.

    Returns:
        Circular mean in degrees, normalized to [0, 360).

    """
    sin_sum = sum(math.sin(math.radians(d)) for d in angles_deg)
    cos_sum = sum(math.cos(math.radians(d)) for d in angles_deg)
    return (math.degrees(math.atan2(sin_sum, cos_sum)) + 360) % 360


def _signed_diff(a: float, ref: float) -> float:
    """Compute the signed shortest angular difference.

    Args:
        a: Target angle in degrees.
        ref: Reference angle in degrees.

    Returns:
        Signed difference in degrees in the range (-180, 180].

    """
    return (a - ref + 180) % 360 - 180


def _cluster_angles(angles: list[float], tolerance: float) -> tuple[list[list[int]], list[list[float]]]:
    """Cluster dihedral angles by proximity with circular wrap handling.

    Args:
        angles: List of dihedral angles in degrees.
        tolerance: Maximum spread within a cluster in degrees.

    Returns:
        Tuple of (cluster_indices, cluster_values), where cluster_indices
        are the original indices in each cluster and cluster_values are the
        corresponding angle values.

    """
    n = len(angles)
    if n == 0:
        return [], []

    norm = [a % 360 for a in angles]
    pairs = sorted(enumerate(norm), key=lambda x: x[1])
    orig_idx = [p[0] for p in pairs]
    sorted_vals = [p[1] for p in pairs]

    eps = 1e-9
    half = tolerance / 2
    labels = [0]
    for i in range(1, n):
        gap = sorted_vals[i] - sorted_vals[i - 1]
        labels.append(labels[-1] + (1 if gap > half + eps else 0))

    n_clusters = max(labels) + 1

    if n_clusters > 1:
        wrap_gap = (sorted_vals[0] + 360) - sorted_vals[-1]
        if wrap_gap <= half + eps:
            labels = [0 if l == labels[-1] else l for l in labels]
            n_clusters = len(set(labels))

    cluster_idx: list[list[int]] = [[] for _ in range(n_clusters)]
    for pos, orig in enumerate(orig_idx):
        cluster_idx[labels[pos]].append(orig)

    cluster_vals: list[list[float]] = [
        [angles[idx] for idx in cl] for cl in cluster_idx
    ]
    return cluster_idx, cluster_vals


def _filter_keep(
    dih_norm: list[float],
    keep_candidates: list[int],
    tolerance: float,
) -> tuple[list[int], list[float]]:
    """Filter conformer indices by dihedral tolerance around the circular mean.

    Args:
        dih_norm: Normalized dihedral angles.
        keep_candidates: Indices of candidate conformers to consider.
        tolerance: Maximum allowed deviation in degrees.

    Returns:
        Tuple of (kept_indices, signed_diffs) where kept_indices are the
        conformer indices within tolerance and signed_diffs are the
        deviations from the mean for all candidates.

    """
    cluster_norm = [dih_norm[i] for i in keep_candidates]
    mean_dih = _circular_mean(cluster_norm)
    diffs = [_signed_diff(d, mean_dih) for d in dih_norm]
    keep = [i for i in keep_candidates if abs(diffs[i]) <= (tolerance / 2.0)]
    return keep, diffs


def _analyze_dihedrals(
    atoms_list: list[Atoms],
    dihedral_indices: list[int],
) -> DihedralCheckResult:
    """Perform a complete dihedral analysis on an ensemble.

    Classifies the central bond of the first conformer, clusters the
    dihedrals and keeps the cluster containing the first conformer.

    Args:
        atoms_list: List of ASE Atoms objects.
        dihedral_indices: Four atom indices [i, j, k, l] defining the dihedral.

    Returns:
        Analysis result; ``n_removed``, ``all_filtered`` and
        ``multi_cluster`` are left at their defaults.

    """
    i, j, k, l = dihedral_indices
    hybrid, tolerance, _ = _classify_hybridization(atoms_list[0], j, k)
    dihedrals = _compute_dihedrals(atoms_list, dihedral_indices)
    dih_norm = [d % 360 for d in dihedrals]

    cluster_idx, cluster_vals = _cluster_angles(dih_norm, tolerance)
    n_clusters = len(cluster_idx)

    if n_clusters == 1:
        before_filter = cluster_idx[0]
    else:
        before_filter = next((cl for cl in cluster_idx if 0 in cl), [])

    keep_idx, diffs = _filter_keep(dih_norm, before_filter, tolerance)
    cluster_norm = [dih_norm[i] for i in before_filter]
    mean_dih = _circular_mean(cluster_norm)

    return DihedralCheckResult(
        hybrid=hybrid, tolerance=tolerance,
        dihedrals=dihedrals, dih_norm=dih_norm,
        n_clusters=n_clusters, clusters=cluster_vals,
        before_filter=before_filter, mean_dih=mean_dih,
        diffs=diffs, keep_idx=keep_idx, n_kept=len(keep_idx),
    )


def filter_ensemble_by_dihedral(
    atoms_list: list[Atoms],
    dihedral_indices: list[int],
    out_path: str = "filtered_ensemble.xyz",
) -> DihedralCheckResult:
    """Filter an ensemble by dihedral angle consistency.

    Removes conformers whose dihedral angle deviates beyond a
    hybridization-dependent tolerance from the primary cluster mean.

    Args:
        atoms_list: List of ASE Atoms objects.
        dihedral_indices: Four atom indices defining the dihedral.
        out_path: Path to write the filtered ensemble XYZ file.

    Returns:
        DihedralCheckResult with filtering statistics and the output path.

    """
    n = len(atoms_list)
    result = DihedralCheckResult()

    if n < 2:
        result.skipped = True
        result.keep_idx = list(range(n))
        result.n_kept = n
        return result

    result = _analyze_dihedrals(atoms_list, dihedral_indices)
    result.n_removed = n - result.n_kept
    result.all_filtered = result.n_kept == 0
    result.multi_cluster = result.n_clusters > 1

    if result.n_removed > 0 and not result.all_filtered:
        filtered = [atoms_list[i] for i in result.keep_idx]
        write(out_path, filtered)
        result.filtered_path = os.path.abspath(out_path)

    return result


def correct_ensemble_by_dihedral(
    atoms_list: list[Atoms],
    dihedral_indices: list[int],
) -> CorrectionPlan:
    """Generate a correction plan for dihedral angles in an ensemble.

    Identifies conformers whose dihedral deviates from the reference
    and computes the correction angle needed to rotate them into the
    correct conformation, based on the central bond hybridization.

    Args:
        atoms_list: List of ASE Atoms objects.
        dihedral_indices: Four atom indices defining the dihedral.

    Returns:
        CorrectionPlan with correction angles for each out-of-tolerance
        conformer.

    """
    plan = CorrectionPlan()
    n = len(atoms_list)

    if n < 2:
        plan.skipped = True
        return plan

    a = _analyze_dihedrals(atoms_list, dihedral_indices)
    plan.hybrid = a.hybrid
    plan.tolerance = a.tolerance
    plan.dihedrals = a.dihedrals
    plan.diffs = a.diffs
    plan.n_clusters = a.n_clusters
    plan.clusters = a.clusters
    plan.n_kept = a.n_kept
    plan.reference_dihedral = a.mean_dih

    if plan.hybrid == "sp3-sp2":
        corr_angle = 60.0
    elif "sp3" in plan.hybrid:
        corr_angle = 120.0
    else:
        corr_angle = 180.0

    corrections: dict[int, float] = {}
    for i in range(n):
        if i not in a.keep_idx:
            delta = _signed_diff(a.dihedrals[i], a.mean_dih)
            n_steps = round(delta / corr_angle)
            corr = -n_steps * corr_angle
            corrections[i] = ((corr + 180) % 360) - 180

    plan.n_corrected = len(corrections)
    plan.corrections = corrections

    return plan
