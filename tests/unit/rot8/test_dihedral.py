"""Tests for dihedral-based ensemble filtering and correction in rot8.core.dihedral."""

import math
import os
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from ase import Atoms
from ase.io import read

from rot8.core.dihedral import (
    CorrectionPlan,
    _circular_mean,
    _classify_hybridization,
    _cluster_angles,
    _count_neighbors,
    _signed_diff,
    correct_ensemble_by_dihedral,
    filter_ensemble_by_dihedral,
)

# ---------------------------------------------------------------------------
# Helpers: build molecules with controlled dihedrals
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Correct tetrahedral H placement.
# For sp3 carbons: all 4 bonds are at angle TET (~109.47°).
# Given k known bond directions (to other C), the remaining (4-k) H
# directions are computed such that ALL pairs (including C) are at TET.
# ---------------------------------------------------------------------------

_RCC = 1.54
_RCD = 1.34
_RCH = 1.09
_TET = math.radians(109.47)

FloatArray = npt.NDArray[np.float64]


def _vec(x: float, y: float, z: float) -> FloatArray:
    """Build a 3D vector.

    Args:
        x: First Cartesian component.
        y: Second Cartesian component.
        z: Third Cartesian component.

    Returns:
        The vector as a NumPy array.
    """
    return np.array([x, y, z])


def _unit(v: FloatArray) -> FloatArray:
    """Normalise a vector to unit length.

    Args:
        v: Vector to normalise.

    Returns:
        The unit vector parallel to ``v``.
    """
    return v / np.linalg.norm(v)


def _perp(b: FloatArray) -> FloatArray:
    """Return any unit vector perpendicular to ``b``.

    Args:
        b: Unit reference direction.

    Returns:
        A unit vector orthogonal to ``b``.
    """
    p = _vec(0, 0, 1)
    if abs(np.dot(p, b)) > 0.9:
        p = _vec(1, 0, 0)
    return _unit(p - np.dot(p, b) * b)


def _add_h(pos: FloatArray, *directions: FloatArray) -> Atoms:
    """Place hydrogens at bond length along the given directions from a centre.

    Args:
        pos: Position of the parent heavy atom.
        *directions: Bond directions (normalised internally).

    Returns:
        Atoms holding one hydrogen per direction.
    """
    n = len(directions)
    return Atoms(symbols=["H"] * n, positions=[pos + _RCH * _unit(d) for d in directions])


def _sp3_h_1known(bvec_c: FloatArray, scale: float = 1.0) -> list[FloatArray]:
    """Compute the 3 H directions of an sp3 carbon with 1 known C bond (CH3).

    Args:
        bvec_c: Vector from the carbon to its bonded carbon.
        scale: Unused scaling factor kept for call compatibility.

    Returns:
        Three unit vectors at the tetrahedral angle from ``bvec_c``.
    """
    b = _unit(bvec_c)
    p = _perp(b)
    t = np.cross(b, p)
    return [_unit(math.cos(_TET) * b + math.sin(_TET) * (math.cos(th) * p + math.sin(th) * t))
            for th in [0, 2 * math.pi / 3, 4 * math.pi / 3]]


def _sp3_h_2known(b1: FloatArray, b2: FloatArray) -> list[FloatArray]:
    """Compute the 2 H directions of an sp3 carbon with 2 known C bonds (CH2).

    Args:
        b1: Vector to the first bonded carbon.
        b2: Vector to the second bonded carbon.

    Returns:
        Two unit vectors completing the tetrahedron, or an empty list when
        ``b1`` and ``b2`` are collinear.
    """
    b1, b2 = _unit(b1), _unit(b2)
    bis = b1 + b2
    n = np.cross(b1, b2)
    # For ideal tetrahedral: ||bis|| = 2/√3, c_bis = 1/√3, s = √(2/3)
    nn = np.linalg.norm(n)
    if nn < 1e-6:
        return []
    n = n / nn
    c = float(np.linalg.norm(bis)) / 2.0
    s = math.sqrt(max(0.0, 1.0 - c * c))
    bish = _unit(bis)
    return [_unit(-c * bish + s * n), _unit(-c * bish - s * n)]


# ---------------------------------------------------------------------------
# Butane (sp3-sp3): C0-C1-C2-C3
# ---------------------------------------------------------------------------

def _build_butane(dihedral: float) -> Atoms:
    """Build a butane molecule with a given C0-C1-C2-C3 dihedral.

    Args:
        dihedral: Target backbone dihedral, in degrees.

    Returns:
        Butane with tetrahedral hydrogens; carbons are atoms 0-3.
    """
    d = math.radians(dihedral)
    st, ct = math.sin(_TET), math.cos(_TET)

    C0 = _vec(-_RCC * st, 0.0, _RCC * ct)
    C1 = _vec(0.0, 0.0, 0.0)
    C2 = _vec(0.0, 0.0, _RCC)
    C3 = _vec(_RCC * st * math.cos(d), _RCC * st * math.sin(d), _RCC + _RCC * ct)

    atoms = Atoms(["C", "C", "C", "C"], [C0, C1, C2, C3])

    # H on C0 (bonded to C1): 3 tetrahedral H
    atoms += _add_h(C0, *_sp3_h_1known(C1 - C0))
    # H on C1 (bonded to C0, C2): 2 tetrahedral H
    atoms += _add_h(C1, *_sp3_h_2known(C0 - C1, C2 - C1))
    # H on C2 (bonded to C1, C3): 2 tetrahedral H
    atoms += _add_h(C2, *_sp3_h_2known(C1 - C2, C3 - C2))
    # H on C3 (bonded to C2): 3 tetrahedral H
    atoms += _add_h(C3, *_sp3_h_1known(C2 - C3))

    return atoms


# ---------------------------------------------------------------------------
# Propene (sp3-sp2): C0-C1=C2  where C0 = CH3 (sp3), C1 = CH (sp2), C2 = CH2 (sp2)
# sp3-sp2 bond = C0-C1 (indices 0-1)
# ---------------------------------------------------------------------------

def _build_propene(dihedral: float) -> Atoms:
    """Propene (CH3-CH=CH2) with correct sp2 geometry.

    C0-C1-C2 = 120° (sp2 at C1). Methyl H on C0 are rotated around the
    C0-C1 axis by *dihedral*, so that the dihedral H0_0-C0-C1-C2 = dihedral.
    Atom indices: [C0, C1, C2, H1(=CH-), H2a, H2b, H0_0, H0_120, H0_240].
    """
    d = math.radians(dihedral)
    a120 = 2 * math.pi / 3

    # C1=C2 along +x; C0 at 120° from C1-C2 in xy-plane
    C1 = _vec(0.0, 0.0, 0.0)
    C2 = _vec(_RCD, 0.0, 0.0)
    C0 = C1 + _RCC * _vec(math.cos(a120), math.sin(a120), 0.0)

    # sp2 H on C1 (=CH-) at -120° from C1-C2 (third sp2 bond)
    H1 = C1 + _RCH * _vec(math.cos(-a120), math.sin(-a120), 0.0)

    # sp2 H on C2 (=CH2)
    H2a = C2 + _RCH * _vec(math.cos(math.pi - a120), math.sin(math.pi - a120), 0.0)
    H2b = C2 + _RCH * _vec(math.cos(math.pi + a120), math.sin(math.pi + a120), 0.0)

    atoms = Atoms(["C", "C", "C", "H", "H", "H"], [C0, C1, C2, H1, H2a, H2b])

    # 3 methyl H on C0, rotated around C0-C1 by dihedral d
    b = _unit(C1 - C0)                     # C0-C1 axis (from C0 toward C1)
    p = _perp(b)                            # perpendicular to b
    t = np.cross(b, p)                      # third orthonormal direction
    cos_tet = math.cos(_TET)
    sin_tet = math.sin(_TET)
    for k in range(3):
        angle = k * a120 + d
        dir_h = cos_tet * b + sin_tet * (math.cos(angle) * p + math.sin(angle) * t)
        atoms += Atoms(["H"], [C0 + _RCH * _unit(dir_h)])

    return atoms


# ---------------------------------------------------------------------------
# Butadiene (sp2-sp2): C0=C1-C2=C3
# Central bond C1-C2 (indices 1-2), dihedral C0-C1-C2-C3 = [0, 1, 2, 3]
# ---------------------------------------------------------------------------

def _build_butadiene(dihedral: float) -> Atoms:
    """sp2-sp2 butadiene (C0=C1-C2=C3) with 120° bond angles.

    Reference (dihedral=0): all C in xy-plane, chain zigzags:
        C0 (-1.34, 0, 0) → C1 (0,0,0) → C2 (0.77, 1.33, 0) → C3 (2.11, 1.33, 0)
    """
    d = math.radians(dihedral)
    cd, sd = math.cos(d), math.sin(d)

    C0 = _vec(-_RCD, 0.0, 0.0)
    C1 = _vec(0.0, 0.0, 0.0)
    C2 = _vec(_RCC * 0.5, _RCC * 0.5 * math.sqrt(3), 0.0)
    # C2-C3 direction at dihedral=0: (1, 0, 0); rotated around C1-C2 axis
    # Axis a = (0.5, sqrt(3)/2, 0). Parallel component: 0.5 * a = (0.25, 0.433, 0)
    # Perpendicular: (0.75, -0.433, 0), unit (0.866, -0.5, 0); t = a × p_hat = (0, 0, -1)
    C3 = C2 + _RCD * _vec(0.25 + 0.75 * cd,
                           0.4330127018922193 - 0.4330127018922193 * cd,
                           -0.8660254037844386 * sd)

    atoms = Atoms(["C", "C", "C", "C"], [C0, C1, C2, C3])

    # sp2 H atoms (simplified: only C backbone matters for dihedral check)
    a120 = 2 * math.pi / 3
    H0a = C0 + _RCH * _vec(math.cos(math.pi - a120), math.sin(math.pi - a120), 0.0)
    H0b = C0 + _RCH * _vec(math.cos(math.pi + a120), math.sin(math.pi + a120), 0.0)
    H1 = C1 + _RCH * _vec(math.cos(a120), math.sin(a120), 0.0)
    H2 = C2 + _RCH * _vec(-math.cos(a120) * cd, -math.cos(a120) * sd, math.sin(a120))

    # C3 =CH2: H at 120° from C3-C2, rotated around C3-C2 direction
    c3_dir = C3 - C2
    c3_u = _unit(c3_dir)
    p3 = _perp(c3_u)
    np.cross(c3_u, p3)
    H3a = C3 + _RCH * _unit(math.cos(a120) * c3_u + math.sin(a120) * p3)
    H3b = C3 + _RCH * _unit(math.cos(a120) * c3_u - math.sin(a120) * p3)

    atoms += Atoms(["H"] * 6, [H0a, H0b, H1, H2, H3a, H3b])
    return atoms


# ---------------------------------------------------------------------------
# Fixtures: pre-built ensembles for each scenario
# ---------------------------------------------------------------------------


@pytest.fixture
def butane_ensemble_single() -> list[Atoms]:
    """sp3-sp3: 3 conformers around 60°, all within ±30°."""
    return [_build_butane(60), _build_butane(58), _build_butane(62)]


@pytest.fixture
def butane_ensemble_outlier() -> list[Atoms]:
    """sp3-sp3: outlier(s) within a single cluster.

    6 conformers spanning 150° at 25° intervals — all gaps ≤ 25 < 30 (tolerance/2)
    so they form one cluster, but the extremes differ from the mean by > 60°.
    """
    return [_build_butane(0), _build_butane(25), _build_butane(50),
            _build_butane(75), _build_butane(100), _build_butane(125)]


@pytest.fixture
def butane_ensemble_multi() -> list[Atoms]:
    """sp3-sp3: 2 clusters (60° and 180°), each with 2 conformers."""
    return [_build_butane(60), _build_butane(62), _build_butane(180), _build_butane(178)]


@pytest.fixture
def butane_all_outside() -> list[Atoms]:
    """All conformers outside sp3-sp3 tolerance from the cluster mean."""
    return [_build_butane(0), _build_butane(90), _build_butane(180), _build_butane(270)]


@pytest.fixture
def butane_wraparound() -> list[Atoms]:
    """Single cluster straddling 0/360 boundary."""
    return [_build_butane(355), _build_butane(350), _build_butane(5), _build_butane(10)]


@pytest.fixture
def propene_ensemble_multi() -> list[Atoms]:
    """sp3-sp2: 2 clusters — methyl at 0° and 180°."""
    return [_build_propene(0), _build_propene(5), _build_propene(180), _build_propene(175)]


@pytest.fixture
def propene_single() -> list[Atoms]:
    """sp3-sp2: single cluster within ±60°."""
    return [_build_propene(10), _build_propene(12), _build_propene(8)]


@pytest.fixture
def butadiene_multi() -> list[Atoms]:
    """sp2-sp2: 2 atropisomers (~90° and ~-90°)."""
    return [_build_butadiene(90), _build_butadiene(95), _build_butadiene(-85), _build_butadiene(-90)]


@pytest.fixture
def butadiene_single() -> list[Atoms]:
    """sp2-sp2: single cluster near 30°."""
    return [_build_butadiene(30), _build_butadiene(35), _build_butadiene(25)]


@pytest.fixture
def single_conformer() -> list[Atoms]:
    """Single butane conformer at 60 degrees."""
    return [_build_butane(60)]


# ---------------------------------------------------------------------------
# Unit tests for internal helpers
# ---------------------------------------------------------------------------


class TestClassifyHybridization:
    """Tests for ``_classify_hybridization``."""
    def test_butane_sp3_sp3(self, butane_ensemble_single: list[Atoms]) -> None:
        """Classify the butane central bond as sp3-sp3 with 60/120 degree tolerances."""
        hybrid, tol, step = _classify_hybridization(butane_ensemble_single[0], 1, 2)
        assert hybrid == "sp3-sp3"
        assert tol == 60.0
        assert step == 120.0

    def test_propene_sp3_sp2(self, propene_single: list[Atoms]) -> None:
        # C0-C1 (indices 0-1) is the sp3-sp2 bond
        """Classify the propene C0-C1 bond as sp3-sp2 with 30/60 degree tolerances."""
        hybrid, tol, step = _classify_hybridization(propene_single[0], 0, 1)
        assert hybrid == "sp3-sp2"
        assert tol == 30.0
        assert step == 60.0

    def test_butadiene_sp2_sp2(self, butadiene_single: list[Atoms]) -> None:
        """Classify the butadiene central bond as sp2-sp2 with 90/180 degree tolerances."""
        hybrid, tol, step = _classify_hybridization(butadiene_single[0], 1, 2)
        assert hybrid == "sp2-sp2"
        assert tol == 90.0
        assert step == 180.0


class TestCircularMean:
    """Tests for ``_circular_mean``."""
    def test_basic(self) -> None:
        """Average angles around zero to zero."""
        assert abs(_circular_mean([0, 10, 350]) - 0.0) < 0.01

    def test_uniform(self) -> None:
        """Return the common value for identical angles."""
        assert abs(_circular_mean([90, 90, 90]) - 90.0) < 0.01

    def test_wraparound(self) -> None:
        """Average angles straddling 0/360 to zero or 360."""
        mean = _circular_mean([350, 355, 5, 10])
        assert abs(mean - 0.0) < 0.1 or abs(mean - 360.0) < 0.1


class TestSignedDiff:
    """Tests for ``_signed_diff``."""
    def test_simple(self) -> None:
        """Return the plain difference for nearby angles."""
        assert abs(_signed_diff(10, 0) - 10.0) < 0.01

    def test_wraparound_positive(self) -> None:
        """Return a negative difference across the 0/360 boundary."""
        assert abs(_signed_diff(350, 0) + 10.0) < 0.01

    def test_wraparound_negative(self) -> None:
        """Return a positive difference across the 360/0 boundary."""
        assert abs(_signed_diff(10, 350) - 20.0) < 0.01


class TestClusterAngles:
    """Tests for ``_cluster_angles``."""
    def test_single_cluster(self) -> None:
        """Group close angles into one cluster."""
        idx, vals = _cluster_angles([60, 58, 62], 30.0)
        assert len(idx) == 1
        assert len(idx[0]) == 3

    def test_two_clusters(self) -> None:
        """Split two separated angle groups into two clusters."""
        idx, vals = _cluster_angles([60, 62, 180, 178], 30.0)
        assert len(idx) == 2
        assert len(idx[0]) == 2
        assert len(idx[1]) == 2

    def test_wraparound_cluster(self) -> None:
        """Group angles straddling 0/360 into one cluster."""
        idx, vals = _cluster_angles([350, 355, 5, 10], 30.0)
        assert len(idx) == 1
        assert len(idx[0]) == 4

    def test_all_separate(self) -> None:
        """Put widely spaced angles in separate clusters."""
        idx, vals = _cluster_angles([0, 120, 240], 30.0)
        assert len(idx) == 3

    def test_single_value(self) -> None:
        """Return one singleton cluster for a single angle."""
        idx, vals = _cluster_angles([42.0], 30.0)
        assert len(idx) == 1
        assert len(idx[0]) == 1


# ---------------------------------------------------------------------------
# Integration tests for filter_ensemble_by_dihedral
# ---------------------------------------------------------------------------


class TestFilterEnsemble:
    """Tests for ``filter_ensemble_by_dihedral``."""
    def test_skipped_single(self, single_conformer: list[Atoms]) -> None:
        """Skip filtering for a single-conformer ensemble."""
        result = filter_ensemble_by_dihedral(single_conformer, [0, 1, 2, 3])
        assert result.skipped
        assert result.n_kept == 1

    def test_single_cluster_ok(self, butane_ensemble_single: list[Atoms]) -> None:
        """Keep every conformer of a tight sp3-sp3 cluster."""
        result = filter_ensemble_by_dihedral(butane_ensemble_single, [0, 1, 2, 3])
        assert not result.skipped
        assert not result.multi_cluster
        assert not result.all_filtered
        assert result.n_removed == 0
        assert result.n_kept == 3
        assert result.hybrid == "sp3-sp3"
        assert result.tolerance == 60.0

    def test_single_cluster_with_outlier(self, butane_ensemble_outlier: list[Atoms]) -> None:
        """Remove outliers far from the cluster mean and write the kept ones."""
        result = filter_ensemble_by_dihedral(butane_ensemble_outlier, [0, 1, 2, 3])
        assert not result.multi_cluster
        assert not result.all_filtered
        assert result.n_removed == 4
        assert result.n_kept == 2
        assert result.filtered_path is not None
        # Verify filtered file
        filtered = read(result.filtered_path, index=":")
        assert len(filtered) == 2

    def test_multi_cluster(self, butane_ensemble_multi: list[Atoms]) -> None:
        """Flag an ensemble with two dihedral clusters as multi-cluster."""
        result = filter_ensemble_by_dihedral(butane_ensemble_multi, [0, 1, 2, 3])
        assert result.multi_cluster
        assert result.n_clusters == 2

    def test_all_outside(self, butane_all_outside: list[Atoms]) -> None:
        """4 separate clusters — the one containing the first conformer is kept."""
        result = filter_ensemble_by_dihedral(butane_all_outside, [0, 1, 2, 3])
        assert result.multi_cluster
        assert result.n_clusters == 4
        assert result.n_removed == 3
        assert result.n_kept == 1

    def test_wraparound_cluster(self, butane_wraparound: list[Atoms]) -> None:
        """Keep a single cluster straddling 0/360 intact."""
        result = filter_ensemble_by_dihedral(butane_wraparound, [0, 1, 2, 3])
        assert not result.multi_cluster
        assert not result.all_filtered
        assert result.n_removed == 0
        assert result.n_kept == 4

    def test_propene_sp3_sp2_multi(self, propene_ensemble_multi: list[Atoms]) -> None:
        """Detect two methyl-rotation clusters on an sp3-sp2 bond."""
        result = filter_ensemble_by_dihedral(propene_ensemble_multi, [6, 0, 1, 2])
        assert result.multi_cluster
        assert result.hybrid == "sp3-sp2"
        assert result.tolerance == 30.0

    def test_propene_sp3_sp2_single(self, propene_single: list[Atoms]) -> None:
        """Treat a tight propene ensemble as a single sp3-sp2 cluster."""
        result = filter_ensemble_by_dihedral(propene_single, [6, 0, 1, 2])
        assert not result.multi_cluster
        assert result.hybrid == "sp3-sp2"

    def test_butadiene_sp2_sp2_multi(self, butadiene_multi: list[Atoms]) -> None:
        """Detect two atropisomer clusters on an sp2-sp2 bond."""
        result = filter_ensemble_by_dihedral(butadiene_multi, [0, 1, 2, 3])
        assert result.multi_cluster
        assert result.hybrid == "sp2-sp2"
        assert result.tolerance == 90.0

    def test_butadiene_sp2_sp2_single(self, butadiene_single: list[Atoms]) -> None:
        """Treat a tight butadiene ensemble as a single sp2-sp2 cluster."""
        result = filter_ensemble_by_dihedral(butadiene_single, [0, 1, 2, 3])
        assert not result.multi_cluster
        assert result.hybrid == "sp2-sp2"

    def test_filtered_file_written(self, butane_ensemble_outlier: list[Atoms], tmp_path: Path) -> None:
        """Write the kept conformers to the requested relative output path."""
        cwd = Path.cwd()
        try:
            os.chdir(tmp_path)
            result = filter_ensemble_by_dihedral(
                butane_ensemble_outlier, [0, 1, 2, 3], out_path="test_filtered.xyz"
            )
            assert result.n_removed == 4
            assert os.path.exists("test_filtered.xyz")
            assert result.filtered_path == os.path.abspath("test_filtered.xyz")
            # Verify content
            filtered = read("test_filtered.xyz", index=":")
            assert len(filtered) == 2
        finally:
            os.chdir(cwd)

    def test_cleanup_filtered_file(self, butane_ensemble_outlier: list[Atoms], tmp_path: Path) -> None:
        """Ensure the test harness cleans up filtered file."""
        result = filter_ensemble_by_dihedral(
            butane_ensemble_outlier, [0, 1, 2, 3], out_path=str(tmp_path / "clean.xyz")
        )
        assert result.filtered_path is not None
        assert os.path.exists(result.filtered_path)


# ---------------------------------------------------------------------------
# Tests for _count_neighbors
# ---------------------------------------------------------------------------


class TestCountNeighbors:
    """Tests for ``_count_neighbors``."""
    def test_butane_c3_sp3(self) -> None:
        """Terminal C in butane (C3) has 4 neighbors."""
        atoms = _build_butane(60)
        assert _count_neighbors(atoms, 3) == 4

    def test_butane_c1_internal_sp3(self) -> None:
        """Internal C in butane (C1) has 4 neighbors."""
        atoms = _build_butane(60)
        assert _count_neighbors(atoms, 1) == 4

    def test_butadiene_c3_terminal_sp2(self) -> None:
        """Terminal C in butadiene (C3) has 3 neighbors."""
        atoms = _build_butadiene(90)
        assert _count_neighbors(atoms, 3) == 3

    def test_butadiene_c1_internal_sp2(self) -> None:
        """Internal C in butadiene (C1) has 3 neighbors."""
        atoms = _build_butadiene(90)
        assert _count_neighbors(atoms, 1) == 3

    def test_propene_c0_sp3(self) -> None:
        """Methyl C in propene (C0) has 4 neighbors."""
        atoms = _build_propene(0)
        assert _count_neighbors(atoms, 0) == 4

    def test_propene_c2_sp2(self) -> None:
        """Terminal =CH2 in propene (C2) has 3 neighbors."""
        atoms = _build_propene(0)
        assert _count_neighbors(atoms, 2) == 3


# ---------------------------------------------------------------------------
# Tests for correct_ensemble_by_dihedral (hybridization-based correction)
# ---------------------------------------------------------------------------


def _check_correction_sign(plan: CorrectionPlan, idx: int, ref_dihedral: float) -> bool:
    """Check that a correction moves a conformer toward the reference dihedral.

    Args:
        plan: Correction plan produced for the ensemble.
        idx: Index of the corrected conformer.
        ref_dihedral: Reference dihedral, in degrees.

    Returns:
        True if the corrected dihedral is no farther from the reference.
    """
    _signed_diff(plan.dihedrals[idx], ref_dihedral)
    corrected = (plan.dihedrals[idx] + plan.corrections[idx]) % 360
    before = abs(_signed_diff(plan.dihedrals[idx], ref_dihedral))
    after = abs(_signed_diff(corrected, ref_dihedral))
    # Correction should bring it closer or keep equivalent distance
    return after <= before + 1e-9


class TestCorrectEnsembleByDihedral:
    """Tests for ``correct_ensemble_by_dihedral``."""
    def test_skipped_single(self, single_conformer: list[Atoms]) -> None:
        """Skip correction for a single-conformer ensemble."""
        plan = correct_ensemble_by_dihedral(single_conformer, [0, 1, 2, 3])
        assert plan.skipped
        assert plan.n_corrected == 0

    def test_single_cluster_no_corrections(self, butane_ensemble_single: list[Atoms]) -> None:
        """All conformers within tolerance — no corrections."""
        plan = correct_ensemble_by_dihedral(butane_ensemble_single, [0, 1, 2, 3])
        assert not plan.skipped
        assert plan.n_corrected == 0
        assert len(plan.corrections) == 0

    def test_butane_sp3_terminal_120deg(self, butane_ensemble_multi: list[Atoms]) -> None:
        """sp3 terminal (l=C3, 4 neighbors) → corr_angle = 120°."""
        plan = correct_ensemble_by_dihedral(butane_ensemble_multi, [0, 1, 2, 3])
        # l = 3 is sp3 → 120°
        assert plan.n_corrected == 2
        for idx, angle in plan.corrections.items():
            assert abs(abs(angle) - 120.0) < 0.01, f"idx {idx}: expected ±120°, got {angle}"
            assert _check_correction_sign(plan, idx, plan.dihedrals[0])

    def test_butadiene_sp2_terminal_180deg(self, butadiene_multi: list[Atoms]) -> None:
        """sp2 terminal (l=C3, 3 neighbors) → corr_angle = 180°."""
        plan = correct_ensemble_by_dihedral(butadiene_multi, [0, 1, 2, 3])
        # l = 3 is sp2 → 180°
        assert plan.n_corrected == 2
        for idx, angle in plan.corrections.items():
            assert abs(abs(angle) - 180.0) < 0.01, f"idx {idx}: expected ±180°, got {angle}"
            assert _check_correction_sign(plan, idx, plan.dihedrals[0])

    def test_butane_all_outside(self, butane_all_outside: list[Atoms]) -> None:
        """Multiple clusters, only first conformer kept, rest corrected with 120°."""
        plan = correct_ensemble_by_dihedral(butane_all_outside, [0, 1, 2, 3])
        assert plan.n_corrected == 3
        for idx, angle in plan.corrections.items():
            assert abs(abs(angle) - 120.0) < 0.01, f"idx {idx}: expected ±120°, got {angle}"

    def test_propene_sp3_sp2_central_60deg(self, propene_ensemble_multi: list[Atoms]) -> None:
        """Propene central bond sp3-sp2 → corr_angle = 60°.

        Outliers at ~180° and ~175° need 3 × 60° = 180° rotation.
        """
        # dihedral: H-C0-C1-C2 → indices [6, 0, 1, 2], central bond C0-C1 = sp3-sp2
        plan = correct_ensemble_by_dihedral(propene_ensemble_multi, [6, 0, 1, 2])
        assert plan.hybrid == "sp3-sp2"
        assert plan.n_corrected == 2
        for idx, angle in plan.corrections.items():
            assert abs(abs(angle) - 180.0) < 0.01, f"idx {idx}: expected ±180°, got {angle}"
            assert _check_correction_sign(plan, idx, plan.dihedrals[0])

    def test_correction_sign_toward_reference(self, butane_ensemble_multi: list[Atoms]) -> None:
        """Each correction brings the outlier closer to the first conformer's dihedral."""
        plan = correct_ensemble_by_dihedral(butane_ensemble_multi, [0, 1, 2, 3])
        ref = plan.dihedrals[0]
        for idx, angle in plan.corrections.items():
            corrected = (plan.dihedrals[idx] + angle) % 360
            dist_before = abs(_signed_diff(plan.dihedrals[idx], ref))
            dist_after = abs(_signed_diff(corrected, ref))
            assert dist_after <= dist_before + 1e-9, (
                f"idx {idx}: dihedral {plan.dihedrals[idx]:.1f}° → {corrected:.1f}° "
                f"moves away from ref {ref:.1f}°"
            )

    def test_correction_plan_fields(self, butane_ensemble_multi: list[Atoms]) -> None:
        """Verify CorrectionPlan is populated correctly."""
        plan = correct_ensemble_by_dihedral(butane_ensemble_multi, [0, 1, 2, 3])
        assert plan.hybrid == "sp3-sp3"
        assert plan.tolerance == 60.0
        assert len(plan.dihedrals) == 4
        assert plan.n_clusters == 2
        assert plan.reference_dihedral is not None
