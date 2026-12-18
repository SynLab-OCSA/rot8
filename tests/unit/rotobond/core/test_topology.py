"""Tests for rotobond.core.topology."""

from ase import Atoms

from rotobond.core.topology import (
    get_chemical_bonds,
    get_dihedral_cluster_indices,
    get_moving_fragment,
    get_topology_constraints,
)


class TestGetChemicalBonds:
    """Tests for ``get_chemical_bonds``."""

    def test_h2o_bonds(self, h2o_atoms: Atoms) -> None:
        """Detect exactly the two O-H bonds of water."""
        bonds = get_chemical_bonds(h2o_atoms)
        flat = [sorted(b) for b in bonds]

        assert [0, 1] in flat  # O - H
        assert [0, 2] in flat  # O - H
        assert len(flat) == 2

    def test_ethanol_no_broken_bonds(self, ethanol_atoms: Atoms) -> None:
        """Detect at least the heavy-atom and C-H bonds of ethanol."""
        bonds = get_chemical_bonds(ethanol_atoms)
        flat = [sorted(b) for b in bonds]
        assert len(flat) >= 7

    def test_returns_list_of_lists(self, ethanol_atoms: Atoms) -> None:
        """Return bonds as a list of index pairs."""
        bonds = get_chemical_bonds(ethanol_atoms)
        assert isinstance(bonds, list)
        for b in bonds:
            assert isinstance(b, list)
            assert len(b) == 2


class TestGetDihedralClusterIndices:
    """Tests for ``get_dihedral_cluster_indices``."""

    def test_ethanol_cluster(self, ethanol_atoms: Atoms) -> None:
        """Include both bond atoms in the cluster."""
        indices = get_dihedral_cluster_indices(ethanol_atoms, 0, 1)
        assert len(indices) >= 2
        assert 0 in indices
        assert 1 in indices

    def test_returns_unique_indices(self, ethanol_atoms: Atoms) -> None:
        """Return each index only once."""
        indices = get_dihedral_cluster_indices(ethanol_atoms, 0, 1)
        assert len(indices) == len(set(indices))


class TestGetTopologyConstraints:
    """Tests for ``get_topology_constraints``."""

    def test_returns_list_of_lists(self, ethanol_atoms: Atoms) -> None:
        """Return constraints as single-index lists."""
        constraints = get_topology_constraints(ethanol_atoms, 0, 1)
        assert isinstance(constraints, list)
        for c in constraints:
            assert isinstance(c, list)
            assert len(c) == 1

    def test_constraints_dihedral_atoms(self, ethanol_atoms: Atoms) -> None:
        """Constrain both atoms of the rotated bond."""
        constraints = get_topology_constraints(ethanol_atoms, 0, 1)
        flat = [c[0] for c in constraints]
        assert 0 in flat
        assert 1 in flat


class TestGetMovingFragment:
    """Tests for ``get_moving_fragment``."""

    def test_moving_fragment_valid(self, ethanol_atoms: Atoms) -> None:
        """Include the pivot on the moving side and exclude the fixed atom."""
        fragment = get_moving_fragment(ethanol_atoms, 0, 1)
        assert isinstance(fragment, list)
        assert 1 in fragment
        assert 0 not in fragment

    def test_moving_fragment_excludes_pivot_j(self, h2o_atoms: Atoms) -> None:
        """Exclude the fixed pivot atom from the fragment."""
        fragment = get_moving_fragment(h2o_atoms, 0, 1)
        assert 0 not in fragment

    def test_no_duplicates(self, ethanol_atoms: Atoms) -> None:
        """Return each fragment index only once."""
        fragment = get_moving_fragment(ethanol_atoms, 0, 1)
        assert len(fragment) == len(set(fragment))


class TestBrokenBonds:
    """broken_bonds flags real cleavages, not the stretching of a rotational TS."""

    def test_intact(self) -> None:
        """A rigid rotation (or small stretch) breaks nothing."""
        from ase.build import molecule
        from rotobond.core.topology import broken_bonds
        ref = molecule("CH3CH2OH")
        new = ref.copy()
        new.positions *= 1.05
        assert broken_bonds(ref, new) == []

    def test_cleaved_bond(self) -> None:
        """Pulling an H away is reported as a broken C-H bond."""
        from ase.build import molecule
        from rotobond.core.topology import broken_bonds
        ref = molecule("CH4")
        new = ref.copy()
        new.positions[1] = ref.positions[0] + 3.0 * (ref.positions[1] - ref.positions[0])
        assert broken_bonds(ref, new) == [(0, 1)]
