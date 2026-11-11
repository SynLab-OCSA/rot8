
from rotobond.core.topology import (
    get_chemical_bonds,
    get_dihedral_cluster_indices,
    get_topology_constraints,
    get_moving_fragment,
)


class TestGetChemicalBonds:
    def test_h2o_bonds(self, h2o_atoms):
        bonds = get_chemical_bonds(h2o_atoms)
        flat = [sorted(b) for b in bonds]

        assert [0, 1] in flat  # O - H
        assert [0, 2] in flat  # O - H
        assert len(flat) == 2

    def test_ethanol_no_broken_bonds(self, ethanol_atoms):
        bonds = get_chemical_bonds(ethanol_atoms)
        flat = [sorted(b) for b in bonds]
        assert len(flat) >= 7

    def test_returns_list_of_lists(self, ethanol_atoms):
        bonds = get_chemical_bonds(ethanol_atoms)
        assert isinstance(bonds, list)
        for b in bonds:
            assert isinstance(b, list)
            assert len(b) == 2


class TestGetDihedralClusterIndices:
    def test_ethanol_cluster(self, ethanol_atoms):
        indices = get_dihedral_cluster_indices(ethanol_atoms, 0, 1)
        assert len(indices) >= 2
        assert 0 in indices
        assert 1 in indices

    def test_returns_unique_indices(self, ethanol_atoms):
        indices = get_dihedral_cluster_indices(ethanol_atoms, 0, 1)
        assert len(indices) == len(set(indices))


class TestGetTopologyConstraints:
    def test_returns_list_of_lists(self, ethanol_atoms):
        constraints = get_topology_constraints(ethanol_atoms, 0, 1)
        assert isinstance(constraints, list)
        for c in constraints:
            assert isinstance(c, list)
            assert len(c) == 1

    def test_constraints_dihedral_atoms(self, ethanol_atoms):
        constraints = get_topology_constraints(ethanol_atoms, 0, 1)
        flat = [c[0] for c in constraints]
        assert 0 in flat
        assert 1 in flat


class TestGetMovingFragment:
    def test_moving_fragment_valid(self, ethanol_atoms):
        fragment = get_moving_fragment(ethanol_atoms, 0, 1)
        assert isinstance(fragment, list)
        assert 1 in fragment
        assert 0 not in fragment

    def test_moving_fragment_excludes_pivot_j(self, h2o_atoms):
        fragment = get_moving_fragment(h2o_atoms, 0, 1)
        assert 0 not in fragment

    def test_no_duplicates(self, ethanol_atoms):
        fragment = get_moving_fragment(ethanol_atoms, 0, 1)
        assert len(fragment) == len(set(fragment))
