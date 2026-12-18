"""Bond topology analysis: chemical bonds, dihedral clusters and moving fragments."""

from collections import deque
from ase import Atoms
from ase.neighborlist import natural_cutoffs, NeighborList


def get_chemical_bonds(atoms: Atoms) -> list[list[int]]:
    """Retrieve all chemical bonds based on natural cutoffs.

    Uses ASE's natural cutoffs and neighbor list to identify bonded atom pairs.

    Args:
        atoms: Molecular structure to analyze.

    Returns:
        List of [i, j] bond index pairs.

    """
    cutoffs = natural_cutoffs(atoms)
    nl = NeighborList(cutoffs, self_interaction=False, bothways=False)
    nl.update(atoms)

    bonds: list[list[int]] = []
    for i in range(len(atoms)):
        indices, _ = nl.get_neighbors(i)
        for neighbor_idx in indices:
            bonds.append([int(i), int(neighbor_idx)])
    return bonds


def broken_bonds(reference: Atoms, atoms: Atoms, scale: float = 1.35) -> list[tuple[int, int]]:
    """Bonds of ``reference`` that are broken in ``atoms`` (same atom order).

    A bond is broken when its length exceeds ``scale`` times the sum of the
    natural (covalent) radii, e.g. 2.0 A for C-C and 1.4 A for C-H: far beyond
    the stretching of a rotational TS, so only real bond cleavages are caught.

    Args:
        reference: Structure whose bonds are checked (e.g. the reactant).
        atoms: Structure to test (e.g. a TS guess or a product).
        scale: Multiple of the covalent-radii sum above which a bond is broken.

    Returns:
        Sorted list of broken (i, j) pairs, empty if the connectivity is intact.

    """
    radii = natural_cutoffs(reference)
    broken = set()
    for i, j in get_chemical_bonds(reference):
        if atoms.get_distance(i, j) > scale * (radii[i] + radii[j]):
            broken.add((min(i, j), max(i, j)))
    return sorted(broken)


def get_dihedral_cluster_indices(atoms: Atoms, j: int, k: int) -> list[int]:
    """Find indices of atoms bonded to the central dihedral atoms.

    Args:
        atoms: Molecular structure.
        j: Index of the first central dihedral atom.
        k: Index of the second central dihedral atom.

    Returns:
        List of unique neighbor indices around atoms j and k.

    """
    cutoffs = natural_cutoffs(atoms)
    nl = NeighborList(cutoffs, self_interaction=False, bothways=True)
    nl.update(atoms)

    neigh_j = nl.get_neighbors(j)[0]
    neigh_k = nl.get_neighbors(k)[0]
    return list(set(neigh_j) | set(neigh_k))


def get_topology_constraints(atoms: Atoms, j: int, k: int) -> list[list[int]]:
    """Build topology constraints for the optimization manager.

    Creates a list of single-atom freeze constraints for atoms in the
    dihedral cluster around the central bond.

    Args:
        atoms: Molecular structure.
        j: Index of the first central dihedral atom.
        k: Index of the second central dihedral atom.

    Returns:
        List of constraint configs, each as [atom_index].

    """
    constraints_config: list[list[int]] = []
    cluster_indices = get_dihedral_cluster_indices(atoms, j, k)

    for idx in cluster_indices:
        constraints_config.append([int(idx)])

    return constraints_config


def get_moving_fragment(atoms: Atoms, pivot_j: int, pivot_k: int) -> list[int]:
    """Identify the subset of atoms that will move during the rotation.

    Performs a BFS starting from pivot_k, excluding pivot_j, to find all
    atoms on the rotating side of the dihedral bond.

    Args:
        atoms: Molecular structure.
        pivot_j: Index of the fixed-side dihedral atom.
        pivot_k: Index of the rotating-side dihedral atom.

    Returns:
        List of atom indices in the moving fragment.

    """
    cutoffs = natural_cutoffs(atoms)
    nl = NeighborList(cutoffs, self_interaction=False, bothways=True)
    nl.update(atoms)

    moving_indices: set[int] = set()
    queue: deque[int] = deque([pivot_k])
    visited = {pivot_j}

    while queue:
        current = queue.popleft()
        if current not in visited:
            visited.add(current)
            moving_indices.add(current)
            for n in nl.get_neighbors(current)[0]:
                if n not in visited:
                    queue.append(n)

    return list(moving_indices)
