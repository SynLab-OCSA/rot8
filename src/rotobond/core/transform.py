"""Geometry transformations applied to molecular fragments."""

import numpy as np
import numpy.typing as npt
from ase import Atoms
from rotobond.logger.logger import Logger


def apply_rodrigues_rotation(
    atoms: Atoms,
    indices: list[int],
    mask: list[int],
    angle_deg: float,
    logger: Logger
) -> npt.NDArray[np.float64]:
    """Apply Rodrigues' rotation formula to rotate a molecular fragment.

    Rotates the atoms specified by `mask` around the axis defined by the
    vector from `indices[1]` to `indices[2]` by the given angle.

    Args:
        atoms: Molecular structure containing the full system.
        indices: Dihedral indices [i, j, k, l]; pivot atoms are j and k.
        mask: Indices of atoms in the moving fragment.
        angle_deg: Rotation angle in degrees.
        logger: Logger instance.

    Returns:
        Updated positions array with the fragment rotated.

    """
    positions: npt.NDArray[np.float64] = atoms.get_positions().copy()
    if not mask:
        logger.geom_empty_mask()
        return positions

    pivot_j, pivot_k = indices[1], indices[2]

    p_j = positions[pivot_j]
    p_k = positions[pivot_k]

    u = p_k - p_j
    norm_u = np.linalg.norm(u)
    if norm_u < 1e-5:
        logger.error("Pivot atoms collapsed. Rotation axis is undefined.")
        return positions
    u /= norm_u

    theta = np.radians(angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    v = positions[mask] - p_k

    t1 = v * cos_t
    t2 = np.cross(u, v) * sin_t
    dot_uv = np.dot(v, u)[:, np.newaxis]
    t3 = u * dot_uv * (1.0 - cos_t)

    positions[mask] = t1 + t2 + t3 + p_k
    return positions
