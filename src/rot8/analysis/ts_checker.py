"""Transition-state conformer validation for rot8."""

from __future__ import annotations

import glob
import json
import os
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np
from ase import Atoms
from numpy.typing import NDArray

from rot8.analysis.report import _parse_checkpoint
from rot8.core.dihedral import _classify_hybridization, _signed_diff, neighbor_lists

if TYPE_CHECKING:
    from rot8.logger import OrchestratorLogger

# Two torsional deltas closer than this (degrees) count as a tie for the dominant bond
_DOMINANCE_TOL = 1e-6


class ModeCheckResult(TypedDict):
    """Outcome of the imaginary-mode analysis of a single TS conformer.

    Attributes:
        imag_freq: Imaginary frequency in cm\u207b\u00b9 (0.0 if none).
        is_torsional: Whether the conformer passed every mode criterion.
        max_delta_dih: Torsional change of the j-k bond along the mode, in degrees.
        n_imag: Number of imaginary frequencies below the threshold.
        rank: Rank of the j-k bond among all bonds by torsional change.
        dominant_bond: Label of the bond that twists most along the mode.
        reason: Rejection reason; empty when the conformer is valid.

    """

    imag_freq: float
    is_torsional: bool
    max_delta_dih: float
    n_imag: int
    rank: int
    dominant_bond: str
    reason: str


def find_imaginary_mode(
    freqs: NDArray[np.float64], normal_modes: NDArray[np.float64], threshold: float = 20.0
) -> tuple[float, NDArray[np.float64]] | None:
    """Find the most negative imaginary frequency and its normal mode.

    Args:
        freqs: Vibrational frequencies in cm\u207b\u00b9 (imaginary ones negative).
        normal_modes: Normal modes, one (N, 3) array per frequency.
        threshold: Frequencies below ``-threshold`` count as imaginary.

    Returns:
        Tuple of (imaginary frequency, normal mode), or None if no frequency
        is below ``-threshold`` or the mode index is out of range.

    """
    imag_idx = np.where(freqs < -threshold)[0]
    if len(imag_idx) == 0:
        return None
    mode_idx = imag_idx[np.argmin(freqs[imag_idx])]
    imag_freq = freqs[mode_idx]
    neg_before = int(np.sum(freqs[:mode_idx] < 0))
    if neg_before >= len(normal_modes):
        return None
    return float(imag_freq), np.array(normal_modes[neg_before])


def torsion_deltas(atoms: Atoms, mode_norm: NDArray[np.float64], step: float
                   ) -> dict[tuple[int, int], float]:
    """Compute the torsional change of every bond along a displacement.

    For each bond a-b (a < b) where both atoms have other neighbors, returns the
    max ``|dih(x-a-b-y; +step) - dih(x-a-b-y; -step)|`` over the neighbor pairs x, y.

    Args:
        atoms: Reference geometry.
        mode_norm: Normalized Cartesian displacement, shape (N, 3).
        step: Displacement amplitude (Angstrom).

    Returns:
        Mapping ``(a, b) -> max delta`` in degrees.

    """
    nb = neighbor_lists(atoms)
    symbols = atoms.get_chemical_symbols()
    plus = Atoms(symbols, atoms.positions + step * mode_norm)
    minus = Atoms(symbols, atoms.positions - step * mode_norm)
    out: dict[tuple[int, int], float] = {}
    for a in range(len(atoms)):
        for b in nb[a]:
            if b <= a:
                continue
            na = [x for x in nb[a] if x != b]
            nbb = [y for y in nb[b] if y != a]
            if not na or not nbb:
                continue
            best = 0.0
            for x in na:
                for y in nbb:
                    if x == y:
                        continue
                    delta = abs(_signed_diff(plus.get_dihedral(x, a, b, y),
                                             minus.get_dihedral(x, a, b, y)))
                    best = max(best, delta)
            out[(a, b)] = best
    return out


def _fragment(nb: list[list[int]], start: int, block: int) -> list[int]:
    """Atoms reachable from ``start`` without crossing ``block`` (breadth-first)."""
    seen, queue = {block, start}, [start]
    while queue:
        a = queue.pop()
        for n in nb[a]:
            if n not in seen:
                seen.add(n)
                queue.append(n)
    seen.discard(block)
    return sorted(seen)


def rotation_overlap(atoms: Atoms, normal_mode: NDArray[np.float64], j: int, k: int) -> float:
    """Overlap between a mass-weighted normal mode and the rigid rotation about j-k.

    The reference motion is the counter-rotation of the two fragments on either
    side of the j-k bond about the j-k axis, with angular velocities chosen so
    that the angular momentum about the axis is zero. Both vectors are taken in
    mass-weighted Cartesian coordinates, and the overall translations and
    rotations are projected out of the reference. The result is
    ``|cos(angle)|`` between the two vectors: close to 1 when the mode is the
    rotation about j-k (possibly coupled to small ring deformations), close to 0
    when it is the motion of another rotor (methyl, CF3, ...) or a deformation.

    Args:
        atoms: TS geometry.
        normal_mode: Mass-weighted normal mode, shape (N, 3).
        j: First atom of the rotating bond.
        k: Second atom of the rotating bond.

    Returns:
        Overlap in [0, 1]; 0.0 if the fragments cannot be separated (j-k in a ring).

    """
    pos = atoms.positions
    m = atoms.get_masses()
    nb = neighbor_lists(atoms)
    side_k = _fragment(nb, k, j)
    side_j = _fragment(nb, j, k)
    if j in side_k or k in side_j:          # j-k belongs to a ring: no rigid rotation
        return 0.0
    u = pos[k] - pos[j]
    u = u / np.linalg.norm(u)
    lever = np.cross(u, pos - pos[j])        # displacement of each atom for a unit rotation
    inertia = lambda idx: float(np.sum(m[idx] * np.sum(lever[idx] ** 2, axis=1)))
    i_j, i_k = inertia(side_j), inertia(side_k)
    ref = np.zeros_like(pos)
    ref[side_k] = lever[side_k] * i_j / (i_j + i_k)
    ref[side_j] = -lever[side_j] * i_k / (i_j + i_k)
    sq = np.sqrt(m)[:, None]
    t = (ref * sq).ravel()
    # project out overall translations and rotations (mass-weighted)
    com = np.sum(pos * m[:, None], axis=0) / m.sum()
    ext = []
    for e in np.eye(3):
        ext.append((np.tile(e, (len(m), 1)) * sq).ravel())
        ext.append((np.cross(e, pos - com) * sq).ravel())
    q, _ = np.linalg.qr(np.array(ext).T)
    t = t - q @ (q.T @ t)
    v = np.asarray(normal_mode, dtype=float).ravel()
    nt, nv = np.linalg.norm(t), np.linalg.norm(v)
    if nt == 0.0 or nv == 0.0:
        return 0.0
    return float(abs(t @ v) / (nt * nv))


def collect_gs_dihedrals(workdir: str, dihedral: list[int]) -> list[float]:
    """Collect the dihedral i-j-k-l of every active conformer in the ``step_*_GS`` checkpoints.

    Args:
        workdir: Path to the rot8 working directory.
        dihedral: Four atom indices [i, j, k, l] (0-based).

    Returns:
        Dihedral angles in degrees.

    """
    out: list[float] = []
    for d in sorted(glob.glob(os.path.join(workdir, "step_*_GS"))):
        ckpt = os.path.join(d, "checkpoint.json")
        if not os.path.isfile(ckpt):
            continue
        with open(ckpt) as f:
            raw = _parse_checkpoint(f.read())
        for conf in raw.values():
            geom = conf.get("last_geometry")
            if not conf.get("active", True) or geom is None:
                continue
            out.append(float(Atoms(conf["atoms"], np.array(geom)).get_dihedral(*dihedral)))
    return out


def find_freq_record(conf: dict[str, Any]) -> dict[str, Any] | None:
    """Return the latest protocol-step record carrying frequencies and normal modes.

    Args:
        conf: Conformer record from a checkpoint.

    Returns:
        The energy record of the last step with ``Freq`` and ``NormalModes``,
        or None if no step has them.

    """
    energies_raw = conf.get("energies", {}).get("data", conf.get("energies", {}))
    for key in sorted(energies_raw.keys(), key=int, reverse=True):
        rec: dict[str, Any] = energies_raw[key]
        freqs = rec.get("Freq")
        if freqs is not None and len(freqs) > 0 and rec.get("NormalModes") is not None:
            return rec
    return None


class TSChecker:
    """Validate TS conformers by checking imaginary modes are torsional.

    A conformer is considered valid when:

    * it has an imaginary frequency below -IMAG_THRESHOLD (-20 cm\u207b\u00b9), and at most
      ``max_imag`` of them (higher-order saddles are rejected);
    * along that mode the j-k dihedral change exceeds ``torsional_threshold``
      (default TORSIONAL_DEG_THRESHOLD, 3.0\u00b0) for at least one substituent pair;
    * j-k is the bond that twists most along the mode (``require_dominant``):
      otherwise the mode belongs to another rotor;
    * its i-j-k-l dihedral is farther than ``gs_threshold`` from the idealized GS
      references and farther than ``dgs_min`` from every computed GS dihedral
      (``gs_dihedrals``): otherwise the TS optimization fell back onto a minimum.

    Attributes:
        ts_dir: TS step directory.
        dihedral: Four atom indices [i, j, k, l] of the rotating dihedral.
        logger: Optional logger for warnings and the summary.
        checkpoint_path: Checkpoint file to validate.
        out_dir: Directory where ``good_TS.xyz`` is written.
        gs_threshold: Override of the hybridization-based GS reference threshold.
        torsional_threshold: Minimum j-k dihedral change (degrees) for a torsional mode.
        require_dominant: Whether j-k must be the bond that twists most.
        max_imag: Maximum number of imaginary frequencies (None disables the check).
        gs_dihedrals: Dihedrals of the computed GS conformers.
        dgs_min: Minimum distance (degrees) from every computed GS dihedral.

    """

    IMAG_THRESHOLD = 20.0
    TORSIONAL_DEG_THRESHOLD = 3.0
    DISPLACEMENT_STEP = 0.4
    MAX_IMAG = 1
    DGS_MIN = 10.0

    def __init__(self, ts_dir: str, dihedral: list[int], logger: OrchestratorLogger | None = None,
                 checkpoint_path: str | None = None, out_dir: str | None = None,
                 gs_threshold: float | None = None,
                 torsional_threshold: float | None = None,
                 require_dominant: bool = True,
                 max_imag: int | None = MAX_IMAG,
                 gs_dihedrals: list[float] | None = None,
                 dgs_min: float = DGS_MIN) -> None:
        """Initialize the TS checker.

        Args:
            ts_dir: TS step directory.
            dihedral: Four atom indices [i, j, k, l] of the rotating dihedral.
            logger: Optional logger for warnings and the summary.
            checkpoint_path: Checkpoint file to validate (default:
                ``<ts_dir>/checkpoint.json``).
            out_dir: Directory for ``good_TS.xyz`` (default: ``ts_dir``).
            gs_threshold: Override of the hybridization-based GS reference
                threshold, in degrees.
            torsional_threshold: Minimum j-k dihedral change in degrees
                (default: ``TORSIONAL_DEG_THRESHOLD``).
            require_dominant: Whether j-k must be the bond that twists most.
            max_imag: Maximum number of imaginary frequencies; ``None`` or
                values <= 0 disable the check.
            gs_dihedrals: Dihedrals of the computed GS conformers, in degrees.
            dgs_min: Minimum distance in degrees from every computed GS dihedral.

        """
        self.ts_dir = ts_dir
        self.dihedral = dihedral
        self.logger = logger
        self.checkpoint_path = checkpoint_path or os.path.join(ts_dir, "checkpoint.json")
        self.out_dir = out_dir or ts_dir
        self.gs_threshold = gs_threshold
        self.torsional_threshold = (torsional_threshold if torsional_threshold is not None
                                    else self.TORSIONAL_DEG_THRESHOLD)
        self.require_dominant = require_dominant
        self.max_imag = max_imag if max_imag is not None and max_imag > 0 else None
        self.gs_dihedrals = list(gs_dihedrals) if gs_dihedrals else []
        self.dgs_min = dgs_min

    def run(self) -> tuple[list[int], list[int]]:
        """Run the TS validation on all conformers in the checkpoint.

        Invalid conformers are deactivated in ``.checkpoint_filtered.json``
        and the valid ones are written to ``good_TS.xyz``.

        Returns:
            Tuple of (good conformer numbers, excluded conformer numbers).

        """
        checkpoint_path = self.checkpoint_path

        if not os.path.isfile(checkpoint_path):
            if self.logger:
                self.logger.warn(f"[Rot8] TS Check: no checkpoint.json in {self.ts_dir}")
            return [], []

        with open(checkpoint_path) as f:
            raw = _parse_checkpoint(f.read())

        good_indices: list[int] = []
        bad_indices: list[int] = []
        n_total = sum(1 for conf in raw.values() if conf.get("active", True))

        for key in sorted(raw.keys(), key=int):
            conf = raw[key]
            if not conf.get("active", True):
                continue

            if self._validate_single(conf, conf["atoms"]):
                good_indices.append(conf["number"])
            else:
                bad_indices.append(conf["number"])

        n_gs_proximal = 0
        if good_indices:
            remaining_good = []
            for conf_num in good_indices:
                ts_conf = next(c for c in raw.values() if c["number"] == conf_num)
                reason = self._gs_proximity_reason(ts_conf)
                if reason is not None:
                    bad_indices.append(conf_num)
                    n_gs_proximal += 1
                    if self.logger:
                        self.logger.warn(f"  Conf {conf_num}: {reason}, excluded")
                else:
                    remaining_good.append(conf_num)
            good_indices = remaining_good

        self._log_summary(len(good_indices), n_total, len(bad_indices))
        if n_gs_proximal and self.logger:
            self.logger.warn(f"  {n_gs_proximal} conformer(s) excluded by GS dihedral proximity")

        if bad_indices:
            self._deactivate_in_checkpoint(checkpoint_path, bad_indices)

        if good_indices:
            out_path = os.path.join(self.out_dir, "good_TS.xyz")
            self._write_conformer_xyz(out_path, raw, good_indices)
        elif self.logger:
            self.logger.warn("[Rot8]  TS Check: all conformers excluded - no good_TS.xyz written")

        return good_indices, bad_indices

    def _validate_single(self, conf: dict[str, Any], atoms_symbols: list[str]) -> bool:
        """Extract data and validate the imaginary mode of a single conformer.

        Args:
            conf: Conformer record from the checkpoint.
            atoms_symbols: Element symbols of the conformer.

        Returns:
            True if the imaginary mode passes every criterion.

        """
        geom = conf.get("last_geometry")
        if geom is None:
            return False

        rec = find_freq_record(conf)
        if rec is None:
            return False

        freqs = rec.get("Freq")
        normal_modes = rec.get("NormalModes")

        result = self._check_conformer(
            np.array(geom), np.array(normal_modes), np.array(freqs), atoms_symbols
        )

        if not result:
            return False

        is_ok = result["is_torsional"]

        if not is_ok and self.logger:
            self.logger.warn(
                f"  Conf {conf['number']}: imag freq {result['imag_freq']:.1f} cm\u207b\u00b9 "
                f"- {result['reason']}"
            )

        return is_ok

    def _check_conformer(
        self,
        geom: NDArray[np.float64],
        normal_modes: NDArray[np.float64],
        freqs: NDArray[np.float64],
        atoms_symbols: list[str],
    ) -> ModeCheckResult | None:
        """Analyse the imaginary mode via geometric displacement limits.

        Args:
            geom: Conformer geometry in Angstrom, shape (N, 3).
            normal_modes: Normal modes, one (N, 3) array per frequency.
            freqs: Vibrational frequencies in cm\u207b\u00b9.
            atoms_symbols: Element symbols of the conformer.

        Returns:
            Analysis result; ``is_torsional`` is False with a ``reason`` when
            a criterion fails.

        """
        _, j, k, _ = self.dihedral
        atoms_obj = Atoms(symbols=atoms_symbols, positions=geom)

        result = find_imaginary_mode(freqs, normal_modes, self.IMAG_THRESHOLD)
        if result is None:
            return self._fail_result()
        imag_freq, normal_mode = result
        n_imag = int(np.sum(np.asarray(freqs) < -self.IMAG_THRESHOLD))

        # Extract pure Cartesian displacements and normalize
        masses = atoms_obj.get_masses()
        mode_cart = normal_mode / np.sqrt(masses)[:, None]
        norm = np.linalg.norm(mode_cart)
        if not np.isfinite(norm) or norm == 0.0:
            return self._fail_result()
        mode_norm = mode_cart / norm

        # Torsional change of every bond along the mode; j-k is the one we rotate
        deltas = torsion_deltas(atoms_obj, mode_norm, self.DISPLACEMENT_STEP)
        max_delta_dih = deltas.get((min(j, k), max(j, k)), 0.0)
        sym = atoms_obj.get_chemical_symbols()
        top_bond, top_delta = max(deltas.items(), key=lambda kv: kv[1], default=((j, k), 0.0))
        dominant_bond = f"{sym[top_bond[0]]}{top_bond[0]}-{sym[top_bond[1]]}{top_bond[1]}"
        rank = 1 + sum(1 for v in deltas.values() if v > max_delta_dih + _DOMINANCE_TOL)

        reason = ""
        if max_delta_dih <= self.torsional_threshold:
            reason = f"not torsional (max Δdih={max_delta_dih:.1f}°)"
        elif self.require_dominant and rank > 1:
            reason = (f"mode dominated by {dominant_bond} (Δdih={top_delta:.1f}°, "
                      f"j-k {max_delta_dih:.1f}°, rank {rank})")
        elif self.max_imag is not None and n_imag > self.max_imag:
            reason = f"{n_imag} imaginary frequencies (higher-order saddle)"

        return {
            "imag_freq": float(imag_freq),
            "is_torsional": not reason,
            "max_delta_dih": max_delta_dih,
            "n_imag": n_imag,
            "rank": rank,
            "dominant_bond": dominant_bond,
            "reason": reason,
        }

    @staticmethod
    def _gs_reference_dihedrals(hyb: str) -> tuple[list[float], float]:
        """Return the idealized GS dihedrals and proximity threshold for a bond type.

        Args:
            hyb: Hybridization label of the central bond (e.g. ``"sp3-sp3"``).

        Returns:
            Tuple of (reference dihedrals in degrees, threshold in degrees).

        """
        refs = {
            "sp3-sp3": ([60.0, 180.0, 300.0], 15.0),
            "sp3-sp2": ([30.0, 90.0, 150.0, 210.0, 270.0, 330.0], 2.0),
            "sp2-sp2": ([90.0, 270.0], 10.0),
        }
        return refs.get(hyb, ([0.0], 15.0))

    def _is_far_from_gs(self, ts_conf: dict[str, Any]) -> bool:
        """Check whether a TS dihedral is far enough from every ground state.

        Args:
            ts_conf: TS conformer record.

        Returns:
            True if no GS-proximity criterion is triggered.

        """
        return self._gs_proximity_reason(ts_conf) is None

    def _gs_proximity_reason(self, ts_conf: dict[str, Any]) -> str | None:
        """Explain why the TS dihedral is too close to a ground state.

        Args:
            ts_conf: TS conformer record.

        Returns:
            Human-readable rejection reason, or None if the dihedral is far
            enough from the GS references and from every computed GS.

        """
        i, j, k, l = self.dihedral
        geom = np.array(ts_conf["last_geometry"])
        atoms_symbols = ts_conf["atoms"]

        try:
            atoms = Atoms(symbols=atoms_symbols, positions=geom)
            ts_dih = atoms.get_dihedral(i, j, k, l)
        except Exception as e:
            # An unreadable geometry cannot be validated: reject it.
            return f"cannot compute TS dihedral ({e})"

        hyb, _, _ = _classify_hybridization(atoms, j, k)
        references, threshold = self._gs_reference_dihedrals(hyb)
        if self.gs_threshold is not None:
            threshold = self.gs_threshold

        min_diff = min(abs(_signed_diff(ts_dih, ref)) for ref in references)
        if min_diff <= threshold:
            return f"dihedral too close to GS reference ({min_diff:.1f}° ≤ {threshold:g}°)"

        if self.gs_dihedrals and self.dgs_min > 0:
            min_gs = min(abs(_signed_diff(ts_dih, g)) for g in self.gs_dihedrals)
            if min_gs <= self.dgs_min:
                return (f"dihedral {min_gs:.1f}° from a computed GS "
                        f"(≤ {self.dgs_min:g}°): fell back onto a minimum")
        return None

    @staticmethod
    def _fail_result() -> ModeCheckResult:
        """Return the standard result for a conformer without a usable imaginary mode.

        Returns:
            Analysis result with ``is_torsional`` set to False.

        """
        return {
            "imag_freq": 0.0,
            "is_torsional": False,
            "max_delta_dih": 0.0,
            "n_imag": 0,
            "rank": 0,
            "dominant_bond": "",
            "reason": f"no imaginary frequency below -{TSChecker.IMAG_THRESHOLD:g} cm⁻¹",
        }

    def _log_summary(self, n_good: int, n_total: int, n_bad: int) -> None:
        """Log the final processing summary.

        Args:
            n_good: Number of valid conformers.
            n_total: Number of active conformers checked.
            n_bad: Number of excluded conformers.

        """
        if not self.logger:
            return

        basename = os.path.basename(self.ts_dir)
        if n_total == n_good:
            self.logger.success_msg(f"[Rot8] TS Check ({basename}): {n_good}/{n_total} torsional modes")
        else:
            self.logger.warn(f"[Rot8] TS Check ({basename}): {n_good}/{n_total} torsional, {n_bad} excluded")

    @staticmethod
    def _deactivate_in_checkpoint(checkpoint_path: str, bad_indices: list[int]) -> None:
        """Write a filtered checkpoint to ``.checkpoint_filtered.json``, preserving the original.

        Args:
            checkpoint_path: Path to the original checkpoint.
            bad_indices: Conformer numbers to mark as inactive.

        """
        with open(checkpoint_path) as f:
            raw = _parse_checkpoint(f.read())

        for conf in raw.values():
            if conf["number"] in bad_indices:
                conf["active"] = False

        filtered_path = os.path.join(os.path.dirname(checkpoint_path), ".checkpoint_filtered.json")
        with open(filtered_path, "w") as f:
            json.dump(raw, f, indent=4)

    @staticmethod
    def _write_conformer_xyz(xyz_path: str, raw: dict[str, Any], good_indices: list[int]) -> None:
        """Write good TS conformers to an XYZ file.

        The comment line holds the conformer number and its Gibbs energy
        (electronic energy when G is unavailable) of the last protocol step.

        Args:
            xyz_path: Output XYZ file path.
            raw: Parsed checkpoint keyed by conformer index.
            good_indices: Conformer numbers to write.

        """
        lines = []
        for key in sorted(raw.keys(), key=int):
            conf = raw[key]
            if conf["number"] not in good_indices or not conf.get("active", True):
                continue

            energies_raw = conf.get("energies", {}).get("data", conf.get("energies", {}))
            energy = 0.0

            if energies_raw:
                last_proto = max(energies_raw.keys(), key=int)
                rec_e = energies_raw[last_proto]
                g_val = rec_e.get("G")
                energy = g_val if g_val is not None and not np.isnan(g_val) else rec_e.get("E", 0.0)

            lines.append(f"{len(conf['atoms'])}")
            lines.append(f"CONFORMER {conf['number']} {energy:10f}")
            for sym, pos in zip(conf["atoms"], conf["last_geometry"]):
                lines.append(f"{sym}  {pos[0]:14.6f}  {pos[1]:14.6f}  {pos[2]:14.6f}")

        if lines:
            with open(xyz_path, "w") as f:
                f.write("\n".join(lines) + "\n")
