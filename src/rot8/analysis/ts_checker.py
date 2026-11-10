"""Transition-state conformer validation for rot8."""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from ase import Atoms

from rot8.analysis.report import _parse_checkpoint
from rot8.core.dihedral import _classify_hybridization, _signed_diff, neighbor_lists

# Two torsional deltas closer than this (degrees) count as a tie for the dominant bond
_DOMINANCE_TOL = 1e-6


def find_imaginary_mode(
    freqs: np.ndarray, normal_modes: np.ndarray, threshold: float = 20.0
) -> Optional[tuple[float, np.ndarray]]:
    imag_idx = np.where(freqs < -threshold)[0]
    if len(imag_idx) == 0:
        return None
    mode_idx = imag_idx[np.argmin(freqs[imag_idx])]
    imag_freq = freqs[mode_idx]
    neg_before = int(np.sum(freqs[:mode_idx] < 0))
    if neg_before >= len(normal_modes):
        return None
    return float(imag_freq), np.array(normal_modes[neg_before])


def torsion_deltas(atoms: Atoms, mode_norm: np.ndarray, step: float
                   ) -> Dict[Tuple[int, int], float]:
    """Torsional change of every bond along a displacement.

    For each bond a-b (a < b) where both atoms have other neighbors, returns the
    max |dih(x-a-b-y; +step) - dih(x-a-b-y; -step)| over the neighbor pairs x, y.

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
    out: Dict[Tuple[int, int], float] = {}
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


def collect_gs_dihedrals(workdir: str, dihedral: List[int]) -> List[float]:
    """Dihedral i-j-k-l of every active conformer in the ``step_*_GS`` checkpoints."""
    out: List[float] = []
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


def find_freq_record(conf: dict) -> Optional[dict]:
    """Return the latest protocol-step record carrying frequencies and normal modes."""
    energies_raw = conf.get("energies", {}).get("data", conf.get("energies", {}))
    for key in sorted(energies_raw.keys(), key=int, reverse=True):
        rec = energies_raw[key]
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
    """

    IMAG_THRESHOLD = 20.0
    TORSIONAL_DEG_THRESHOLD = 3.0
    DISPLACEMENT_STEP = 0.4
    MAX_IMAG = 1
    DGS_MIN = 10.0

    def __init__(self, ts_dir: str, dihedral: List[int], logger: Any = None,
                 checkpoint_path: Optional[str] = None, out_dir: Optional[str] = None,
                 gs_threshold: Optional[float] = None,
                 torsional_threshold: Optional[float] = None,
                 require_dominant: bool = True,
                 max_imag: Optional[int] = MAX_IMAG,
                 gs_dihedrals: Optional[List[float]] = None,
                 dgs_min: float = DGS_MIN) -> None:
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

    def run(self) -> Tuple[List[int], List[int]]:
        """Run the TS validation on all conformers in the checkpoint."""
        checkpoint_path = self.checkpoint_path

        if not os.path.isfile(checkpoint_path):
            if self.logger:
                self.logger.warn(f"[Rot8] TS Check: no checkpoint.json in {self.ts_dir}")
            return [], []

        with open(checkpoint_path) as f:
            raw = _parse_checkpoint(f.read())

        good_indices, bad_indices = [], []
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

    def _validate_single(self, conf: dict, atoms_symbols: List[str]) -> bool:
        """Extract data and validate a single conformer."""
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
        self, geom: np.ndarray, normal_modes: np.ndarray, freqs: np.ndarray, atoms_symbols: List[str]
    ) -> Optional[Dict]:
        """Analyse imaginary mode via geometric displacement limits."""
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
        refs = {
            "sp3-sp3": ([60.0, 180.0, 300.0], 15.0),
            "sp3-sp2": ([30.0, 90.0, 150.0, 210.0, 270.0, 330.0], 2.0),
            "sp2-sp2": ([90.0, 270.0], 10.0),
        }
        return refs.get(hyb, ([0.0], 15.0))

    def _is_far_from_gs(self, ts_conf: dict) -> bool:
        return self._gs_proximity_reason(ts_conf) is None

    def _gs_proximity_reason(self, ts_conf: dict) -> Optional[str]:
        """Why the TS dihedral is too close to a ground state (None if it is not)."""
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
    def _fail_result() -> Dict:
        """Return standardized fail dictionary."""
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
        """Log final processing summary."""
        if not self.logger:
            return

        basename = os.path.basename(self.ts_dir)
        if n_total == n_good:
            self.logger.success_msg(f"[Rot8] TS Check ({basename}): {n_good}/{n_total} torsional modes")
        else:
            self.logger.warn(f"[Rot8] TS Check ({basename}): {n_good}/{n_total} torsional, {n_bad} excluded")

    @staticmethod
    def _deactivate_in_checkpoint(checkpoint_path: str, bad_indices: List[int]) -> None:
        """Write filtered checkpoint to .checkpoint_filtered.json (preserving original)."""
        with open(checkpoint_path) as f:
            raw = _parse_checkpoint(f.read())

        for conf in raw.values():
            if conf["number"] in bad_indices:
                conf["active"] = False

        filtered_path = os.path.join(os.path.dirname(checkpoint_path), ".checkpoint_filtered.json")
        with open(filtered_path, "w") as f:
            json.dump(raw, f, indent=4)

    @staticmethod
    def _write_conformer_xyz(xyz_path: str, raw: dict, good_indices: List[int]) -> None:
        """Write good TS conformers to an XYZ file."""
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
