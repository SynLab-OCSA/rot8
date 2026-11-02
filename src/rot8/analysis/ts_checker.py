"""Transition-state conformer validation for rot8."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
from ase import Atoms

from rot8.analysis.report import _parse_checkpoint
from rot8.core.dihedral import _classify_hybridization, _get_neighbors, _signed_diff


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

    A conformer is considered valid when it has an imaginary frequency below
    -IMAG_THRESHOLD (-20 cm\u207b\u00b9) and a normal-mode dihedral change exceeding
    TORSIONAL_DEG_THRESHOLD (3.0\u00b0) for at least one substituent pair.
    """

    IMAG_THRESHOLD = 20.0
    TORSIONAL_DEG_THRESHOLD = 3.0
    DISPLACEMENT_STEP = 0.4

    def __init__(self, ts_dir: str, dihedral: List[int], logger: Any = None,
                 checkpoint_path: Optional[str] = None, out_dir: Optional[str] = None,
                 gs_threshold: Optional[float] = None,
                 torsional_threshold: Optional[float] = None) -> None:
        self.ts_dir = ts_dir
        self.dihedral = dihedral
        self.logger = logger
        self.checkpoint_path = checkpoint_path or os.path.join(ts_dir, "checkpoint.json")
        self.out_dir = out_dir or ts_dir
        self.gs_threshold = gs_threshold
        self.torsional_threshold = (torsional_threshold if torsional_threshold is not None
                                    else self.TORSIONAL_DEG_THRESHOLD)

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
                if not self._is_far_from_gs(ts_conf):
                    bad_indices.append(conf_num)
                    n_gs_proximal += 1
                    if self.logger:
                        self.logger.warn(f"  Conf {conf_num}: dihedral too close to GS reference, excluded")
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
                f"- not torsional (max \u0394dih={result['max_delta_dih']:.1f}\u00b0)"
            )

        return is_ok

    def _check_conformer(
        self, geom: np.ndarray, normal_modes: np.ndarray, freqs: np.ndarray, atoms_symbols: List[str]
    ) -> Optional[Dict]:
        """Analyse imaginary mode via geometric displacement limits."""
        i, j, k, l = self.dihedral
        atoms_obj = Atoms(symbols=atoms_symbols, positions=geom)

        result = find_imaginary_mode(freqs, normal_modes, self.IMAG_THRESHOLD)
        if result is None:
            return self._fail_result()
        imag_freq, normal_mode = result

        # Extract pure Cartesian displacements and normalize
        masses = atoms_obj.get_masses()
        mode_cart = normal_mode / np.sqrt(masses)[:, None]
        mode_norm = mode_cart / np.linalg.norm(mode_cart)

        # Create displaced geometries
        geom_plus = geom + self.DISPLACEMENT_STEP * mode_norm
        geom_minus = geom - self.DISPLACEMENT_STEP * mode_norm

        # Find neighbours of central atoms (excluding each other)
        neigh_j = [n for n in _get_neighbors(atoms_obj, j) if n != k]
        neigh_k = [n for n in _get_neighbors(atoms_obj, k) if n != j]

        atoms_plus = Atoms(symbols=atoms_symbols, positions=geom_plus)
        atoms_minus = Atoms(symbols=atoms_symbols, positions=geom_minus)

        max_delta_dih = 0.0
        for nj in neigh_j:
            for nk in neigh_k:
                dih_plus = atoms_plus.get_dihedral(nj, j, k, nk)
                dih_minus = atoms_minus.get_dihedral(nj, j, k, nk)
                delta = abs(_signed_diff(dih_plus, dih_minus))
                max_delta_dih = max(max_delta_dih, delta)

        is_torsional = max_delta_dih > self.torsional_threshold

        return {
            "imag_freq": float(imag_freq),
            "is_torsional": is_torsional,
            "max_delta_dih": max_delta_dih,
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
        i, j, k, l = self.dihedral
        geom = np.array(ts_conf["last_geometry"])
        atoms_symbols = ts_conf["atoms"]

        try:
            atoms = Atoms(symbols=atoms_symbols, positions=geom)
            ts_dih = atoms.get_dihedral(i, j, k, l)
        except Exception as e:
            # An unreadable geometry cannot be validated: reject it.
            if self.logger:
                self.logger.warn(f"  Conf {ts_conf.get('number', '?')}: cannot compute TS dihedral ({e})")
            return False

        hyb, _, _ = _classify_hybridization(atoms, j, k)
        references, threshold = self._gs_reference_dihedrals(hyb)
        if self.gs_threshold is not None:
            threshold = self.gs_threshold

        min_diff = min(abs(_signed_diff(ts_dih, ref)) for ref in references)
        return min_diff > threshold

    @staticmethod
    def _fail_result() -> Dict:
        """Return standardized fail dictionary."""
        return {
            "imag_freq": 0.0,
            "is_torsional": False,
            "max_delta_dih": 0.0,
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
