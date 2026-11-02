"""Generate XYZ animations of the imaginary-frequency normal mode for TS conformers."""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Iterable, List, Optional

import numpy as np
from ase import Atoms

from rot8.analysis.report import _parse_checkpoint
from rot8.analysis.ts_checker import find_freq_record, find_imaginary_mode

N_FRAMES = 20
AMPLITUDE = 0.4


def _mass_weighted_displacement(normal_mode: np.ndarray, masses: np.ndarray
                                ) -> np.ndarray:
    mode_cart = normal_mode / np.sqrt(masses)[:, None]
    norm = np.linalg.norm(mode_cart)
    if norm < 1e-15:
        return np.zeros_like(mode_cart)
    return mode_cart / norm


def _generate_frames(geom: np.ndarray, disp: np.ndarray, n_frames: int,
                     amplitude: float) -> list[np.ndarray]:
    frames = []
    for i in range(n_frames):
        t = -1.0 + 2.0 * i / (n_frames - 1) if n_frames > 1 else 0.0
        frames.append(geom + t * amplitude * disp)
    return frames


def write_movie_xyz(out_path: str, atoms_symbols: List[str], geometry: np.ndarray,
                    frames: List[np.ndarray], imag_freq: float,
                    conf_number: int, label: str = "") -> None:
    lines = []
    for i, frame in enumerate(frames):
        comment = f"CONFORMER {conf_number}  imag_freq={imag_freq:.1f} cm-1  frame={i+1}/{len(frames)}"
        if label:
            comment += f"  {label}"
        lines.append(f"{len(atoms_symbols)}")
        lines.append(comment)
        for sym, pos in zip(atoms_symbols, frame.tolist()):
            lines.append(f"{sym}  {pos[0]:14.6f}  {pos[1]:14.6f}  {pos[2]:14.6f}")

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def process_ts_dir(ts_dir: str, dihedral: Optional[List[int]] = None,
                   n_frames: int = N_FRAMES, amplitude: float = AMPLITUDE,
                   conf_numbers: Optional[Iterable[int]] = None) -> int:
    """Write one imaginary-mode movie per active conformer.

    When ``conf_numbers`` is given, only those conformers get a movie and
    stale movies of the other ones are removed.
    """
    ckpt_path = os.path.join(ts_dir, "checkpoint.json")
    if not os.path.isfile(ckpt_path):
        print(f"  [SKIP] no checkpoint.json in {ts_dir}")
        return 0

    with open(ckpt_path) as f:
        raw = _parse_checkpoint(f.read())

    wanted = set(conf_numbers) if conf_numbers is not None else None

    n_written = 0
    for key in sorted(raw.keys(), key=int):
        conf = raw[key]
        conf_num = conf.get("number", int(key) + 1)
        out_path = os.path.join(ts_dir, f"imag_mode_conf_{conf_num}.xyz")

        if wanted is not None and conf_num not in wanted:
            if os.path.isfile(out_path):
                os.remove(out_path)
            continue
        if not conf.get("active", True):
            continue

        atoms_symbols = conf.get("atoms", [])
        geom = np.array(conf.get("last_geometry"))
        if geom.size == 0:
            continue

        rec = find_freq_record(conf)
        if rec is None:
            continue

        freqs = np.array(rec["Freq"])
        normal_modes = np.array(rec["NormalModes"])

        result = find_imaginary_mode(freqs, normal_modes)
        if result is None:
            continue

        imag_freq, normal_mode = result
        masses = Atoms(symbols=atoms_symbols, positions=geom).get_masses()
        disp = _mass_weighted_displacement(normal_mode, masses)

        if np.allclose(disp, 0):
            continue

        frames = _generate_frames(geom, disp, n_frames, amplitude)

        write_movie_xyz(out_path, atoms_symbols, geom, frames, imag_freq,
                        conf_num, label=os.path.basename(ts_dir))

        n_written += 1

    return n_written


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate XYZ movies of imaginary-frequency modes for each TS conformer."
    )
    ap.add_argument("workdir", help="Rot8 working directory")
    ap.add_argument("--frames", type=int, default=N_FRAMES,
                    help=f"Number of frames per movie (default: {N_FRAMES})")
    ap.add_argument("--amplitude", type=float, default=AMPLITUDE,
                    help=f"Displacement amplitude in Angstrom (default: {AMPLITUDE})")
    args = ap.parse_args()

    workdir = os.path.abspath(args.workdir)

    ts_dirs: List[str] = []
    for d in sorted(glob.glob(os.path.join(workdir, "step_*"))):
        basename = os.path.basename(d)
        if basename.endswith("_TS") and os.path.isfile(os.path.join(d, "checkpoint.json")):
            ts_dirs.append(d)

    if not ts_dirs:
        print(f"[ERROR] No TS directories with checkpoint.json found in {workdir}")
        sys.exit(1)

    total = 0
    for ts_dir in ts_dirs:
        basename = os.path.basename(ts_dir)
        n = process_ts_dir(ts_dir, n_frames=args.frames, amplitude=args.amplitude)
        total += n
        print(f"  [{basename}] {n} movie(s) written")

    print(f"[DONE] {total} movies written across {len(ts_dirs)} TS directories")


if __name__ == "__main__":
    main()
