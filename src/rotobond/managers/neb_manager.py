"""Nudged Elastic Band path construction, optimization and TS extraction."""

from collections.abc import Callable

from ase.mep import NEB, DyNEB
from ase.optimize import LBFGS
from ase.io import write
from ase import Atoms

import numpy as np
import numpy.typing as npt

from pathlib import Path

from rotobond.logger.logger import Logger
from rotobond.utils.silencer import silence_calculator
from rotobond.utils.constants import EV_TO_KCAL
from rotobond.utils.path_energies import save_path_energies
from rotobond.core.transform import apply_rodrigues_rotation
from rotobond.managers.optimization_manager import OptimizationManager

import matplotlib.pyplot as plt


class NEBManager:
    """Manager for Nudged Elastic Band (NEB) calculations and TS extraction.

    Uses a two-phase strategy on a single LBFGS optimizer instance:

    **Phase 1 — Pre-relaxation** (``climb=False``)
        Relaxes the band with a loose force threshold to avoid activating
        climbing-image dynamics on a poorly converged path.

    **Phase 2 — Climbing Image** (``climb=True``)
        Activated in-place on the same optimizer after Phase 1 completes.
        Locates the transition state precisely without resetting positions.

    Attributes:
        logger: Logger instance.
        n_images: Number of intermediate images.
        fmax_ci: Force threshold for the climbing-image phase (eV/Ang).
        fmax_prerelax: Force threshold for the pre-relaxation phase (eV/Ang).
        max_steps_prerelax: Maximum steps for the pre-relaxation phase.
        max_steps_ci: Maximum steps for the climbing-image phase.
        save_interval: Save path snapshot every N steps.
        parallel: Whether parallel image calculation is enabled.
        work_dir: Working directory for output files.

    """

    def __init__(
        self,
        logger: Logger,
        n_images: int,
        work_dir: str | Path,
        fmax_ci: float = 0.15,
        fmax_prerelax: float = 0.50,
        max_steps_prerelax: int = 100,
        max_steps_ci: int = 400,
        save_interval: int = 10,
        parallel: bool = False,
    ) -> None:
        """Initialize the NEB manager.

        Args:
            logger: Logger instance.
            n_images: Number of intermediate images.
            work_dir: Working directory for output files.
            fmax_ci: Force convergence threshold for climbing-image phase
                (eV/Ang).
            fmax_prerelax: Force threshold for pre-relaxation phase (eV/Ang).
            max_steps_prerelax: Maximum steps for pre-relaxation phase.
            max_steps_ci: Maximum steps for climbing-image phase.
            save_interval: Save path snapshot every N steps.
            parallel: Enable parallel image calculation.

        """
        self.logger = logger
        self.n_images = n_images
        self.fmax_ci = fmax_ci
        self.fmax_prerelax = fmax_prerelax
        self.max_steps_prerelax = max_steps_prerelax
        self.max_steps_ci = max_steps_ci
        self.save_interval = save_interval
        self.parallel = parallel
        self.work_dir = Path(work_dir)

    def upsample_path(self, coarse_images: list[Atoms], extra_points_per_segment: int = 1, method: str = 'idpp') -> list[Atoms]:
        """Upsample a coarse band by interpolating additional images between existing ones.

        Processes each adjacent pair of images and inserts interpolated
        structures using the specified NEB interpolation method.

        Args:
            coarse_images: Input band with images to upsample.
            extra_points_per_segment: Number of extra images to insert
                between each adjacent pair.
            method: Interpolation method ('idpp' or 'linear').

        Returns:
            List of upsampled images including endpoints.

        """
        self.logger.info(f"{self.logger.INFO_ICON} Upsampling path via Piecewise {method.upper()} ({extra_points_per_segment} extra imgs/segment)")

        fine_path = [coarse_images[0].copy()]
        segment_len = extra_points_per_segment + 2

        for i in range(len(coarse_images) - 1):
            imgA = coarse_images[i]
            imgB = coarse_images[i + 1]

            segment = [imgA.copy() for _ in range(segment_len)]
            segment[-1] = imgB.copy()

            mini_neb = NEB(segment, method="improvedtangent")
            mini_neb.interpolate(method=method)

            fine_path.extend(segment[1:])

        self.logger.success(f"Path expanded from {len(coarse_images)} to {len(fine_path)} images.")
        return fine_path

    def create_optimized_neb_images(
        self,
        opt_manager: OptimizationManager,
        constraints_list: list[list[int]],
        reactant: Atoms,
        dihedral_indices: list[int],
        angle: float,
        moving_mask: list[int],
        extend: bool = False
    ) -> list[Atoms]:
        """Generate the initial image band by sequential rotation and relaxation.

        Starting from the reactant, each successive image is generated by
        rotating the moving fragment by a fixed dihedral increment and
        relaxing the structure with constraints.

        Args:
            opt_manager: Optimization manager for image relaxation.
            constraints_list: Topology constraints for optimization.
            reactant: Optimized reactant structure.
            dihedral_indices: Four dihedral atom indices [i, j, k, l].
            angle: Total rotation angle in degrees.
            moving_mask: Indices of atoms in the rotating fragment.
            extend: Whether to upsample the resulting path.

        Returns:
            List of relaxed images forming the initial NEB path.

        """
        self.logger.neb_path_building(self.n_images, angle)

        images = [reactant]
        d_angle = angle / self.n_images

        for i in range(self.n_images + 1):
            img = reactant.copy()
            img.positions = apply_rodrigues_rotation(
                atoms=images[-1],
                indices=dihedral_indices,
                angle_deg=d_angle,
                mask=moving_mask,
                logger=self.logger
            )
            img.calc = reactant.calc

            is_product = (i == self.n_images)
            is_middle = (i == self.n_images // 2)

            img = opt_manager.run_optimization(
                atoms=img,
                label=f"IMG {i}" if not is_product else "PROD",
                constraints_config=constraints_list,
                maxstep=(200 if not is_product else 500),
                spatial_maxstep=(
                    0.2 if is_product else
                    0.05 if is_middle else
                    0.1
                ),
                # Intermediate images only need a rough relaxation; the product
                # uses the user threshold so it matches the reactant.
                fmax=(None if is_product else 0.15),
            )
            images.append(img)

        write(self.work_dir / "product_opt.xyz", images[-1], format='xyz')

        if extend:
            dense_images = self.upsample_path(images, extra_points_per_segment=1, method='idpp')
            for img in dense_images:
                img.calc = reactant.calc
            return dense_images

        return images

    @silence_calculator
    def run_neb(self, images: list[Atoms]) -> tuple[list[Atoms], int, float]:
        """Run the two-phase NEB optimisation on a pre-built image list.

        Phase 1 — Pre-relaxation (``climb=False``):
            Relaxes the band with a loose convergence threshold.
        Phase 2 — Climbing Image (``climb=True``):
            Locates the transition state precisely on the same LBFGS
            optimizer.

        Args:
            images: Reactant + intermediate images + Product. Calculators
                must already be assigned.

        Returns:
            Tuple of (optimized_path, climbing_image_index, max_energy).

        """
        n_total = len(images)

        in_path_trj = self.work_dir / 'initial_pathway.xyz'
        write(in_path_trj, images, format='xyz')

        neb = DyNEB(
            images,
            climb=False,
            fmax=self.fmax_ci,
            method="improvedtangent",
            scale_fmax=1,
            allow_shared_calculator=True,
        )
        self.logger.neb_init(neb.method, n_total, str(self.work_dir))

        def _make_callback(opt: LBFGS, phase_label: list[str]) -> Callable[[], None]:
            """Build the per-step NEB progress logging callback.

            Args:
                opt: Optimizer whose step counter is reported.
                phase_label: Single-element list holding the current phase
                    label; mutated in place between phases.

            Returns:
                Callback logging barrier height and max force.

            """
            def _callback() -> None:
                """Log the current barrier height and maximum NEB force."""
                step = opt.nsteps
                try:
                    energies = np.array([img.get_potential_energy() for img in images])
                except Exception:
                    return

                barrier = float(np.max(energies[1:-1]) - energies[0]) if n_total > 2 else 0.0
                try:
                    all_forces = neb.get_forces().reshape(-1, 3)
                    fmax_val = float(np.sqrt((all_forces ** 2).sum(axis=1).max()))
                except Exception:
                    fmax_val = float("nan")

                self.logger.neb_iter(phase_label[0], step, barrier, fmax_val)
            return _callback

        # Phase 1 — Pre-relaxation (LBFGS)
        optimizer = LBFGS(neb, logfile=None)  # type: ignore[arg-type]
        phase_label = ["1-prerelax"]
        optimizer.attach(_make_callback(optimizer, phase_label), interval=1)

        self.logger.neb_phase_start(1, False, self.fmax_prerelax, self.max_steps_prerelax)

        try:
            neb.fmax = self.fmax_prerelax
            optimizer.run(fmax=self.fmax_prerelax, steps=self.max_steps_prerelax)
        except Exception as e:
            self.logger.neb_fail(1, optimizer.nsteps, str(e))
            raise RuntimeError(f"NEB pre-relaxation failed: {e}") from e

        self.logger.neb_phase_end(1, optimizer.nsteps, self.max_steps_prerelax)

        # Phase 2 — Climbing Image (LBFGS)
        self.logger.neb_phase_start(2, True, self.fmax_ci, self.max_steps_ci)
        phase_label[0] = "2-ci"
        neb.climb = True
        neb.fmax = self.fmax_ci

        try:
            optimizer.run(
                fmax=self.fmax_ci,
                steps=self.max_steps_ci,
            )

            self.logger.neb_phase_end(2, optimizer.nsteps, self.max_steps_ci)

            energies = np.array([img.get_potential_energy() for img in images])

            mep_path = self.work_dir / 'converged_MEP.xyz'
            plot_path = self.work_dir / 'converged_MEP.png'

        except Exception as e:
            self.logger.neb_fail(2, optimizer.nsteps, str(e))
            energies = np.array([img.get_potential_energy() for img in images])
            mep_path = self.work_dir / 'non_converged_MEP.xyz'
            plot_path = self.work_dir / 'non_converged_MEP.png'

        idx_ts = int(np.argmax(energies[1:-1])) + 1

        write(mep_path, images, format='xyz')
        save_path_energies(mep_path, energies)
        self._dump_plot(energies, plot_path)

        return images, idx_ts, max(energies)

    def save_transition_state(self, image: Atoms, idx: int, energy: float, filename: str | Path) -> Atoms:
        """Save the climbing-image transition state geometry to file.

        Args:
            image: The optimised NEB climbing-image geometry.
            idx: The index of the climbing image along the path.
            energy: The energy of the climbing image.
            filename: Output XYZ file path.

        Returns:
            The transition state structure with energy stored in
            ``image.info['E']``.

        """
        image.info['E'] = f'{energy:.10f}'
        write(filename, image, format='xyz')
        self.logger.neb_ts_saved(idx, energy, filename)
        return image

    def _dump_plot(self, energies: npt.NDArray[np.float64], fname: str | Path) -> None:
        """Generate and save a plot of the minimum energy path.

        Args:
            energies: Array of image energies.
            fname: Output image file path.

        """
        fig, ax = plt.subplots()

        ax.set_title("Converged NEB")
        ax.set_xlabel("Reaction Coordinate")
        ax.set_ylabel("Energy [kcal/mol]")
        rel_en = (energies - min(energies)) * EV_TO_KCAL
        ax.plot(rel_en)

        dat_path = self.work_dir / 'NEB_converged.dat'
        with open(dat_path, "w") as f:
            f.write('\n'.join([f'{i}' for i in rel_en]))

        plt.savefig(fname, dpi=200)
        plt.close(fig)
