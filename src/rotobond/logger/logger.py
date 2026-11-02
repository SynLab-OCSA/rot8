import logging
import time
from typing import Any, Callable, Dict, Generator, List, Optional
from contextlib import contextmanager
from tabulate import tabulate

from rotobond.utils.title import title
from rotobond.utils.constants import DEBUG

DEFAULT_LEVEL: int = logging.DEBUG if DEBUG else logging.INFO


class Logger(logging.Logger):
    """Custom Logger class for rotobond.

    Inherits from :class:`logging.Logger` to ensure compatibility with the
    standard library logging framework, while providing enhanced UI methods
    for terminal output (tables, separator lines, progress tracking, etc.).
    """

    ARROW = "→"
    TICK = "✓"
    FAIL = "✗"
    WARNING_ICON = "⚠"
    INFO_ICON = ""
    TIMER_ICON = "⏱"

    def __init__(self, name: str, level: int = DEFAULT_LEVEL) -> None:
        """Initialize the Logger.

        Args:
            name (str): Logger name.
            level (int): Logging threshold level. Defaults to
                :data:`DEFAULT_LEVEL`.
        """
        super().__init__(name, level=level)
        self._timers: Dict[str, float] = {}

    def title_screen(self) -> None:
        """Print the ASCII art title screen."""
        self.info(title)

    def separator(self, text: str = "", char: str = "-", width: int = 60) -> None:
        """Print a visual separator line with optional centered text.

        Args:
            text (str): Optional text to center within the separator.
            char (str): Character repeated to form the separator line.
            width (int): Total width of the separator in characters.
        """
        if text:
            self.info(f"\n{char * width}")
            self.info(f"{text:^{width}}")
            self.info(f"{char * width}")
        else:
            self.info(f"{char * width}")

    def table(self, title: str, data: List[List[Any]], headers: List[str]) -> None:
        """Print a formatted table with a separator header.

        Args:
            title (str): Table title displayed in a header separator.
            data (List[List[Any]]): Table rows, each as a list of values.
            headers (List[str]): Column header strings.
        """
        self.separator(title, char="=")
        if not data:
            self.warning("No data to display in table.")
            return

        table_str = tabulate(
            data,
            headers=headers,
            tablefmt="simple",
            disable_numparse=True,
            numalign="right"
        )
        self.info("\n" + table_str + "\n")

    def success_final(self) -> None:
        """Print a final success message separator."""
        self.separator("Calculation correctly ended", char="=")

    def success_final_with_errors(self) -> None:
        """Print a partial-success message when some jobs found no TS."""
        self.separator("Some calculation correctly ended, but other NO CI located", char="~")

    def critical_final(self) -> None:
        """Print a critical-failure message when no TS was detected."""
        self.separator("NO CI detected. Check the input and log files", char="*")

    def success(self, message: str) -> None:
        """Log a success message prefixed with a checkmark icon.

        Args:
            message (str): The success message to display.
        """
        self.info(f"{self.TICK} {message}")

    def fail(self, message: str) -> None:
        """Log a failure message prefixed with a cross icon.

        Args:
            message (str): The failure message to display.
        """
        self.error(f"{self.FAIL} {message}")

    def critical_error(self, error_type: str, message: str) -> None:
        """Log a critical error inside a visually prominent error box.

        Args:
            error_type (str): Short label for the error category.
            message (str): Detailed error description.
        """
        self.separator("CRITICAL ERROR", char="!", width=70)
        self.critical(f"Type:    {error_type}")
        self.critical(f"Message: {message}")
        self.separator(char="!", width=70)

    @contextmanager
    def track_workflow_step(self, step_name: str, step_num: Optional[int] = None) -> Generator[None, None, None]:
        """Context manager that times and logs a workflow step.

        Args:
            step_name (str): Name of the workflow step.
            step_num (Optional[int]): Step number for display prefix.

        Yields:
            None
        """
        prefix = f"STEP {step_num}: " if step_num else ""
        self.separator(f"{prefix}{step_name}", char="-")
        start_time = time.perf_counter()

        try:
            yield
            elapsed = time.perf_counter() - start_time
            self.success(f"Completed {step_name} in {elapsed:.2f}s")
        except Exception as e:
            elapsed = time.perf_counter() - start_time
            self.fail(f"Failed {step_name} after {elapsed:.2f}s: {str(e)}")
            raise e

    @contextmanager
    def track_optimization(
        self,
        label: str,
        fmax: float,
        maxstep: int,
        get_energy_func: Optional[Callable[[], float]] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Context manager that times and logs an optimization run.

        The caller may set ``status["converged"] = False`` on the yielded dict
        to report a run that hit ``maxstep`` without converging. Exceptions
        raised inside the block are logged and re-raised.

        Args:
            label (str): Short label identifying the optimization.
            fmax (float): Force convergence threshold in eV/Å.
            maxstep (int): Maximum number of optimization steps.
            get_energy_func (Optional[Callable[[], float]]): Optional callable
                that returns the current energy for display.

        Yields:
            Dict[str, Any]: Mutable status dict for the caller.
        """
        self.info(f"{self.ARROW} Optimizing: {label:<8}")
        self.debug(f"    Config     | fmax = {fmax} eV/Å | maxstep = {maxstep}")
        start_time = time.perf_counter()

        status: Dict[str, Any] = {"converged": True}
        try:
            yield status
        except Exception as e:
            elapsed = time.perf_counter() - start_time
            self.error(f"Optimization '{label}' failed after {elapsed:.2f}s: {e}")
            raise

        elapsed = time.perf_counter() - start_time
        energy_str = f" | E = {get_energy_func():>10.4f} eV" if get_energy_func else ""
        if status.get("converged") is False:
            self.warning(
                f"{self.WARNING_ICON} Not converged: {label:<11} after {maxstep} steps "
                f"(fmax = {fmax} eV/Å) in {elapsed:.2f}s{energy_str}"
            )
        else:
            self.success(f"Optimized: {label:<15} in {elapsed:.2f}s{energy_str}")

    def cli_startup(self, n_jobs: int, input_file: str) -> None:
        """Log the startup message with job count and input file path.

        Args:
            n_jobs (int): Number of geometry conformers loaded.
            input_file (str): Path to the input XYZ file.
        """
        self.info(f"{self.INFO_ICON} Loaded {n_jobs} geometries from {input_file}")

    def cli_resource_warning(self, cpu: int, min_cpu: int) -> None:
        """Log a warning when CPU count is low.

        Args:
            cpu (int): Available CPU count.
            min_cpu (int): Minimum CPU per job.
        """
        self.warning(f"CPU count ({cpu}) is low. Forcing minimum to {min_cpu}.")

    def cli_submission(self, n_jobs: int) -> None:
        """Log the start of workflow execution.

        Args:
            n_jobs (int): Number of jobs being submitted to the pool.
        """
        self.separator("WORKFLOW EXECUTION")
        self.info(f"{self.ARROW} Submitting {n_jobs} jobs to pool...")

    def cli_job_collected(self, job_id: int, energy: float) -> None:
        """Log that a job result has been collected.

        Args:
            job_id (int): Job identifier.
            energy (float): Final energy in eV.
        """
        self.debug(f"[JOB {job_id:03d}] Result collected (E={energy:.4f} eV)")

    def cli_job_failed(self, job_id: int) -> None:
        """Log that a job result collection failed.

        Args:
            job_id (int): Job identifier.
        """
        self.fail(f"[JOB {job_id:03d}] Result collection failed.")

    def cli_abort(self) -> None:
        """Log an abort message triggered by Ctrl+C."""
        self.warning("\n[CTRL+C] Immediate STOP...")
        self.critical_error("ABORT", "Forcing shutdown of all workers.")

    def cli_summary(self, n_saved: int, total: int, filename: str, elapsed: str) -> None:
        """Log the final job summary.

        Args:
            n_saved (int): Number of transition states saved.
            total (int): Total number of input conformers.
            filename (str): Output XYZ file name.
            elapsed (str): Elapsed time string.
        """
        self.success(f"Saved {n_saved}/{total} Transition States to '{filename}'")
        self.success(f"Elapsed Time: {elapsed}")

    def cli_no_ts(self) -> None:
        """Log a warning that no transition states were found."""
        self.warning("No Transition States found.")

    def job_start(self, job_id: int, cpus: int, work_dir: str, global_logger: bool = False) -> None:
        """Log the start of a job.

        Args:
            job_id (int): Job identifier.
            cpus (int): Number of CPUs assigned.
            work_dir (str): Working directory path.
            global_logger (bool): If True, use a compact single-line log
                format instead of a full section header.
        """
        if global_logger:
            self.info(f"{self.ARROW} [JOB {job_id:03d}] STARTED in '{work_dir}'")
        else:
            self.separator(f"JOB ID {job_id:03d}", char="=")
            self.table("Job Configuration", [["CPUs Assigned", cpus]], ["Parameter", "Value"])

    def job_end(self, job_id: int, energy: float) -> None:
        """Log successful completion of a job.

        Args:
            job_id (int): Job identifier.
            energy (float): Transition state energy in eV.
        """
        self.success(f"[JOB {job_id:03d}] CONVERGED. TS Energy: {energy:.4f} eV")

    def job_fail(self, job_id: int, error_msg: str) -> None:
        """Log job failure.

        Args:
            job_id (int): Job identifier.
            error_msg (str): Description of the error.
        """
        self.fail(f"[JOB {job_id:03d}] FAILED. Error: {error_msg}")

    def workflow_step(self, step_name: str, step_num: Optional[int] = None) -> None:
        """Log a workflow step separator.

        Args:
            step_name (str): Name of the step.
            step_num (Optional[int]): Step number for display prefix.
        """
        prefix = f"STEP {step_num}: " if step_num else ""
        self.separator(f"{prefix}{step_name}", char="-")

    def calc_init(self, engine: str, method: str, solvent: Optional[str] = None) -> None:
        """Log calculator initialization.

        Args:
            engine (str): Calculator engine name.
            method (str): Calculator method / checkpoint file.
            solvent (Optional[str]): Solvent name for implicit solvation, or
                None for gas phase.
        """
        solv_str = f"| Solvent ALPB({solvent})" if solvent else "| Gas Phase"
        self.info(f"Initializing {engine} (Method: {method} {solv_str})")

    def calc_conversion_fail(self, error_msg: str) -> None:
        """Log a failure to convert to SinglePointCalculator.

        Args:
            error_msg (str): Error description.
        """
        self.warning(f"Could not convert to SinglePointCalculator: {error_msg}")

    def opt_start(self, label: str) -> None:
        """Log the start of an optimization.

        Args:
            label (str): Short label identifying the optimization.
        """
        self.debug(f"{self.ARROW} Optimizing: {label:<15}")

    def opt_constraint(self, description: str, count: int) -> None:
        """Log constraint information for an optimization.

        Args:
            description (str): Description of the constraint type.
            count (int): Number of constrained items.
        """
        self.info(f"    Constraint | {count:>3} {description}")

    def opt_end(self, label: str, energy: float) -> None:
        """Log successful optimization completion.

        Args:
            label (str): Short label identifying the optimization.
            energy (float): Final energy in eV.
        """
        self.success(f"Optimized: {label:<15} | E = {energy:>10.4f} eV")

    def opt_fail(self, label: str, error_msg: str) -> None:
        """Log optimization failure.

        Args:
            label (str): Short label identifying the optimization.
            error_msg (str): Description of the error.
        """
        self.error(f"Optimization '{label}' failed: {error_msg}. Proceeding with partial geometry.")

    def geom_empty_mask(self) -> None:
        """Log a warning when the rotation mask is empty."""
        self.warning("Empty rotation mask detected. Returning unmodified positions.")

    def neb_path_building(self, n_images: int, angle: float) -> None:
        """Log the NEB path building step.

        Args:
            n_images (int): Number of intermediate NEB images.
            angle (float): Rotation angle in degrees.
        """
        self.info(f"{self.ARROW} Building rotational pathway ({n_images} intermediate images, {angle}°)...")

    def neb_idpp_smoothing(self) -> None:
        """Log IDPP potential smoothing of the NEB path."""
        self.info(f"{self.INFO_ICON} Smoothing path with IDPP potential (Steric relaxation)...")

    def neb_init(self, method: str, n_images: int, work_dir: str) -> None:
        """Log NEB initialization.

        Args:
            method (str): Calculator method name.
            n_images (int): Total number of images (including endpoints).
            work_dir (str): Working directory for the NEB calculation.
        """
        self.separator("NEB OPTIMIZATION", char="=")
        self.info(f"{self.INFO_ICON} Initializing DyNEB (Method: {method} | Images: {n_images-2} with R and P | Dir: {work_dir})")

    def neb_phase_start(self, phase: int, climb: bool, fmax: float, max_steps: int) -> None:
        """Log the start of an NEB phase.

        Args:
            phase (int): Phase number (1 or 2).
            climb (bool): Whether climbing-image mode is active.
            fmax (float): Force convergence threshold in eV/Å.
            max_steps (int): Maximum number of optimization steps.
        """
        self.info(f"{self.ARROW} Phase {phase}/2: climb={climb} | fmax={fmax} | max_steps={max_steps}")

    def neb_iter(self, phase: str, step: int, barrier: float, fmax: float) -> None:
        """Log an NEB iteration.

        Args:
            phase (str): Phase label (e.g. "pre-relax" or "CI").
            step (int): Current iteration number.
            barrier (float): Current barrier height in eV.
            fmax (float): Current maximum force in eV/Å.
        """
        self.debug(f"    [NEB {phase:<10}] Step: {step:>4} | Barrier: {barrier:>7.4f} eV | Fmax: {fmax:>6.2f} eV/A")

    def neb_phase_end(self, phase: int, steps: int, max_steps: int) -> None:
        """Log the end of an NEB phase.

        Args:
            phase (int): Phase number that finished.
            steps (int): Number of steps taken.
            max_steps (int): Maximum allowed steps.
        """
        self.info(f"Phase {phase} finished in {steps}/{max_steps} steps.")

    def neb_fail(self, phase: int, step: int, error_msg: str) -> None:
        """Log an NEB failure.

        Args:
            phase (int): Phase number where the failure occurred.
            step (int): Step number at which it failed.
            error_msg (str): Description of the error.
        """
        self.error(f"NEB Phase {phase} failed at step {step}: {error_msg}")

    def neb_ts_saved(self, idx: int, energy: float, filename: str) -> None:
        """Log that a transition state has been extracted and saved.

        Args:
            idx (int): Image index of the TS.
            energy (float): TS energy in eV.
            filename (str): Path to the saved XYZ file.
        """
        self.info(f"TS extracted: image {idx} | E={energy:.4f} eV -> {filename}")
