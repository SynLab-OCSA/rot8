"""Tests for rotobond.logger.logger.

Logger methods are replaced by mocks to inspect calls, hence the
module-wide ``method-assign`` mypy exemption.
"""

# mypy: disable-error-code="method-assign"

import logging
from unittest.mock import MagicMock

import pytest

from rotobond.logger.logger import DEFAULT_LEVEL, Logger


class TestLoggerBasics:
    """Tests for ``Logger`` construction and attributes."""

    def test_default_level(self) -> None:
        """Use ``DEFAULT_LEVEL`` when no level is given."""
        log = Logger("test")
        assert log.level == DEFAULT_LEVEL

    def test_custom_level(self) -> None:
        """Apply a custom logging level."""
        log = Logger("test", level=logging.WARNING)
        assert log.level == logging.WARNING

    def test_icons_defined(self) -> None:
        """Define the arrow, tick and fail icons."""
        log = Logger("test")
        assert log.ARROW
        assert log.TICK
        assert log.FAIL

    def test_init_and_name(self) -> None:
        """Store the logger name and level."""
        log = Logger("my_logger", level=logging.INFO)
        assert log.name == "my_logger"
        assert log.level == logging.INFO


class TestLoggerUI:
    """Tests for the layout helpers of ``Logger``."""

    def test_title_screen(self) -> None:
        """Create an INFO logger for the title screen."""
        log = Logger("test", level=logging.INFO)
        assert log.level == logging.INFO

    def test_separator_with_text(self) -> None:
        """Emit three lines for a titled separator."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.separator("TEST SECTION", width=20)
        assert log.info.call_count == 3

    def test_separator_without_text(self) -> None:
        """Emit a single line for a plain separator."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.separator(width=10)
        assert log.info.call_count == 1

    def test_table_no_data(self) -> None:
        """Warn when the table has no rows."""
        log = Logger("test", level=logging.INFO)
        log.warning = MagicMock()
        log.table("Test", [], ["A", "B"])
        log.warning.assert_called_once()

    def test_table_with_data(self) -> None:
        """Log the table rows at INFO level."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.table("Test", [["a", 1]], ["Name", "Value"])
        assert log.info.call_count >= 1


class TestLoggerSemantics:
    """Tests for the semantic logging helpers of ``Logger``."""

    def test_success_final(self) -> None:
        """Log the final success banner."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.success_final()
        log.info.assert_called()

    def test_critical_final(self) -> None:
        """Log the final failure banner."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.critical_final()
        log.info.assert_called()

    def test_critical_error(self) -> None:
        """Log the error type and message at CRITICAL level."""
        log = Logger("test", level=logging.INFO)
        log.critical = MagicMock()
        log.critical_error("SomeType", "some message")
        log.critical.assert_any_call("Type:    SomeType")
        log.critical.assert_any_call("Message: some message")

    def test_success(self) -> None:
        """Log a success message once."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.success("it worked")
        log.info.assert_called_once()

    def test_fail(self) -> None:
        """Log a failure message at ERROR level."""
        log = Logger("test", level=logging.INFO)
        log.error = MagicMock()
        log.fail("it broke")
        log.error.assert_called_once()

    def test_cli_startup(self) -> None:
        """Log the CLI startup line."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.cli_startup(5, "test.xyz")
        log.info.assert_called_once()

    def test_cli_submission(self) -> None:
        """Log the job submission message."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.cli_submission(5)
        log.info.assert_called()

    def test_cli_summary(self) -> None:
        """Log two success lines in the CLI summary."""
        log = Logger("test", level=logging.INFO)
        log.success = MagicMock()
        log.cli_summary(3, 5, "out.xyz", "00:01:00")
        assert log.success.call_count == 2

    def test_cli_abort(self) -> None:
        """Warn and log a critical error on abort."""
        log = Logger("test", level=logging.INFO)
        log.warning = MagicMock()
        log.critical_error = MagicMock()
        log.cli_abort()
        log.warning.assert_called_once()
        log.critical_error.assert_called_once()

    def test_cli_resource_warning(self) -> None:
        """Warn about insufficient resources."""
        log = Logger("test", level=logging.INFO)
        log.warning = MagicMock()
        log.cli_resource_warning(4, 4)
        log.warning.assert_called_once()

    def test_job_start_local(self) -> None:
        """Log several lines for a local job start."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.job_start(0, 4, "conf_000", global_logger=False)
        assert log.info.call_count >= 2

    def test_job_start_global(self) -> None:
        """Log one line for a global job start."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.job_start(0, 4, "conf_000", global_logger=True)
        log.info.assert_called_once()

    def test_job_end(self) -> None:
        """Log a success line at job end."""
        log = Logger("test", level=logging.INFO)
        log.success = MagicMock()
        log.job_end(0, -100.5)
        log.success.assert_called_once()

    def test_job_fail(self) -> None:
        """Log an error line when a job fails."""
        log = Logger("test", level=logging.INFO)
        log.error = MagicMock()
        log.job_fail(1, "some error")
        log.error.assert_called_once()

    def test_calc_init(self) -> None:
        """Log the calculator initialisation."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.calc_init("AIMNet", "aimnet2.pt")
        log.info.assert_called_once()

    def test_calc_init_with_solvent(self) -> None:
        """Mention the solvent in the calculator initialisation."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.calc_init("TBLite", "GFN2-xTB", "water")
        args, _ = log.info.call_args
        assert "water" in args[0]

    def test_opt_start(self) -> None:
        """Log the optimisation start at DEBUG level."""
        log = Logger("test", level=logging.INFO)
        log.debug = MagicMock()
        log.opt_start("reactant")
        log.debug.assert_called_once()

    def test_opt_constraint(self) -> None:
        """Log the applied constraint."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.opt_constraint("frozen atoms", 3)
        log.info.assert_called_once()

    def test_neb_path_building(self) -> None:
        """Log the NEB path construction."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.neb_path_building(6, 180.0)
        log.info.assert_called_once()

    def test_neb_phase_start(self) -> None:
        """Log the start of an NEB phase."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.neb_phase_start(1, False, 0.5, 100)
        log.info.assert_called_once()

    def test_neb_phase_end(self) -> None:
        """Log the end of an NEB phase."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.neb_phase_end(1, 50, 100)
        log.info.assert_called_once()

    def test_neb_ts_saved(self) -> None:
        """Log the saved transition state."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.neb_ts_saved(3, -100.0, "ts.xyz")
        log.info.assert_called_once()

    def test_neb_iter(self) -> None:
        """Log an NEB iteration at DEBUG level."""
        log = Logger("test", level=logging.INFO)
        log.debug = MagicMock()
        log.neb_iter("1-prerelax", 10, 1.5, 0.3)
        log.debug.assert_called_once()

    def test_geom_empty_mask(self) -> None:
        """Warn about an empty rotation mask."""
        log = Logger("test", level=logging.INFO)
        log.warning = MagicMock()
        log.geom_empty_mask()
        log.warning.assert_called_once()

    def test_cli_no_ts(self) -> None:
        """Warn when no transition state is found."""
        log = Logger("test", level=logging.INFO)
        log.warning = MagicMock()
        log.cli_no_ts()
        log.warning.assert_called_once()

    def test_workflow_step(self) -> None:
        """Log the workflow step header."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.workflow_step("Optimization", step_num=2)
        log.info.assert_called()


class TestLoggerContextManagers:
    """Tests for the context managers of ``Logger``."""

    def test_track_workflow_step_success(self) -> None:
        """Log success when the workflow step completes."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.success = MagicMock()

        with log.track_workflow_step("TEST STEP", step_num=1):
            pass

        log.success.assert_called_once()

    def test_track_workflow_step_failure(self) -> None:
        """Log failure and re-raise when the workflow step raises."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.fail = MagicMock()

        with pytest.raises(ValueError):
            with log.track_workflow_step("FAIL STEP", step_num=2):
                raise ValueError("boom")

        log.fail.assert_called_once()

    def test_track_optimization_success(self) -> None:
        """Log success when the optimisation completes."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.success = MagicMock()

        def energy() -> float:
            """Return a fixed energy."""
            return -100.0

        with log.track_optimization("test_opt", fmax=0.05, maxstep=500, get_energy_func=energy):
            pass

        log.success.assert_called_once()

    def test_track_optimization_failure(self) -> None:
        """Log an error and re-raise when the optimisation raises."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.error = MagicMock()

        with pytest.raises(RuntimeError, match="oops"):
            with log.track_optimization("fail_opt", fmax=0.05, maxstep=100):
                raise RuntimeError("oops")

        log.error.assert_called_once()

    def test_track_optimization_not_converged(self) -> None:
        """Warn instead of reporting success when not converged."""
        log = Logger("test", level=logging.INFO)
        log.info = MagicMock()
        log.success = MagicMock()
        log.warning = MagicMock()

        with log.track_optimization("slow_opt", fmax=0.05, maxstep=10) as status:
            status["converged"] = False

        log.warning.assert_called_once()
        log.success.assert_not_called()
