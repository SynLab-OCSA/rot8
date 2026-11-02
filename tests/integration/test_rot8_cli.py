from unittest.mock import MagicMock, patch

import pytest


class TestRot8CLI:
    @patch("rotobond.cli.read")
    @patch("rotobond.cli.Rot8Workflow")
    @patch("rotobond.cli.create_logger")
    def test_run_valid(
        self, mock_create_logger, mock_workflow_cls, mock_read, tmp_path
    ):
        mock_atom = MagicMock()
        mock_read.return_value = [mock_atom]

        logger_mock = MagicMock()
        mock_create_logger.return_value = logger_mock

        mock_workflow = MagicMock()
        mock_workflow.run.return_value = (MagicMock(), -100.0, MagicMock())
        mock_workflow_cls.return_value = mock_workflow

        input_file = tmp_path / "test.xyz"
        input_file.write_text("3\nH2O\nO 0 0 0\nH 0 1 0\nH 0 0 1\n")

        import argparse
        ns = argparse.Namespace(
            input_file=str(input_file),
            dihedral_indices=[0, 1, 2, 3],
            angle=180.0,
            n_images=6,
            charge=0,
            mult=1,
            method="aimnet2_wb97m_d3_0.pt",
            fmax=0.05,
            fmax_ci=0.15,
            fmax_prerelax=0.50,
            solvent=None,
            engine="aimnet",
            extend=False,
            cpu=8,
            min_cpu=4,
        )

        from rotobond.cli import run
        success, valid_data, elapsed = run(ns)

        assert success is True
        assert len(valid_data) == 1

    def test_run_with_missing_file(self):
        import argparse
        ns = argparse.Namespace(
            input_file="/nonexistent/file.xyz",
            dihedral_indices=[0, 1, 2, 3],
            angle=180.0,
            n_images=6,
            charge=0,
            mult=1,
            fmax=0.05,
            fmax_ci=0.15,
            fmax_prerelax=0.50,
            method="aimnet2.pt",
            solvent=None,
            engine="aimnet",
            extend=False,
            cpu=8,
            min_cpu=4,
        )

        from rotobond.cli import run
        with pytest.raises(SystemExit):
            run(ns)
