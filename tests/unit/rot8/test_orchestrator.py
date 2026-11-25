from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture
def mock_args():
    args = MagicMock()
    args.ensemble = "input.xyz"
    args.protocol = "protocol.json"
    args.freeze = False
    args.dihedral = [0, 1, 2, 3]
    args.engine = "tblite"
    args.method = "GFN2-xTB"
    args.fmax_ci = 0.15
    args.fmax_prerelax = 0.50
    args.cpu = 8
    args.min_cpu = 4
    args.n_images = 6
    args.extend = False
    args.charge = 0
    args.mult = 1
    args.solvent = None
    args.disable_color = False
    args.exclude_H = True
    args.output = "output.out"
    args.torsional_threshold = None
    args.require_dominant = True
    args.max_imag = 1
    args.dgs_min = 10.0
    return args


class TestOrchestrator:
    @patch("rot8.core.orchestrator.EnAnRunner")
    @patch("rot8.core.orchestrator.Rot8Runner")
    def test_initialization(self, mock_rot8, mock_enan, mock_args):
        from rot8.core.orchestrator import Orchestrator
        orch = Orchestrator(mock_args)
        assert orch.dihedral == [0, 1, 2, 3]
        assert orch.freeze is False

    def _setup_orch_test(self, mock_rot8_cls, mock_enan_cls, mock_args, tmp_path):
        mock_enan = MagicMock()
        mock_enan_cls.return_value = mock_enan

        mock_rot8 = MagicMock()
        mock_rot8.correct.return_value = ("/fake/corrected.xyz", MagicMock(skipped=True))
        mock_rot8_cls.return_value = mock_rot8

        ensemble_file = tmp_path / "ensemble.xyz"
        ensemble_file.write_text("3\nH2O\nH 0 0 0\nH 0 1 0\nO 0 0 1\n")
        protocol_file = tmp_path / "protocol.json"
        protocol_file.write_text('{"0": {"opt": true, "fmax": 0.05, "engine": "aimnet", "method": "aimnet2.pt"}}')

        mock_args.ensemble = str(ensemble_file)
        mock_args.protocol = str(protocol_file)

        # Create fake result ensemble files so the orchestrator can read them
        # _extract_energies needs ≥3 tokens in comment with last being a float
        fake_xyz = tmp_path / "fake_ensemble.xyz"
        fake_xyz.write_text("1\nLattice=1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0 -100.0\nH 0 0 0\n")
        fake_ts = tmp_path / "fake_ts.xyz"
        fake_ts.write_text("1\nLattice=1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0 -100.0\nH 0 0 0\n")
        fake_prod = tmp_path / "fake_prod.xyz"
        fake_prod.write_text("1\nLattice=1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0 -100.0\nH 0 0 0\n")

        mock_enan.optimize.return_value = str(fake_xyz)
        mock_rot8.rotate.return_value = (str(fake_ts), str(fake_prod))

        return mock_enan, mock_rot8

    @patch("rot8.core.orchestrator.EnAnRunner")
    @patch("rot8.core.orchestrator.Rot8Runner")
    def test_run_basic_2_steps(self, mock_rot8_cls, mock_enan_cls, mock_args, tmp_path):
        mock_enan, mock_rot8 = self._setup_orch_test(mock_rot8_cls, mock_enan_cls, mock_args, tmp_path)

        from rot8.core.orchestrator import Orchestrator
        orch = Orchestrator(mock_args)
        orch.runner_logger = MagicMock()
        orch.logger = MagicMock()

        with patch.object(Path, "cwd", return_value=tmp_path):
            orch.run()

        assert mock_enan.optimize.call_count >= 1
        assert mock_rot8.rotate.call_count >= 1
        mock_enan.run_pca.assert_called_once()

    @patch("rot8.core.orchestrator.EnAnRunner")
    @patch("rot8.core.orchestrator.Rot8Runner")
    def test_run_with_freeze(self, mock_rot8_cls, mock_enan_cls, mock_args, tmp_path):
        mock_args.freeze = True
        mock_enan, mock_rot8 = self._setup_orch_test(mock_rot8_cls, mock_enan_cls, mock_args, tmp_path)

        from rot8.core.orchestrator import Orchestrator
        orch = Orchestrator(mock_args)

        with patch.object(Path, "cwd", return_value=tmp_path):
            orch.run()

        frozen_calls = [
            c for c in mock_enan.optimize.call_args_list
            if "frozen" in str(c)
        ]
        assert len(frozen_calls) > 0

    @patch("rot8.core.orchestrator.EnAnRunner")
    @patch("rot8.core.orchestrator.Rot8Runner")
    def test_pca_called_with_all_ensembles(
        self, mock_rot8_cls, mock_enan_cls, mock_args, tmp_path
    ):
        mock_enan, mock_rot8 = self._setup_orch_test(mock_rot8_cls, mock_enan_cls, mock_args, tmp_path)

        from rot8.core.orchestrator import Orchestrator
        orch = Orchestrator(mock_args)
        orch.logger = MagicMock()

        with patch.object(Path, "cwd", return_value=tmp_path):
            orch.run()

        call_args, _ = mock_enan.run_pca.call_args
        ensembles_list = call_args[0]
        assert len(ensembles_list) > 0


class TestProtocolCalculatorSelection:
    """'-m' is --mult in rot8: it must not count as an explicit --method."""

    @pytest.fixture
    def protocol(self, tmp_path):
        p = tmp_path / "protocol.json"
        p.write_text('{"0": {"opt": true, "freq": true, "calculator": "tblite", "functional": "GFN1-xTB"}}')
        return str(p)

    @patch("rot8.core.orchestrator.EnAnRunner")
    @patch("rot8.core.orchestrator.Rot8Runner")
    def test_mult_flag_keeps_protocol_calculator(self, _r, _e, mock_args, protocol, monkeypatch):
        from rot8.core.orchestrator import Orchestrator
        mock_args.protocol = protocol
        monkeypatch.setattr("sys.argv", ["rot8", "ens.xyz", "-m", "2"])
        orch = Orchestrator(mock_args)
        assert (orch.args.engine, orch.args.method, orch.args.task) == ("tblite", "GFN1-xTB", None)

    @pytest.mark.parametrize("argv", [["--method", "GFN2-xTB"], ["--method=GFN2-xTB"]])
    @patch("rot8.core.orchestrator.EnAnRunner")
    @patch("rot8.core.orchestrator.Rot8Runner")
    def test_explicit_method_wins(self, _r, _e, mock_args, protocol, monkeypatch, argv):
        from rot8.core.orchestrator import Orchestrator
        mock_args.protocol = protocol
        monkeypatch.setattr("sys.argv", ["rot8", "ens.xyz", *argv])
        orch = Orchestrator(mock_args)
        assert orch.args.method == "GFN2-xTB"
