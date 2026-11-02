from unittest.mock import MagicMock, patch

import pytest


class TestOverStructureRun:
    @patch("rot8.main.parse_arguments")
    @patch("rot8.main.Orchestrator")
    def test_main_invokes_orchestrator(
        self, mock_orch_cls, mock_parse
    ):
        mock_args = MagicMock()
        mock_parse.return_value = mock_args
        mock_orch = MagicMock()
        mock_orch_cls.return_value = mock_orch

        from rot8.main import main
        main()

        mock_orch_cls.assert_called_once_with(mock_args)
        mock_orch.run.assert_called_once()

    @patch("rot8.main.parse_arguments")
    @patch("rot8.main.Orchestrator")
    def test_orchestrator_integration(
        self, mock_orch_cls, mock_parse
    ):
        mock_args = MagicMock()
        mock_parse.return_value = mock_args
        mock_orch = MagicMock()
        mock_orch_cls.return_value = mock_orch

        mock_orch.run.side_effect = RuntimeError("orch failure")

        from rot8.main import main
        with pytest.raises(RuntimeError):
            main()

    @patch("rot8.main.parse_arguments")
    @patch("rot8.main.Orchestrator")
    def test_abort_exits_with_code_1(self, mock_orch_cls, mock_parse):
        from rot8.core.orchestrator import Rot8Abort
        from rot8.main import main

        mock_orch_cls.return_value.run.side_effect = Rot8Abort("empty ensemble")

        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 1
