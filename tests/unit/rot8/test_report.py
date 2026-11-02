import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from rot8.analysis.report import (
    EH_TO_KCAL,
    R_KCAL,
    DEFAULT_TEMP,
    _parse_checkpoint,
    _get_energies,
    _extract,
    ReportGenerator,
)


class TestConstants:
    def test_eh_to_kcal(self):
        assert EH_TO_KCAL == pytest.approx(627.509469)

    def test_r_kcal(self):
        assert R_KCAL == pytest.approx(1.98720425864083e-3)

    def test_default_temp(self):
        assert DEFAULT_TEMP == 298.15


class TestParseCheckpoint:
    def test_valid_json(self):
        data = '{"0": {"E": -100.0}, "1": {"E": -99.0}}'
        result = _parse_checkpoint(data)
        assert result["0"]["E"] == -100.0
        assert result["1"]["E"] == -99.0

    def test_js_keys(self):
        data = '{0: {"E": -100.0}, 1: {"E": -99.0}}'
        result = _parse_checkpoint(data)
        assert result["0"]["E"] == -100.0
        assert result["1"]["E"] == -99.0

    def test_nan(self):
        data = '{"0": {"E": NaN}}'
        result = _parse_checkpoint(data)
        assert np.isnan(result["0"]["E"])

    def test_infinity(self):
        data = '{"0": {"E": Infinity}}'
        result = _parse_checkpoint(data)
        assert np.isinf(result["0"]["E"])

    def test_invalid_json(self):
        with pytest.raises(json.JSONDecodeError):
            _parse_checkpoint("not json")


class TestGetEnergies:
    def test_normal(self):
        conf = {"energies": {"0": {"E": -100.0}}}
        assert _get_energies(conf) == {"0": {"E": -100.0}}

    def test_data_wrapper(self):
        conf = {"energies": {"data": {"0": {"E": -100.0}}}}
        assert _get_energies(conf) == {"0": {"E": -100.0}}

    def test_empty(self):
        assert _get_energies({}) == {}
        assert _get_energies({"energies": {}}) == {}


class TestExtract:
    def test_e(self):
        conf = {"energies": {"5": {"E": -100.0}}}
        assert _extract(conf, "E") == -100.0

    def test_e_zpve(self):
        conf = {"energies": {"5": {"E": -100.0, "zpve": 0.02}}}
        assert _extract(conf, "E+ZPVE") == pytest.approx(-99.98)

    def test_h(self):
        conf = {"energies": {"5": {"E": -100.0, "H": 0.005}}}
        assert _extract(conf, "H") == pytest.approx(-99.995)

    def test_g(self):
        conf = {"energies": {"5": {"G": -100.05}}}
        assert _extract(conf, "G") == -100.05

    def test_no_energies(self):
        assert np.isnan(_extract({}, "E"))

    def test_nan_prop(self):
        assert np.isnan(_extract({"energies": {"0": {"E": -100.0}}}, "G"))

    def test_last_key(self):
        conf = {"energies": {"0": {"E": -99.0}, "1": {"E": -100.0}}}
        assert _extract(conf, "E") == -100.0

    def test_unknown_prop(self):
        conf = {"energies": {"0": {"E": -100.0}}}
        assert np.isnan(_extract(conf, "X"))


# ---------------------------------------------------------------------------
# Helper: builds a conformer dict suitable for testing
# ---------------------------------------------------------------------------

def _conformer(num: int, e: float, zpve: float = 0.0, h: float = 0.0, g: float = 0.0,
               active: bool = True):
    return {
        "number": num,
        "active": active,
        "energies": {
            "0": {"E": e - 0.5, "zpve": zpve, "H": h, "G": g},
            "1": {"E": e, "zpve": zpve, "H": h, "G": g},
        },
    }


def _write_checkpoint(path: Path, conformers: list):
    data = {str(i): c for i, c in enumerate(conformers)}
    path.write_text(json.dumps(data, indent=2))


class TestReportGeneratorInit:
    def test_default_temp(self):
        gen = ReportGenerator("/some/dir")
        assert gen.workdir == os.path.abspath("/some/dir")
        assert gen.temperature == DEFAULT_TEMP

    def test_custom_temp(self):
        gen = ReportGenerator("/some/dir", temperature=350.0)
        assert gen.temperature == 350.0

    def test_empty_dicts(self):
        gen = ReportGenerator("/some/dir")
        assert gen.gs_dirs == {}
        assert gen.ts_dirs == {}
        assert gen.gs_data == {}
        assert gen.ts_data == {}
        assert gen.gs_stats == {}
        assert gen.ts_stats == {}


class TestComputeWeights:
    def test_all_nan(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        w = gen.compute_weights(np.array([float("nan"), float("nan")]))
        assert np.all(np.isnan(w))

    def test_single_value(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        w = gen.compute_weights(np.array([-100.0]))
        assert w[0] == 1.0

    def test_two_values_identical(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        w = gen.compute_weights(np.array([-100.0, -100.0]))
        assert np.allclose(w, [0.5, 0.5])

    def test_lower_energy_gets_higher_weight(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        w = gen.compute_weights(np.array([-100.0, -99.0]))
        assert w[0] > w[1]

    def test_partial_nan(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        w = gen.compute_weights(np.array([-100.0, float("nan")]))
        assert w[0] == 1.0
        assert w[1] == 0.0

    def test_temperature_effect(self, tmp_path):
        gen_cold = ReportGenerator(str(tmp_path), temperature=100.0)
        gen_hot = ReportGenerator(str(tmp_path), temperature=500.0)
        frac_kcal = 0.5 / EH_TO_KCAL
        vals = np.array([0.0, frac_kcal])
        w_cold = gen_cold.compute_weights(vals)
        w_hot = gen_hot.compute_weights(vals)
        assert w_cold[0] > w_hot[0]


class TestWavg:
    def test_normal(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        result = gen.wavg(np.array([1.0, 2.0, 3.0]), np.array([0.2, 0.3, 0.5]))
        assert result == pytest.approx(2.3)

    def test_all_nan(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        assert np.isnan(gen.wavg(np.array([float("nan"), float("nan")]), np.array([0.5, 0.5])))

    def test_zero_sum_weights(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        assert np.isnan(gen.wavg(np.array([1.0, 2.0]), np.array([0.0, 0.0])))

    def test_partial_nan(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        result = gen.wavg(np.array([1.0, float("nan")]), np.array([0.5, 0.5]))
        assert result == pytest.approx(1.0)


class TestMinimum:
    def test_normal(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        assert gen.minimum(np.array([3.0, 1.0, 2.0])) == 1.0

    def test_all_nan(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        assert np.isnan(gen.minimum(np.array([float("nan"), float("nan")])))

    def test_partial_nan(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        assert gen.minimum(np.array([3.0, float("nan"), 1.0])) == 1.0


class TestExtractProperty:
    def test_delegates_to_extract(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        conf = {"energies": {"0": {"E": -100.0}}}
        assert gen.extract_property(conf, "E") == -100.0


class TestGetProperties:
    def test_normal(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        confs = [
            {"energies": {"0": {"E": -100.0}}},
            {"energies": {"0": {"E": -99.0}}},
        ]
        result = gen.get_properties(confs, "E")
        np.testing.assert_array_equal(result, [-100.0, -99.0])


class TestComputeFolderStats:
    def test_single_conf(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        confs = [_conformer(1, -100.0)]
        stats = gen._compute_folder_stats(confs)
        assert stats["nconf"] == 1
        assert stats["E"]["min"] == -100.0
        assert stats["E"]["wavg_abs"] == -100.0

    def test_two_confs(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        confs = [_conformer(1, -100.0, g=-0.02), _conformer(2, -99.0, g=-0.01)]
        stats = gen._compute_folder_stats(confs)
        assert stats["nconf"] == 2
        assert stats["E"]["min"] == -100.0
        assert stats["E+ZPVE"]["min"] == -100.0
        assert stats["H"]["min"] == -100.0
        assert stats["G"]["min"] == -0.02

    def test_all_properties_present(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        confs = [_conformer(1, -100.0, zpve=0.02, h=0.005, g=-0.01)]
        stats = gen._compute_folder_stats(confs)
        for p in ["E", "E+ZPVE", "H", "G"]:
            assert p in stats
            assert "values" in stats[p]
            assert "rel" in stats[p]
            assert "min" in stats[p]
            assert "weights" in stats[p]
            assert "wavg_abs" in stats[p]
            assert "wavg_rel" in stats[p]


class TestScanDirectories:
    def test_gs_opt_found(self, tmp_path):
        step_000 = tmp_path / "step_000_GS"
        step_000.mkdir()
        _write_checkpoint(step_000 / "checkpoint.json", [_conformer(1, -100.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        assert "GS_000_GS" in gen.gs_dirs
        assert gen.gs_dirs["GS_000_GS"] == str(step_000)

    def test_prod_and_ts(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json", [_conformer(1, -100.0)])
        (tmp_path / "step_001_ang_180_GS").mkdir()
        _write_checkpoint(tmp_path / "step_001_ang_180_GS" / "checkpoint.json", [_conformer(1, -99.0)])
        (tmp_path / "step_001_ang_180_TS").mkdir()
        _write_checkpoint(tmp_path / "step_001_ang_180_TS" / "checkpoint.json", [_conformer(1, -98.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        assert "step_001_ang_180_GS" in gen.gs_dirs
        assert "step_001_ang_180_TS" in gen.ts_dirs

    def test_frozen_as_ts(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json", [_conformer(1, -100.0)])
        (tmp_path / "step_001_ang_180_TS").mkdir()
        _write_checkpoint(tmp_path / "step_001_ang_180_TS" / "checkpoint.json", [_conformer(1, -98.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        assert "step_001_ang_180_TS" in gen.ts_dirs

    def test_skip_missing_checkpoint(self, tmp_path):
        no_cp = tmp_path / "step_001_no_cp"
        no_cp.mkdir()
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        assert gen.gs_dirs == {}
        assert gen.ts_dirs == {}


class TestLoadCheckpoint:
    def test_valid(self, tmp_path):
        confs = [_conformer(1, -100.0), _conformer(2, -99.0)]
        _write_checkpoint(tmp_path / "checkpoint.json", confs)
        result = ReportGenerator.load_checkpoint(str(tmp_path))
        assert len(result) == 2

    def test_inactive_excluded(self, tmp_path):
        confs = [
            _conformer(1, -100.0, active=True),
            _conformer(2, -99.0, active=False),
        ]
        _write_checkpoint(tmp_path / "checkpoint.json", confs)
        result = ReportGenerator.load_checkpoint(str(tmp_path))
        assert len(result) == 1
        assert result[0]["number"] == 1

    def test_missing_file(self, tmp_path):
        result = ReportGenerator.load_checkpoint(str(tmp_path))
        assert result == []

    def test_invalid_json(self, tmp_path):
        (tmp_path / "checkpoint.json").write_text("not json")
        result = ReportGenerator.load_checkpoint(str(tmp_path))
        assert result == []


class TestLoadAllData:
    def test_gs_and_ts(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        (tmp_path / "step_001_ang_180_GS").mkdir()
        _write_checkpoint(tmp_path / "step_001_ang_180_GS" / "checkpoint.json",
                          [_conformer(1, -99.0)])
        (tmp_path / "step_001_ang_180_TS").mkdir()
        _write_checkpoint(tmp_path / "step_001_ang_180_TS" / "checkpoint.json",
                          [_conformer(1, -98.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        gen.load_all_data()
        assert len(gen.gs_data) == 2
        assert len(gen.ts_data) == 1
        assert gen.gs_stats is not None
        assert gen.ts_stats is not None

    def test_no_data(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        gen.load_all_data()
        assert gen.gs_data == {}
        assert gen.ts_data == {}


class test_conformer_tables:
    def test_gs_only(self, tmp_path, capsys):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        gen.load_all_data()
        result = gen.generate_all_conformer_tables()
        assert "CONFORMER TABLES" in result
        assert "GS" in result
        assert "Conf#" in result
        assert "1" in result
        assert "-100.00000000" in result

    def test_ts_only(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        (tmp_path / "step_001_ang_180_TS").mkdir()
        _write_checkpoint(tmp_path / "step_001_ang_180_TS" / "checkpoint.json",
                          [_conformer(1, -98.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        gen.load_all_data()
        result = gen.generate_all_conformer_tables()
        assert "TS" in result

    def test_empty(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        result = gen.generate_all_conformer_tables()
        assert "CONFORMER TABLES" in result

    def test_rel_energy_zero_for_min(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        confs = [_conformer(1, -100.0), _conformer(2, -99.0)]
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json", confs)
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        gen.load_all_data()
        result = gen.generate_all_conformer_tables()
        assert "0.0000" in result


class TestSummaryTable:
    def test_includes_headers(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        gen.load_all_data()
        result = gen.generate_summary_table()
        assert "SUMMARY" in result
        assert "AVERAGES" in result
        assert "E_av" in result
        assert "E_min" in result

    def test_empty(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        result = gen.generate_summary_table()
        assert "SUMMARY" in result

    def test_multiple_gs(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        (tmp_path / "step_001_ang_180_GS").mkdir()
        _write_checkpoint(tmp_path / "step_001_ang_180_GS" / "checkpoint.json",
                          [_conformer(1, -99.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        gen.load_all_data()
        result = gen.generate_summary_table()
        assert "GS_00" in result
        assert "GS_01" in result


class TestDoubleEntryTable:
    def test_both_gs_and_ts(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        (tmp_path / "step_001_ang_180_TS").mkdir()
        _write_checkpoint(tmp_path / "step_001_ang_180_TS" / "checkpoint.json",
                          [_conformer(1, -98.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        gen.load_all_data()
        result = gen.generate_double_entry_tables()
        assert "DOUBLE-ENTRY" in result
        assert "TS \u2212 GS" in result

    def test_missing_gs_or_ts(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        result = gen.generate_double_entry_tables()
        assert "need at least one" in result

    def test_numeric_values(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        (tmp_path / "step_001_ang_180_TS").mkdir()
        _write_checkpoint(tmp_path / "step_001_ang_180_TS" / "checkpoint.json",
                          [_conformer(1, -98.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        gen.load_all_data()
        result = gen.generate_double_entry_tables()
        assert "1255.02" in result


class TestGenerateReport:
    def test_combines_all_sections(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        gen.load_all_data()
        result = gen.generate_report()
        assert "CONFORMER TABLES" in result
        assert "SUMMARY" in result
        assert "DOUBLE-ENTRY" in result


class TestSaveReport:
    def test_writes_file(self, tmp_path):
        gen = ReportGenerator(str(tmp_path))
        out = tmp_path / "report.txt"
        gen.save_report(str(out))
        assert out.exists()
        assert out.read_text() == gen.generate_report()

    def test_content(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        gen = ReportGenerator(str(tmp_path))
        gen.scan_directories()
        gen.load_all_data()
        out = tmp_path / "report_GS_TS.txt"
        gen.save_report(str(out))
        text = out.read_text()
        assert "CONFORMER TABLES" in text
        assert "SUMMARY" in text
        assert "GS_00" in text


class TestRunFromWorkdir:
    def test_no_dirs_found(self, tmp_path):
        mock_logger = MagicMock()
        result = ReportGenerator.run_from_workdir(str(tmp_path), logger=mock_logger)
        assert result == ""
        mock_logger.warn.assert_called_once()

    def test_happy_path(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        result = ReportGenerator.run_from_workdir(str(tmp_path), save=True)
        assert "CONFORMER TABLES" in result
        report_path = tmp_path / "report_GS_TS.txt"
        assert report_path.exists()

    def test_save_false(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        result = ReportGenerator.run_from_workdir(str(tmp_path), save=False)
        assert result != ""
        report_path = tmp_path / "report_GS_TS.txt"
        assert not report_path.exists()

    def test_with_logger(self, tmp_path):
        (tmp_path / "step_000_GS").mkdir()
        _write_checkpoint(tmp_path / "step_000_GS" / "checkpoint.json",
                          [_conformer(1, -100.0)])
        mock_logger = MagicMock()
        result = ReportGenerator.run_from_workdir(str(tmp_path), logger=mock_logger)
        assert result != ""
        mock_logger.info.assert_called()

