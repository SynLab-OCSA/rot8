import json

from rot8.core.utils import _protocol_ml_potential, _warn_protocol_mismatch


def _write(tmp_path, step):
    p = tmp_path / "protocol.json"
    p.write_text(json.dumps({"0": step}))
    return str(p)


def test_reads_engine_method_and_task(tmp_path):
    path = _write(tmp_path, {"opt": True, "freq": True, "calculator": "tblite",
                             "functional": "GFN2-xTB", "task": "omol"})
    assert _protocol_ml_potential(path) == ("tblite", "GFN2-xTB", "omol")


def test_task_defaults_to_none(tmp_path):
    path = _write(tmp_path, {"opt": True, "calculator": "tblite", "functional": "GFN2-xTB"})
    assert _protocol_ml_potential(path) == ("tblite", "GFN2-xTB", None)


def test_missing_protocol(tmp_path):
    assert _protocol_ml_potential(str(tmp_path / "nope.json")) == (None, None, None)


def test_task_mismatch_is_reported(capsys):
    _warn_protocol_mismatch("uma", "uma-s-1p1.pt", "uma", "uma-s-1p1.pt", "omol", "omat")
    assert "task='omol' vs CLI: --task='omat'" in capsys.readouterr().out


def test_no_warning_when_equal(capsys):
    _warn_protocol_mismatch("uma", "uma-s-1p1.pt", "uma", "uma-s-1p1.pt", None, None)
    assert capsys.readouterr().out == ""
