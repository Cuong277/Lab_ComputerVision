"""Chạy tuần tự các code cell, không cần Jupyter."""
import importlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lab.lab_1.config import paths


def test_notebook_runs(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB1_OUTPUT_ROOT", str(tmp_path))
    importlib.reload(paths)
    monkeypatch.chdir(paths.NOTEBOOK_FILE.parent)
    nb = json.loads(paths.NOTEBOOK_FILE.read_text(encoding="utf-8"))
    scope: dict = {}
    try:
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), "notebook", "exec"), scope)
        assert (scope["run_dir"] / "report.html").is_file()
        assert scope["run_dir"].parent == tmp_path
    finally:
        plt.close("all")
        monkeypatch.delenv("LAB1_OUTPUT_ROOT")
        importlib.reload(paths)
