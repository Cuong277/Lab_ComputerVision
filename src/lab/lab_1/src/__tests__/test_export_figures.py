import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lab.lab_1.src import export, figures
from lab.lab_1.src.html_visualize import renderer

IMG = np.full((20, 30, 3), 100, np.uint8)


def test_grid():
    fig = figures.grid([("a", IMG), ("b", IMG[..., 0]), ("c", IMG)], ncols=2)
    assert len(fig.axes) == 4
    plt.close(fig)


def test_export_and_html(tmp_path):
    run_dir = export.create_run_dir(tmp_path)
    files = export.save_images(run_dir, {"a": IMG, "b.jpg": IMG})
    assert [f.name for f in files] == ["a.png", "b.jpg"]
    report = export.save_report(run_dir, {"ok": True})
    assert json.loads(report.read_text(encoding="utf-8")) == {"ok": True}
    page = renderer.render(run_dir / "report.html", IMG, [("<x>", IMG)])
    assert "&lt;x&gt;" in page.read_text(encoding="utf-8")
