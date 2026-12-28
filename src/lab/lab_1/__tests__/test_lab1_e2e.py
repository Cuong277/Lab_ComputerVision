from lab.lab_1.config import settings as cfg
from lab.lab_1.src import export
from lab.lab_1.src.html_visualize import renderer
from lab.lab_1.src.processing import drawing, geometry, pixels


def test_pipeline(tmp_path):
    source = pixels.write_image(tmp_path / "in.png", pixels.create_sample_image(320, 240))
    img = pixels.read_image(source)
    out = drawing.annotate(geometry.resize_keep_ratio(img, 160), text=cfg.TEXT)
    run_dir = export.create_run_dir(tmp_path / "output")
    export.save_images(run_dir, {"annotated": out, "gray": pixels.to_gray(img)})
    renderer.render(run_dir / "report.html", img, [("Annotated", out)])
    assert {p.name for p in run_dir.iterdir()} == {"annotated.png", "gray.png", "report.html"}
