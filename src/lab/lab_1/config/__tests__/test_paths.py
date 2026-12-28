import importlib

from lab.lab_1.config import paths


def test_root_and_lab_dir():
    assert paths.LAB_DIR.name == "lab_1"
    assert (paths.ROOT / "pyproject.toml").is_file()
    assert paths.LAB_DIR == paths.ROOT / "src" / "lab" / "lab_1"


def test_input_and_notebook():
    assert paths.INPUT_FILE.relative_to(paths.ROOT).as_posix() == (
        ".data/lab/lab1/computer_vision_image.png")
    assert paths.NOTEBOOK_FILE.is_file()


def test_output_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("LAB1_OUTPUT_ROOT", str(tmp_path))
    assert importlib.reload(paths).OUTPUT_ROOT == tmp_path
    monkeypatch.setenv("LAB1_OUTPUT_ROOT", "")
    assert importlib.reload(paths).OUTPUT_ROOT == paths.LAB_DIR / "output"
    monkeypatch.delenv("LAB1_OUTPUT_ROOT")
    importlib.reload(paths)
