import re

import numpy as np
import pytest
import torch
from conftest import write_onnx
from PIL import Image
from test_cli import table

from facefrag.align import TEMPLATE, FaceFinder, align_images, crop, similarity
from facefrag.cli import main
from facefrag.report import write_report

cv2 = pytest.importorskip("cv2")
data = pytest.importorskip("skimage.data")


@pytest.fixture(scope="module")
def portrait():
    """NASA portrait of the astronaut Eileen Collins (public domain), shipped with scikit-image."""
    return data.astronaut()


@pytest.fixture
def photos(tmp_path, portrait):
    """Two folders: the portrait upright, turned and mirrored, a picture without a face and one with two faces."""
    a, b = tmp_path / "photos" / "ana", tmp_path / "photos" / "ben"
    a.mkdir(parents=True)
    b.mkdir()
    Image.fromarray(portrait).save(a / "1.png")
    Image.fromarray(portrait).rotate(20).save(a / "2.png")
    Image.fromarray(portrait[:, ::-1]).save(b / "1.png")
    Image.fromarray(np.full((200, 300, 3), 90, np.uint8)).save(b / "blank.png")
    small = np.asarray(Image.fromarray(portrait).resize((256, 256)))
    pair = np.zeros((512, 800, 3), np.uint8)
    pair[:, :512], pair[:256, 530:786] = portrait, small
    Image.fromarray(pair).save(b / "two.png")
    return tmp_path / "photos"


def test_similarity_recovers_a_known_move():
    turn, scale, shift = np.deg2rad(25), 0.4, np.array([13.0, -7.0])
    m = scale * np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    found = similarity((TEMPLATE - shift) @ np.linalg.inv(m).T, TEMPLATE)
    assert np.allclose(found, np.hstack([m, shift[:, None]]), atol=1e-9)
    with pytest.raises(ValueError, match="coincide"):
        similarity(np.ones((5, 2)), TEMPLATE)


def off_by(photo, matrix, reference):
    """Mean distance, in pixels of the crop, between where two aligned photographs of the same face put the template points."""
    find, turn = FaceFinder(), np.asarray(matrix, float)
    points = find.refine(photo, find(photo)[0])
    in_original = similarity((points - turn[:, 2]) @ np.linalg.inv(turn[:, :2]).T, TEMPLATE)
    back = (TEMPLATE - reference[:, 2]) @ np.linalg.inv(reference[:, :2]).T
    return np.linalg.norm(back @ in_original[:, :2].T + in_original[:, 2] - TEMPLATE, axis=1).mean()


@pytest.mark.parametrize("degrees, scale", [(25, 1), (-25, 1), (10, 1), (0, 0.4), (0, 4)])
def test_alignment_undoes_turning_and_scaling(portrait, degrees, scale):
    find = FaceFinder()
    reference = similarity(find.refine(portrait, find(portrait)[0]), TEMPLATE)
    side = int(512 * scale * 1.4)
    m = cv2.getRotationMatrix2D((256, 256), degrees, scale)
    m[:, 2] += side / 2 - 256
    photo = cv2.warpAffine(portrait, m, (side, side), flags=cv2.INTER_LINEAR)
    assert off_by(photo, m, reference) < 4
    assert crop(photo, find(photo)[0]).shape == (112, 112, 3)


def test_pictures_without_a_face_are_left_out_and_the_largest_face_wins(photos, portrait):
    paths = sorted(photos.glob("*/*.png"))
    crops, kept, empty, several = align_images(paths)
    assert len(crops) == len(kept) == 4 and [p.name for p in empty] == ["blank.png"] and [p.name for p in several] == ["two.png"]
    big, single = crops[kept.index(photos / "ben" / "two.png")], crops[kept.index(photos / "ana" / "1.png")]
    assert np.abs(big.astype(int) - single).mean() < 12


def test_align_and_report_from_the_command_line(photos, tmp_path, capsys):
    model, page = write_onnx(tmp_path / "m.onnx", size=112), tmp_path / "r.html"
    run = ["--model", str(model), "--channels", "rgb", "--align", "--out", str(tmp_path / "s.csv")]
    extra = ["--best-per-person", "--report", str(page), "--save-crops", str(tmp_path / "crops")]
    assert main([*run, *extra, str(photos)]) == 0
    err, rows, text = capsys.readouterr().err, table(tmp_path / "s.csv"), page.read_text(encoding="utf-8")
    assert "no face found in 1 of 5" in err and "several faces" in err and "scaled" not in err
    assert len(rows) == 4 and text.count("<img") == 4 and text.count("Most stable</b>") == 2
    assert "http" not in text and "<script" not in text
    saved = sorted((tmp_path / "crops").rglob("*.png"))
    assert len(saved) == 4 and Image.open(saved[0]).size == (112, 112)
    # the saved crops give the same scores when they are scored without --align
    assert main(["--model", str(model), "--channels", "rgb", "--out", str(tmp_path / "t.csv"), *map(str, saved)]) == 0
    again = [float(r["noise_stability"]) for r in table(tmp_path / "t.csv")]
    assert np.allclose(again, [float(r["noise_stability"]) for r in rows], atol=1e-6)


def test_align_errors_are_clear(photos, tmp_path, capsys):
    model = write_onnx(tmp_path / "m.onnx", size=112)
    run = ["--model", str(model), "--channels", "rgb", "--out", str(tmp_path / "s.csv")]
    assert main([*run, "--align", str(photos / "ben" / "blank.png")]) == 2 and "no face found in any" in capsys.readouterr().err
    assert main([*run, "--save-crops", "x", str(photos)]) == 2 and "needs --align" in capsys.readouterr().err
    (tmp_path / "empty").mkdir()
    assert main([*run, "--align", str(tmp_path / "empty")]) == 2 and "no images" in capsys.readouterr().err
    (tmp_path / "bad.png").write_text("not a picture")
    assert main([*run, "--align", str(tmp_path / "bad.png")]) == 2 and "cannot be read" in capsys.readouterr().err


def test_report_orders_groups_and_escapes_names(tmp_path):
    q, pictures = np.array([0.2, 0.9, 0.5, 0.7]), torch.zeros(4, 8, 8, 3, dtype=torch.uint8).numpy()
    paths = ["a/<b>.png", "a/two.png", "c/three.png", "c/four.png"]
    page = tmp_path / "r.html"
    write_report(page, paths, pictures, q, np.array([12, 88, 38, 62]), np.array([1, 0, 0, 0], bool))
    names = re.findall(r"<br>|([\w&;.]+\.png)<div", page.read_text(encoding="utf-8"))
    assert [n for n in names if n] == ["two.png", "four.png", "three.png", "&lt;b&gt;.png"]
    write_report(page, paths, pictures, q, np.array([12, 88, 38, 62]), np.array([1, 0, 0, 0], bool), ["a", "a", "c", "c"])
    best = re.findall(r'class="best">Most stable</b><br>([\w.]+)<', page.read_text(encoding="utf-8"))
    assert best == ["two.png", "four.png"]
