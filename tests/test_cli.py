import csv
import subprocess
import sys

import numpy as np
import pytest
import torch
from conftest import write_onnx
from PIL import Image

from facefrag import score
from facefrag.cli import main
from facefrag.io import OnnxRecognizer, find_images, load_images


def table(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def model(tmp_path):
    return write_onnx(tmp_path / "a.onnx")


def test_folder_gives_the_same_scores_as_python(model, album, tmp_path, capsys):
    out = tmp_path / "s.csv"
    assert main(["--model", str(model), "--out", str(out), str(album)]) == 0
    rows, paths = table(out), find_images([album])
    q = score(OnnxRecognizer(model), load_images(paths, 32)[0])[0]
    assert [r["image"] for r in rows] == [str(p) for p in paths] and len(rows) == 12
    assert np.allclose([float(r["noise_stability"]) for r in rows], q, atol=1e-6)
    assert "assuming the recognizer expects RGB" in capsys.readouterr().err


def test_best_per_person_keeps_one_highest_score_each(model, album, tmp_path):
    out = tmp_path / "s.csv"
    assert main(["--model", str(model), "--best-per-person", "--out", str(out), str(album)]) == 0
    rows = table(out)
    for person in ("ana", "ben", "cid"):
        mine = [r for r in rows if person in r["image"]]
        best = [r for r in mine if r["best_of_person"] == "1"]
        assert len(best) == 1 and float(best[0]["noise_stability"]) == max(float(r["noise_stability"]) for r in mine)


def test_compare(model, album, tmp_path, capsys):
    out = tmp_path / "s.csv"
    assert main(["--model", str(model), "--compare", str(model), "--out", str(out), str(album)]) == 0
    assert "(Spearman): 1.00" in capsys.readouterr().out
    assert all(r["second_recognizer"] == r["noise_stability"] for r in table(out))


def test_check_channels_prefers_the_right_order(tmp_path, capsys):
    rng = np.random.default_rng(0)
    for person in range(5):                                # the person shows in red only
        (tmp_path / "p" / str(person)).mkdir(parents=True)
        red = rng.integers(0, 256, (32, 32))
        for k in range(3):
            Image.fromarray(np.stack([red, rng.integers(0, 256, (32, 32)), rng.integers(0, 256, (32, 32))], 2).astype(np.uint8)).save(
                tmp_path / "p" / str(person) / f"{k}.png")
    model = write_onnx(tmp_path / "bgr.onnx", channel_weights=(0, 0, 1))   # red is the last channel: a BGR recognizer
    assert main(["--model", str(model), "--check-channels", str(tmp_path / "p")]) == 0
    rates = {line.split(":")[0]: float(line.split()[-1][:-1]) for line in capsys.readouterr().out.splitlines()}
    assert rates["bgr"] == 0 and rates["rgb"] > 20


def test_channel_order_reaches_the_recognizer(model, album):
    x = load_images(find_images([album]), 32)[0]
    assert torch.allclose(OnnxRecognizer(model, channels="bgr")(x), OnnxRecognizer(model)(x[:, [2, 1, 0]]))


def test_pixel_range_reaches_the_recognizer(model, album):
    x = load_images(find_images([album]), 32)[0].float()
    seen = {p: OnnxRecognizer(model, pixels=p) for p in ("-1to1", "0to1", "0to255")}
    assert torch.allclose(seen["0to1"](x), seen["0to255"](x / 255), atol=1e-5)
    assert torch.allclose(seen["-1to1"](x), seen["0to255"](x / 127.5 - 1), atol=1e-5)
    with pytest.raises(ValueError, match="pixels"):
        OnnxRecognizer(model, pixels="other")


def test_a_wrong_pixel_range_gives_a_warning(model, album, tmp_path, capsys):
    """A recognizer that rescales its input itself, as some do, hardly reacts to values from -1 to 1."""
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(str(model))
    m.graph.initializer.extend([numpy_helper.from_array(np.float32(127.5), "mid")])
    m.graph.node.insert(0, helper.make_node("Div", ["shifted", "mid"], ["ready"]))
    m.graph.node.insert(0, helper.make_node("Sub", ["x", "mid"], ["shifted"]))
    m.graph.node[2].input[0] = "ready"
    raw = tmp_path / "raw.onnx"
    onnx.save(m, str(raw))
    run = ["--model", str(raw), "--channels", "rgb", "--out", str(tmp_path / "s.csv"), str(album)]
    assert main(run) == 0 and "hardly reacts" in capsys.readouterr().err
    assert main([*run, "--pixels=0to255"]) == 0 and "hardly reacts" not in capsys.readouterr().err
    good = [float(r["noise_stability"]) for r in table(tmp_path / "s.csv")]
    assert np.allclose(good, score(OnnxRecognizer(model), load_images(find_images([album]), 32)[0])[0], atol=1e-5)


def test_recognizer_with_fixed_batch_of_one(album, tmp_path):
    x = load_images(find_images([album]), 32)[0]
    one, free = (OnnxRecognizer(write_onnx(tmp_path / f"{b}.onnx", batch=b)) for b in (1, "n"))
    assert torch.allclose(one(x), free(x), atol=1e-6)


def test_resized_images_give_a_warning(model, album, tmp_path, capsys):
    Image.new("RGB", (50, 40), (90, 20, 30)).save(album / "ana" / "big.jpg")
    assert main(["--model", str(model), "--channels", "rgb", "--out", str(tmp_path / "s.csv"), str(album)]) == 0
    assert "1 of 13 images are not 32 x 32" in capsys.readouterr().err


@pytest.mark.parametrize("case", ["broken image", "missing path", "empty folder"])
def test_errors_are_plain_and_write_nothing(case, model, album, tmp_path, capsys):
    target = album
    if case == "broken image":
        (album / "ana" / "bad.png").write_bytes(b"not an image")
    else:
        target = tmp_path / "none"
        if case == "empty folder":
            target.mkdir()
    out = tmp_path / "s.csv"
    assert main(["--model", str(model), "--out", str(out), str(target)]) == 2
    assert "facefrag: error:" in capsys.readouterr().err and not out.exists()


def test_repeated_paths_are_scored_once(album):
    assert len(find_images([album, album / "ana", album / "ana" / "0.png"])) == 12


def test_runs_as_a_module():
    done = subprocess.run([sys.executable, "-m", "facefrag", "--version"], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.startswith("facefrag 0.")
