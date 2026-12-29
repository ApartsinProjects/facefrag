import csv

import numpy as np
import pytest
from conftest import SIZE, write_onnx
from test_cli import table

from facefrag import best_per_person, blend
from facefrag.cli import main
from facefrag.io import find_images

PERSON = np.repeat(["a", "b", "c"], 5)


@pytest.fixture
def scores():
    rng = np.random.default_rng(3)
    return rng.random(15), rng.random(15) * 100


def test_formula_on_a_worked_example():
    q, quality = [0.90, 0.80, 0.70, 0.60], [10, 40, 20, 30]           # ranks 3 2 1 0 and 0 3 1 2, out of 3
    assert np.allclose(blend(q, quality, ["a"] * 4), [0.4, 0.4 * 2 / 3 + 0.6, 0.4 / 3 + 0.2, 0.4], atol=1e-6)
    assert blend(q, quality, ["a"] * 4)[0] > blend(q, quality, ["a"] * 4)[3]     # a tie goes to the more stable image


def test_the_ends_of_the_weight_are_the_two_single_rules(scores):
    q, quality = scores
    assert (best_per_person(blend(q, quality, PERSON, 0), PERSON) == best_per_person(q, PERSON)).all()
    assert (best_per_person(blend(q, quality, PERSON, 1), PERSON) == best_per_person(quality, PERSON)).all()


def test_only_the_order_within_a_person_counts(scores):
    q, quality = scores
    other = quality.copy()
    other[5:10] = np.exp(quality[5:10] / 20) - 500
    assert np.allclose(blend(q, quality, PERSON), blend(q, other, PERSON))


def test_two_images_follow_quality_and_one_image_is_kept():
    assert best_per_person(blend([0.9, 0.1, 0.5], [1, 2, 0], ["a", "a", "b"]), ["a", "a", "b"]).tolist() == [False, True, True]


def test_bad_input_is_refused(scores):
    q, quality = scores
    with pytest.raises(ValueError, match="between 0 and 1"):
        blend(q, quality, PERSON, 1.5)
    with pytest.raises(ValueError, match="one value per image"):
        blend(q, quality[:-1], PERSON)
    with pytest.raises(ValueError, match="needs a quality"):
        blend(q, np.where(np.arange(15) == 3, np.nan, quality), PERSON)


def test_quality_table_and_report(album, tmp_path, capsys):
    paths, good = find_images([album]), np.random.default_rng(1).permutation(12)
    with open(tmp_path / "q.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("image", "quality"), *reversed(list(zip(paths, good)))])       # another order of rows
    run = ["--model", str(write_onnx(tmp_path / "m.onnx")), "--channels", "rgb", "--out", str(tmp_path / "s.csv"), "--best-per-person",
           "--quality", str(tmp_path / "q.csv"), "--report", str(tmp_path / "r.html"), str(album)]
    assert main(run) == 0
    rows = table(tmp_path / "s.csv")
    person = [str(p.parent) for p in paths]
    expected = best_per_person(blend([float(r["noise_stability"]) for r in rows], good, person), person)
    assert [float(r["quality"]) for r in rows] == good.tolist() and [r["best_of_person"] == "1" for r in rows] == expected.tolist()
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert page.count("Best choice</b>") == 3 and "Most stable</b>" not in page and page.count("<br>quality ") == 12
    (tmp_path / "q.csv").write_text("image,quality\nx.png,1\n", encoding="utf-8")
    assert main(run) == 2 and "no quality score for 12" in capsys.readouterr().err
    (tmp_path / "q.csv").write_text("name,score\n", encoding="utf-8")
    assert main(run) == 2 and "needs the columns" in capsys.readouterr().err


def quality_model(path):
    """Quality = mean pixel value, from an image with values from -1 to 1."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    node = helper.make_node("ReduceMean", ["x"], ["y"], axes=[1, 2, 3], keepdims=0)
    graph = helper.make_graph([node], "quality", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3, SIZE, SIZE])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n"])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return str(path)


def test_quality_model(album, tmp_path, capsys):
    from PIL import Image
    recognizer = str(write_onnx(tmp_path / "m.onnx"))
    run = ["--model", recognizer, "--channels", "rgb", "--out", str(tmp_path / "s.csv"), str(album)]
    assert main([*run, "--best-per-person", "--quality", quality_model(tmp_path / "q.onnx")]) == 0
    means = [np.asarray(Image.open(p)).mean() / 127.5 - 1 for p in find_images([album])]
    assert np.allclose([float(r["quality"]) for r in table(tmp_path / "s.csv")], means, atol=1e-5)
    assert main([*run, "--best-per-person", "--quality", recognizer]) == 2 and "one number per image" in capsys.readouterr().err
    assert main([*run, "--quality", recognizer]) == 2 and "needs --best-per-person" in capsys.readouterr().err
