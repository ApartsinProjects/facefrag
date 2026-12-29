"""Command line: facefrag --model recognizer.onnx photos/"""
import argparse
import csv
import sys

import numpy as np

from . import __version__
from .io import PIXELS, OnnxRecognizer, find_images, load_images
from .scoring import agreement, best_per_person, equal_error_rate, score


def parser():
    ap = argparse.ArgumentParser(prog="facefrag", description="Rank aligned face photographs by how easy they are to attack.")
    ap.add_argument("images", nargs="+", help="image files or folders of aligned face crops")
    ap.add_argument("--model", required=True, help="face recognizer in ONNX format")
    ap.add_argument("--out", default="facefrag_scores.csv", help="result table (default: %(default)s)")
    ap.add_argument("--channels", choices=("rgb", "bgr"), help="input order of the recognizer (default: rgb)")
    ap.add_argument("--pixels", choices=tuple(PIXELS), default="-1to1", metavar="RANGE",
                    help="pixel range the recognizer expects: -1to1 (default), 0to1 or 0to255; write --pixels=0to255")
    ap.add_argument("--best-per-person", action="store_true", help="mark each person's most stable photograph (one folder per person)")
    ap.add_argument("--compare", metavar="ONNX", help="second recognizer: print how well the two rankings agree")
    ap.add_argument("--compare-channels", choices=("rgb", "bgr"), default="rgb", help="input order of the second recognizer")
    ap.add_argument("--compare-pixels", choices=tuple(PIXELS), default="-1to1", metavar="RANGE", help="pixel range of the second recognizer")
    ap.add_argument("--check-channels", action="store_true", help="print the error rate for both input orders and stop (one folder per person)")
    ap.add_argument("--sigma", type=float, nargs="+", default=[4.0], help="noise level in gray levels (default: 4); several levels are combined by rank")
    ap.add_argument("--draws", type=int, default=8, help="noisy copies per photograph (default: 8)")
    ap.add_argument("--gpu", action="store_true", help="run the recognizer on the GPU (needs onnxruntime-gpu)")
    ap.add_argument("--version", action="version", version=f"facefrag {__version__}")
    return ap


def note(text):
    print(f"facefrag: {text}", file=sys.stderr)


def check_reaction(q, which, option):
    """A recognizer fed the wrong pixel range hardly reacts to anything, so every image seems perfectly stable."""
    if np.median(1 - q) < 1e-6:
        note(f"warning: the {which} hardly reacts to the noise, so these scores mean little; "
             f"it probably expects another pixel range, see {option}")


def run(a):
    paths = find_images(a.images)
    model = OnnxRecognizer(a.model, channels=a.channels or "rgb", pixels=a.pixels, gpu=a.gpu)
    images, resized = load_images(paths, model.size)
    if resized:
        note(f"{len(resized)} of {len(paths)} images are not {model.size} x {model.size} and were resized; "
             "the scores are meaningful only for aligned face crops")
    person = [str(p.resolve().parent) for p in paths]
    if a.check_channels:
        for c in ("rgb", "bgr"):
            rate = equal_error_rate(OnnxRecognizer(a.model, channels=c, pixels=a.pixels, gpu=a.gpu), images, person)
            print(f"{c}: equal error rate {100 * rate:.2f}%")
        return
    if a.channels is None:
        note("assuming the recognizer expects RGB input; if unsure, run --check-channels first")
    q, pct, low = score(model, images, a.sigma, a.draws)
    if len(a.sigma) == 1:
        check_reaction(q, "recognizer", "--pixels")
    columns = {"image": paths, "noise_stability" if len(a.sigma) == 1 else "combined_rank_score": [f"{v:.8f}" for v in q],
               "percentile": [f"{v:.1f}" for v in pct], "least_stable_fifth": low.astype(int)}
    if a.best_per_person:
        columns["best_of_person"] = best_per_person(q, person).astype(int)
    if a.compare:
        other = OnnxRecognizer(a.compare, channels=a.compare_channels, pixels=a.compare_pixels, gpu=a.gpu)
        if other.size != model.size:
            raise ValueError("the two recognizers need the same input size")
        q2 = score(other, images, a.sigma, a.draws)[0]
        if len(a.sigma) == 1:
            check_reaction(q2, "second recognizer", "--compare-pixels")
        columns["second_recognizer"] = [f"{v:.8f}" for v in q2]
        print(f"agreement between the two recognizers (Spearman): {agreement(q, q2):.2f}; "
              "the paper's six main recognizers agree at 0.67 to 0.90")
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(zip(*columns.values()))
    print(f"wrote {a.out}: {len(q)} images, {int(low.sum())} in the least stable fifth")


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        run(a)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"facefrag: error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
