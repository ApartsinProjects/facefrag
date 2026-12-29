"""Command line: facefrag --model recognizer.onnx photos/"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from . import __version__
from .align import align_images
from .io import PIXELS, OnnxRecognizer, find_images, load_images, quality_scores
from .report import write_report
from .scoring import agreement, best_per_person, blend, equal_error_rate, score


def parser():
    ap = argparse.ArgumentParser(prog="facefrag", description="Rank face photographs by how easy they are to attack.")
    ap.add_argument("images", nargs="+", help="image files or folders: aligned face crops, or any photographs with --align")
    ap.add_argument("--model", required=True, help="face recognizer in ONNX format")
    ap.add_argument("--out", default="facefrag_scores.csv", help="result table (default: %(default)s)")
    ap.add_argument("--channels", choices=("rgb", "bgr"), help="input order of the recognizer (default: rgb)")
    ap.add_argument("--pixels", choices=tuple(PIXELS), default="-1to1", metavar="RANGE",
                    help="pixel range the recognizer expects: -1to1 (default), 0to1 or 0to255; write --pixels=0to255")
    ap.add_argument("--align", action="store_true", help="find the largest face in each photograph and align it first")
    ap.add_argument("--save-crops", metavar="FOLDER", help="with --align: also save the aligned crops")
    ap.add_argument("--report", metavar="HTML", help="also write a web page that shows the photographs in order")
    ap.add_argument("--best-per-person", action="store_true", help="mark each person's most stable photograph (one folder per person)")
    ap.add_argument("--quality", metavar="FILE", help="with --best-per-person: choose by stability and face quality together; "
                    "a quality model in ONNX format, or a CSV table with the columns image and quality")
    ap.add_argument("--quality-weight", type=float, default=0.6, metavar="W",
                    help="weight of the quality rank, 0 to 1 (default: %(default)s, as in the paper)")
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


def aligned(a, paths, size):
    """Aligned crops for --align, with a note about photographs without a face or with several."""
    if not paths:
        raise ValueError("no images found")
    crops, kept, empty, several = align_images(paths, size)
    if empty:
        note(f"no face found in {len(empty)} of {len(paths)} photographs, left out: " + ", ".join(map(str, empty[:5]))
             + (" ..." if len(empty) > 5 else ""))
    if several:
        note(f"{len(several)} photographs show several faces; the largest one is scored")
    if not kept:
        raise ValueError("no face found in any photograph")
    if a.save_crops:
        from PIL import Image
        for k, (c, p) in enumerate(zip(crops, kept)):
            folder = Path(a.save_crops) / p.resolve().parent.name
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(c).save(folder / f"{k:05d}_{p.stem}.png")
    return torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).contiguous(), kept


def run(a):
    if a.save_crops and not a.align:
        raise ValueError("--save-crops needs --align")
    if a.quality and not a.best_per_person:
        raise ValueError("--quality needs --best-per-person")
    paths = find_images(a.images)
    model = OnnxRecognizer(a.model, channels=a.channels or "rgb", pixels=a.pixels, gpu=a.gpu)
    if a.align:
        images, paths = aligned(a, paths, model.size)
        resized = []
    else:
        images, resized = load_images(paths, model.size)
    if resized:
        note(f"{len(resized)} of {len(paths)} images are not {model.size} x {model.size} and were resized; "
             "the scores are meaningful only for aligned face crops (see --align)")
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
    quality = choice = None
    if a.quality:
        quality = quality_scores(a.quality, images, paths, a.gpu)
        choice = blend(q, quality, person, a.quality_weight)
        columns["quality"] = [f"{v:.6f}" for v in quality]
        columns["blend"] = [f"{v:.4f}" for v in choice]
        few = int((np.unique(person, return_counts=True)[1] < 3).sum())
        if few and a.quality_weight > 0.5:
            note(f"{few} people have fewer than three photographs; for them quality alone decides")
    if a.best_per_person:
        columns["best_of_person"] = best_per_person(q if choice is None else choice, person).astype(int)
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
    if a.report:
        write_report(a.report, paths, images.permute(0, 2, 3, 1).numpy(), q, pct, low,
                     person if a.best_per_person else None, quality, choice)
        print(f"wrote {a.report}; it contains the photographs, so share it with care")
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
