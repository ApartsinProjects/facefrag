# facefrag

**Find the face photographs that are easiest to attack, without attacking them.**

Small, invisible pixel changes can make a face recognizer accept the wrong person. Some photographs give in to such
attacks much more easily than others. facefrag finds them with a simple test: add faint noise to a photograph and
measure how far the recognizer's output moves. The more it moves, the easier the photograph is to attack, also on a
recognizer other than the one used for the test.

It needs no attack, no gradients, no training and no access to the recognizer you want to protect.

## Install

```
pip install "facefrag[align] @ git+https://github.com/ApartsinProjects/facefrag"
```

You also need a face recognizer in ONNX format (none is included; check the license of the one you choose).
Without `[align]`, facefrag skips OpenCV and works on photographs that are already aligned, usually 112 x 112 pixels.

## Use

Score a folder of ordinary photographs. `--align` finds the largest face in each one and straightens and crops it:

```
facefrag --model recognizer.onnx --align photos/
```

Leave `--align` out if your photographs are aligned face crops already.

This writes `facefrag_scores.csv`:

| Column | Meaning |
|---|---|
| `noise_stability` | the score; higher is more stable, so harder to attack |
| `percentile` | position among the photographs scored together |
| `least_stable_fifth` | 1 for the weakest fifth of these photographs |

Scores are for ranking. There is no fixed limit between "safe" and "unsafe", and scores from two recognizers are not
on the same scale.

**Choose the safest photograph of each person** (one folder per person):

```
facefrag --model recognizer.onnx --best-per-person photos/
```

**Combine stability with face quality.** The most stable photograph can be a side view, which is rejected more often when
the right person shows up. With a face quality score as well, facefrag keeps a photograph that does well on both:

```
facefrag --model recognizer.onnx --align --best-per-person --quality quality.onnx photos/
```

Each person's photographs are ranked by 0.4 times their stability rank plus 0.6 times their quality rank
(`--quality-weight` changes the 0.6). `--quality` takes a quality model in ONNX format (RGB input from −1 to 1, one number
per face, higher is better) or, for any other quality score, a CSV table with the columns `image` and `quality`. It needs
three or more photographs per person: with two, quality alone decides.

A small quality model that fits is
[eDifFIQA(T)](https://github.com/opencv/opencv_zoo/tree/main/models/face_image_quality_assessment_ediffiqa) from the OpenCV
collection (`ediffiqa_tiny_jun2024.onnx`, 7 MB, CC BY 4.0). It is a smaller version of the model used in the paper and
makes different choices: on 80 LFW photographs of 10 people, the two rank a person's photographs with a mean correlation of
0.58 and agree on the best one for 6 people. The paper's results hold for the large model. Neither is part of facefrag.

**See the result.** This writes a web page with the photographs in order, each person's most stable one marked:

```
facefrag --model recognizer.onnx --align --best-per-person --report report.html photos/
```

The page holds the photographs themselves and loads nothing from the internet. Share it only with people who may see
them.

**Check that your recognizer gives a trustworthy ranking** by comparing it with a second one:

```
facefrag --model recognizer.onnx --compare second.onnx photos/
```

The six main recognizers in the paper agree at 0.67 to 0.90. If yours agrees much less, try
`--sigma 0.5 16`, which combines two noise levels.

**Find the color order of your recognizer.** The wrong order gives worse results without any error message. With
photographs of several people, one folder per person, use the order with the lower error rate:

```
facefrag --model recognizer.onnx --check-channels photos/
```

Then pass `--channels rgb` or `--channels bgr`.

**Pixel range.** facefrag sends pixel values from −1 to 1, which most ArcFace-style recognizers expect. If yours
expects another range, add `--pixels=0to1` or `--pixels=0to255`. facefrag warns you when the recognizer hardly reacts,
the usual sign of a wrong range.

**Alignment.** Photographs without a visible face are listed and left out. `--save-crops folder/` keeps the crops so that
you can check them. Align all photographs that you compare in the same way: two aligners give slightly different crops,
and so slightly different scores.

Run `facefrag --help` for all options, including `--gpu`.

## Use from Python

Any function that turns a batch of images (N x 3 x H x W, values 0 to 255) into embeddings will do:

```python
from facefrag import noise_stability

q = noise_stability(embed, images)   # one score per image, higher is more stable
```

`facefrag.io.OnnxRecognizer` and `facefrag.io.load_images` do the same preparation as the command line.

## What to expect

From the paper, on the LFW and VGGFace2 data sets:

- The score from one recognizer predicts the effect of an attack on another with a median correlation of −0.68,
  ahead of nine published face quality scores.
- Keeping each person's most stable photograph lowers the success of white-box attacks that impersonate a random
  other person from 85% to 76% (LFW) and from 82% to 71% (VGGFace2), at two gray levels.

Know the limits:

- For impersonation, the prediction fades at large attack strengths (four gray levels and more).
- Recognizers trained to resist attacks need a scorer of the same kind.
- Against an attacker who already looks like the person and has full access to the recognizer, choosing a photograph
  helps only at very small attack strengths (below one gray level).
- The most stable photograph is wrongly rejected somewhat more often than one chosen by a quality score.
- The blend with a quality score, tested in the paper with the large eDifFIQA model, avoids most of these rejections and
  keeps most of the gain. This result is exploratory.
- It complements a defense of the recognizer and does not replace one.

## Tests

```
pip install ".[test]"
pytest
```

The tests use small made-up recognizers and pictures, so they need no downloads. The alignment tests use
one public-domain NASA portrait that comes with scikit-image. One test
pins the score to the published definition, including the order of the random draws.

## Cite

A. Apartsin and Y. Aperstein. *Faint Noise Outperforms Face Quality Scores: Predicting Adversarial Fragility Without
Gradients or Recognizer Access.* [arXiv:2612.01708](https://arxiv.org/abs/2612.01708), 2026.

Data and experiment code: [doi:10.5281/zenodo.23448842](https://doi.org/10.5281/zenodo.23448842).

## License

MIT. The face detector in `src/facefrag/models` is [YuNet](https://github.com/opencv/opencv_zoo) by Shiqi Yu, also under
the MIT license, included unchanged.
