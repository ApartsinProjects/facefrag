"""Ranking helpers built on the noise stability score."""
import numpy as np
import torch

from .core import noise_stability


def percentile(q):
    """Position of each score among the scored images, 0 to 100."""
    q = np.asarray(q)
    return (np.argsort(np.argsort(q)) + 0.5) / len(q) * 100


def score(embed, images, sigma=4.0, draws=8):
    """Return (score, percentile, least_stable_fifth) for each image.

    One noise level gives the noise stability itself. Several levels give the mean over levels of the image's
    percentile, which is relative to the images scored together.
    """
    levels = [float(s) for s in np.atleast_1d(sigma)]
    if min(levels) <= 0:
        raise ValueError("noise levels must be positive")
    if draws < 1:
        raise ValueError("draws must be at least 1")
    if len(images) == 0:
        raise ValueError("no images to score")
    qs = [noise_stability(embed, images, sigma=s, draws=draws).cpu().numpy() for s in levels]
    bad = np.flatnonzero(~np.isfinite(qs).all(axis=0))
    if len(bad):
        raise ValueError(f"the recognizer gave an unusable embedding for {len(bad)} image(s), first at position {bad[0]}")
    q = qs[0] if len(qs) == 1 else np.mean([percentile(v) for v in qs], axis=0)
    pct = percentile(q)
    return q, pct, pct < 20


def best_per_person(q, person):
    """True for the most stable image of each person (the first one on a tie)."""
    q, person = np.asarray(q), np.asarray(person)
    keep = np.zeros(len(q), dtype=bool)
    for p in np.unique(person):
        members = np.flatnonzero(person == p)
        keep[members[np.argmax(q[members])]] = True
    return keep


def _ranks(v):
    _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def blend(q, quality, person, weight=0.6):
    """Rank each person's images by stability and quality together, 0 (worst) to 1 (best).

    Each score is replaced by its rank among the images of the same person, scaled to 0 to 1, so the two need not share
    a scale: (1 - weight) * stability rank + weight * quality rank. The default weight is the one used in the paper.
    A tie goes to the more stable image. A person with two images gets the image of higher quality if weight > 0.5.
    """
    q, quality, person = np.asarray(q, dtype=float), np.asarray(quality, dtype=float), np.asarray(person)
    if not len(q) == len(quality) == len(person):
        raise ValueError("stability, quality and person need one value per image")
    if not 0 <= weight <= 1:
        raise ValueError("the quality weight must be between 0 and 1")
    if not np.isfinite(quality).all():
        raise ValueError("every image needs a quality score")
    out = np.ones(len(q))
    for p in np.unique(person):
        members = np.flatnonzero(person == p)
        if len(members) > 1:
            stable, good = ((_ranks(v[members]) - 1) / (len(members) - 1) for v in (q, quality))
            out[members] = (1 - weight) * stable + weight * good + 1e-9 * q[members]
    return out


def agreement(q1, q2):
    """Spearman correlation between two recognizers' scores of the same images."""
    if len(q1) != len(q2) or len(q1) < 3:
        raise ValueError("agreement needs the same three or more images scored twice")
    a, b = _ranks(np.asarray(q1)), _ranks(np.asarray(q2))
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        raise ValueError("agreement is undefined when all scores are equal")
    return float(np.corrcoef(a, b)[0, 1])


def equal_error_rate(embed, images, person):
    """Verification equal error rate over all image pairs (person: one label per image)."""
    with torch.no_grad():
        z = torch.cat([embed(images[i:i + 64].float()) for i in range(0, len(images), 64)])
    z = z / z.norm(dim=1, keepdim=True)
    s = (z @ z.T).cpu().numpy()
    p = np.asarray(person)
    i, j = np.triu_indices(len(p), 1)
    same, v = p[i] == p[j], s[i, j]
    if same.all() or not same.any():
        raise ValueError("the check needs several people, with at least two photographs of one of them")
    t, f, th = np.sort(v[same]), np.sort(v[~same]), np.unique(v)
    miss = np.searchsorted(t, th, "left") / len(t)
    false = 1 - np.searchsorted(f, th, "left") / len(f)
    k = np.argmin(abs(miss - false))
    return float((miss[k] + false[k]) / 2)
