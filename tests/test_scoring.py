import numpy as np
import pytest
import torch

from facefrag import agreement, best_per_person, equal_error_rate, noise_stability, percentile, score


def test_flag_marks_the_least_stable_fifth(net, pictures):
    q, pct, low = score(net, pictures)
    assert low.sum() == 4 and q[low].max() <= q[~low].min()
    assert np.array_equal(q, noise_stability(net, pictures).numpy())


def test_several_levels_average_the_ranks(net, pictures):
    low, high = (score(net, pictures, s)[1] for s in (0.5, 16))
    assert np.allclose(score(net, pictures, [0.5, 16])[0], (low + high) / 2)
    assert np.allclose(score(net, pictures, [4, 4])[0], score(net, pictures, 4)[1])


def test_percentile():
    assert percentile([0.2, 0.9, 0.5, 0.1]).tolist() == [37.5, 87.5, 62.5, 12.5]


@pytest.mark.parametrize("bad", [dict(sigma=0), dict(sigma=[4, -1]), dict(draws=0)])
def test_bad_settings_are_refused(net, pictures, bad):
    with pytest.raises(ValueError):
        score(net, pictures, **bad)


def test_no_images_is_refused(net, pictures):
    with pytest.raises(ValueError, match="no images"):
        score(net, pictures[:0])


def test_unusable_embedding_is_reported(pictures):
    with pytest.raises(ValueError, match="unusable embedding for 1 image"):
        score(lambda x: x.flatten(1) * (x[:, :1, 0, 0] < 900), torch.cat([pictures[:3], torch.full((1, 3, 32, 32), float("nan"))]))


def test_best_per_person():
    keep = best_per_person([0.9, 0.95, 0.5, 0.7, 0.7], ["a", "a", "b", "c", "c"])
    assert keep.tolist() == [False, True, True, True, False]


def test_agreement():
    assert agreement([1, 2, 3, 4], [10, 20, 30, 400]) == pytest.approx(1)
    assert agreement([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
    assert agreement([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9487, abs=1e-4)
    for bad in (([1, 2, 3], [1, 2]), ([1, 1, 1], [1, 2, 3])):
        with pytest.raises(ValueError):
            agreement(*bad)


def test_equal_error_rate_finds_the_right_channel_order():
    def red(z):                                            # a "recognizer" that sees red only
        return z[:, 0, ::4, ::4].flatten(1)

    rng = torch.Generator().manual_seed(0)
    base = torch.rand(6, 3, 32, 32, generator=rng) * 200
    photos = torch.cat([base, base])
    photos[:, 2] = torch.rand(12, 32, 32, generator=rng) * 200   # identity in red, noise in blue
    person = list(range(6)) * 2
    assert equal_error_rate(red, photos, person) == 0
    assert equal_error_rate(lambda z: red(z[:, [2, 1, 0]]), photos, person) > 0.2


def test_equal_error_rate_needs_pairs_of_both_kinds(net, pictures):
    for person in ([0] * 20, list(range(20))):
        with pytest.raises(ValueError, match="several people"):
            equal_error_rate(net, pictures, person)
