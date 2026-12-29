import pytest
import torch

from facefrag import noise_stability


def test_no_noise_gives_one(net, pictures):
    assert torch.allclose(noise_stability(net, pictures, sigma=0.0), torch.ones(20), atol=1e-5)


def test_more_noise_lowers_the_score(net, pictures):
    q2, q8 = noise_stability(net, pictures, sigma=2.0), noise_stability(net, pictures, sigma=8.0)
    assert (q8 < q2).all() and (q2 < 1).all()


def test_same_seed_repeats_and_another_seed_differs(net, pictures):
    assert torch.equal(noise_stability(net, pictures), noise_stability(net, pictures))
    assert not torch.equal(noise_stability(net, pictures), noise_stability(net, pictures, seed=1))


def test_a_more_sensitive_recognizer_gives_lower_scores(pictures):
    offset = torch.zeros(3 * 32 * 32)
    offset[0] = 1e5
    steady = noise_stability(lambda x: x.flatten(1) + offset, pictures)
    assert (noise_stability(lambda x: x.flatten(1), pictures) < steady).all()


def test_matches_the_jacobian_formula(net, pictures):
    """For small noise, 1 - q is close to (sigma^2 / 2) times the squared Jacobian norm."""
    net(pictures[:1])

    def f(v):
        return torch.nn.functional.normalize(net(v.view(1, 3, 32, 32)), dim=1).squeeze(0)

    jacobian = torch.autograd.functional.jacobian(f, pictures[0].flatten())
    measured = 1 - noise_stability(net, pictures[:1], sigma=0.5, draws=4000)[0]
    assert float(measured / (0.5 ** 2 / 2 * jacobian.pow(2).sum())) == pytest.approx(1, abs=0.1)


def test_noise_is_clipped_to_the_pixel_range():
    seen = []
    noise_stability(lambda x: seen.append((float(x.min()), float(x.max()))) or x.flatten(1) + 1, torch.zeros(2, 3, 8, 8), sigma=50.0)
    assert all(lo >= 0 and hi <= 255 for lo, hi in seen) and max(hi for _, hi in seen) > 0


def test_uses_nine_passes_and_no_gradients(pictures):
    calls = []
    weight = torch.ones(1, requires_grad=True)
    q = noise_stability(lambda x: calls.append(1) or x.flatten(1) * weight, pictures)
    assert len(calls) == 9 and not q.requires_grad


def test_byte_images_score_like_float_images(net, pictures):
    whole = pictures.round()
    assert torch.equal(noise_stability(net, whole.to(torch.uint8)), noise_stability(net, whole))


def reference(embed, images, sigma=4.0, draws=8, batch_size=64, seed=0):
    """The published definition written out step by step, with the order of random draws used for the paper's scores."""
    gen, out = torch.Generator().manual_seed(seed), []
    for s in range(0, len(images), batch_size):
        x = images[s:s + batch_size]
        clean = torch.nn.functional.normalize(embed(x), dim=1)
        cos = [torch.nn.functional.cosine_similarity(clean, embed((x + sigma * torch.randn(x.shape, generator=gen)).clamp(0, 255)))
               for _ in range(draws)]
        out.append(torch.stack(cos).mean(0))
    return torch.cat(out)


def test_draw_order_is_unchanged(net, pictures):
    with torch.no_grad():
        many = pictures.repeat(4, 1, 1, 1)
        assert torch.allclose(noise_stability(net, many), reference(net, many), atol=1e-6)
