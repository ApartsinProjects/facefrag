"""Noise stability: a forward-only estimator of per-image adversarial fragility.

    q = noise_stability(embed, images)          # higher q = more robust image

`embed` maps a batch of images (float tensor, N x 3 x H x W, pixel values 0 to 255) to embeddings (N x D); it may be
any face recognizer, including one other than the recognizer to be protected. The score is the mean cosine similarity
between the embedding of the clean image and the embeddings of `draws` copies with Gaussian pixel noise of standard
deviation `sigma` (pixel units on the 0 to 255 scale). The defaults (sigma 4, eight draws) are the benchmark settings;
one draw already gives most of the forecasting strength. No gradients are used.

One minus the score is a Monte-Carlo estimate of (sigma^2 / 2) * ||J||_F^2, with J the input Jacobian of the
unit-normalized embedding.

Do not change the order of the random draws: tests/test_core.py pins it to the scores published with the paper.
"""
import torch


def unit(z):
    return z / z.norm(dim=1, keepdim=True)


@torch.no_grad()
def noise_stability(embed, images, sigma=4.0, draws=8, batch_size=64, seed=0):
    """Return a 1-D tensor with one score per image (mean cosine between clean and noisy embeddings)."""
    gen = torch.Generator(device=images.device).manual_seed(seed)
    out = []
    for s in range(0, len(images), batch_size):
        x = images[s:s + batch_size].float()
        z = unit(embed(x))
        acc = torch.zeros(len(x), device=x.device)
        for _ in range(draws):
            noisy = (x + sigma * torch.randn(x.shape, device=x.device, generator=gen)).clamp(0, 255)
            acc += (unit(embed(noisy)) * z).sum(1)
        out.append(acc / draws)
    return torch.cat(out)
