"""Bo loc: Ideal high-pass (mien Fourier) va Sobel (mien khong gian)."""
import numpy as np
from fourier import fft2, ifft2, fftshift


def ideal_highpass_mask(shape, d0):
    """H(u,v) = 0 neu D(u,v) <= D0, 1 neu D(u,v) > D0 (pho da dich ve tam)."""
    m, n = shape
    u = np.arange(m) - m // 2
    v = np.arange(n) - n // 2
    d = np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)
    return (d > d0).astype(float)


def ideal_hpf_response(img, d0):
    """Loc thong cao Ideal. Tra ve (do lon dap ung, pho, mat na)."""
    spec = fftshift(fft2(img))
    mask = ideal_highpass_mask(img.shape, d0)
    filtered = fftshift(spec * mask)            # fftshift tu nghich cho kich thuoc chan
    resp = np.abs(ifft2(filtered))
    return resp, spec, mask


def sobel_response(img):
    """Do lon gradient Sobel."""
    p = np.pad(img, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[1:-1, :-2] + p[2:, :-2])
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]) - (p[:-2, :-2] + 2 * p[:-2, 1:-1] + p[:-2, 2:])
    return np.hypot(gx, gy)
