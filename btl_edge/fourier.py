"""Bien doi Fourier 2D tu cai dat (FFT radix-2 Cooley-Tukey)."""
import numpy as np


def fft1d(x):
    """FFT 1D doc theo truc cuoi cung; chieu dai phai la luy thua cua 2."""
    x = np.asarray(x, dtype=complex)
    n = x.shape[-1]
    if n == 1:
        return x
    even = fft1d(x[..., 0::2])
    odd = fft1d(x[..., 1::2])
    tw = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + tw, even - tw], axis=-1)


def fft2(img):
    """DFT 2D = FFT theo hang roi FFT theo cot."""
    a = fft1d(img)
    return fft1d(a.T).T


def ifft2(spec):
    """DFT nguoc: ifft2(X) = conj(fft2(conj(X))) / (M*N)."""
    m, n = spec.shape
    return np.conj(fft2(np.conj(spec))) / (m * n)


def fftshift(x):
    """Dich thanh phan tan so 0 ve tam pho."""
    return np.roll(x, (x.shape[0] // 2, x.shape[1] // 2), axis=(0, 1))
