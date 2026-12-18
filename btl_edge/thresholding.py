"""Nguong hoa (Otsu) de tao anh bien nhi phan."""
import numpy as np
from config import BORDER
from filters import ideal_hpf_response, sobel_response


def normalize(x):
    x = x - x.min()
    return x / (x.max() + 1e-12)


def otsu_threshold(resp, bins=256):
    """Chon nguong toi uu bang cuc dai phuong sai giua hai lop."""
    r = normalize(resp)
    hist, edges = np.histogram(r, bins=bins, range=(0, 1))
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    mu_t = mu[-1]
    sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega) + 1e-12)
    return edges[np.argmax(sigma_b) + 1]


def to_edge_map(resp, thr=None):
    """Chuan hoa, bo vien, nguong hoa -> anh bien nhi phan."""
    r = normalize(resp)
    r[:BORDER, :] = r[-BORDER:, :] = 0
    r[:, :BORDER] = r[:, -BORDER:] = 0
    if thr is None:
        thr = otsu_threshold(r)
    return r > thr


def ideal_hpf_edges(img, d0):
    resp, _, _ = ideal_hpf_response(img, d0)
    return to_edge_map(resp)


def sobel_edges(img):
    return to_edge_map(sobel_response(img))
