"""Ham phu tro xu ly anh (chi dung numpy) va tao/doc anh thu nghiem."""
import numpy as np
from config import SIZE


def gaussian_blur(img, sigma):
    """Lam mem Gauss tach roi (hang roi cot), bien phan chieu."""
    r = int(4 * sigma + 0.5)
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    h, w = img.shape
    p = np.pad(img, r, mode="symmetric")                              # (h+2r, w+2r)
    tmp = sum(k[i] * p[:, i:i + w] for i in range(2 * r + 1))         # loc theo hang -> (h+2r, w)
    return sum(k[i] * tmp[i:i + h, :] for i in range(2 * r + 1))      # loc theo cot  -> (h, w)


def binary_dilate(mask, tol):
    """Gian no anh nhi phan bang phan tu cau truc vuong (2*tol+1)."""
    m, n = mask.shape
    p = np.pad(mask, tol, mode="constant")
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(2 * tol + 1):
        for dx in range(2 * tol + 1):
            out |= p[dy:dy + m, dx:dx + n]
    return out


def binary_erode4(mask):
    """Xoi mon voi lang gieng 4 (chu thap)."""
    p = np.pad(mask, 1, mode="constant")
    return mask & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]


def synthetic_image(size=SIZE):
    """Anh co hinh chu nhat, hinh tron, tam giac; tra ve (anh, bien ground truth)."""
    label = np.zeros((size, size), dtype=int)
    yy, xx = np.mgrid[:size, :size]
    label[40:110, 30:120] = 1                                        # chu nhat
    label[(yy - 170) ** 2 + (xx - 80) ** 2 < 45 ** 2] = 2            # hinh tron
    tri = (yy > 60) & (yy < 200) & (xx > 150) & (xx - 150 < (yy - 60) * 0.7) & (xx < 230)
    label[tri] = 3                                                   # tam giac
    levels = np.array([60.0, 200.0, 140.0, 235.0])
    img = levels[label]
    gt = np.zeros_like(label, dtype=bool)
    gt[:-1, :] |= label[:-1, :] != label[1:, :]
    gt[:, :-1] |= label[:, :-1] != label[:, 1:]
    img = gaussian_blur(img, 1.0)                                    # lam mem nhe cho giong anh that
    return img, gt


def load_gray(path, size=SIZE):
    """Doc anh that, chuyen xam, resize ve size x size."""
    from PIL import Image
    im = Image.open(path).convert("L").resize((size, size))
    return np.asarray(im, dtype=float)
