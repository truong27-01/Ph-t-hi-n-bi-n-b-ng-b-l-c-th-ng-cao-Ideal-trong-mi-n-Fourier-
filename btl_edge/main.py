"""
Bai tap lon: Phat hien bien bang bo loc thong cao Ideal trong mien Fourier,
so sanh voi Sobel ve do ro net cua bien va do nhay voi nhieu.

Cau truc:
    config.py        tham so chung (SIZE, BORDER)
    fourier.py       FFT/IFFT 2D tu cai dat
    filters.py       Ideal high-pass, Sobel
    thresholding.py  chuan hoa, Otsu, tao anh bien
    image_utils.py   anh thu nghiem, lam mem Gauss, gian no/xoi mon
    metrics.py       Precision/Recall/F1, do day net bien
    experiments.py   cac thi nghiem va ve hinh
    main.py          diem vao chuong trinh (file nay)

Chay:
    python main.py                      # anh tong hop (co ground truth)
    python main.py --image anh.png      # anh that
    python main.py --d0 30 --out ketqua
Yeu cau: numpy, matplotlib (+ Pillow neu doc anh that)
"""
import argparse
import os
import numpy as np

from fourier import fft2
from image_utils import synthetic_image, load_gray
from experiments import exp_pipeline, exp_d0, exp_noise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="duong dan anh that (khong bat buoc)")
    ap.add_argument("--d0", type=float, default=30, help="ban kinh cat cua Ideal HPF")
    ap.add_argument("--out", default="ketqua", help="thu muc luu hinh")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. Doc / tao anh
    if args.image:
        img, gt = load_gray(args.image), None
    else:
        img, gt = synthetic_image()

    # 2. Kiem tra FFT tu cai dat so voi numpy
    err = np.max(np.abs(fft2(img) - np.fft.fft2(img)))
    print(f"[Kiem tra] sai so FFT tu cai dat vs numpy: {err:.3e}")

    # 3. Cac thi nghiem
    e_h, e_s = exp_pipeline(img, gt, args.d0, args.out)                 # hinh 1
    exp_d0(img, gt, args.out)                                           # hinh 2
    exp_noise(img, gt, args.d0, args.out,
              int(e_h.sum()), int(e_s.sum()), rng)                      # hinh 3, 4

    print(f"\nDa luu hinh vao thu muc: {args.out}/")


if __name__ == "__main__":
    main()
