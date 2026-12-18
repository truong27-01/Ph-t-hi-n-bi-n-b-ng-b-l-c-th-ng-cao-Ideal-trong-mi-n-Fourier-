"""Cac thi nghiem: moi ham tao mot hinh ket qua va in so lieu."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from filters import ideal_hpf_response, sobel_response
from thresholding import normalize, to_edge_map, ideal_hpf_edges, sobel_edges
from metrics import evaluate, edge_thickness


def _hide_ticks(axes):
    for a in np.ravel(axes):
        a.set_xticks([])
        a.set_yticks([])


def exp_pipeline(img, gt, d0, out):
    """Hinh 1: quy trinh Fourier va so sanh do ro net tren anh sach.
    Tra ve (bien Ideal, bien Sobel)."""
    resp_h, spec, mask = ideal_hpf_response(img, d0)
    e_h = to_edge_map(resp_h)
    resp_s = sobel_response(img)
    e_s = to_edge_map(resp_s)

    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    ax = ax.ravel()
    ax[0].imshow(img, cmap="gray"); ax[0].set_title("Anh goc")
    ax[1].imshow(np.log1p(np.abs(spec)), cmap="gray"); ax[1].set_title("Pho bien do (log, da dich tam)")
    ax[2].imshow(mask, cmap="gray"); ax[2].set_title(f"Ideal HPF, D0 = {d0}")
    ax[3].imshow(normalize(resp_h), cmap="gray"); ax[3].set_title("Dap ung sau loc (|IDFT|)")
    ax[4].imshow(e_h, cmap="gray"); ax[4].set_title("Bien: Ideal HPF + Otsu")
    ax[5].imshow(normalize(resp_s), cmap="gray"); ax[5].set_title("Dap ung Sobel")
    ax[6].imshow(e_s, cmap="gray"); ax[6].set_title("Bien: Sobel + Otsu")
    if gt is not None:
        ax[7].imshow(gt, cmap="gray"); ax[7].set_title("Bien chuan (ground truth)")
    else:
        ax[7].axis("off")
    _hide_ticks(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "1_quy_trinh_va_so_sanh.png"), dpi=130)
    plt.close()

    print("\n=== ANH SACH (khong nhieu) ===")
    for name, e in [("Ideal HPF", e_h), ("Sobel", e_s)]:
        line = f"{name:10s} | so pixel bien = {int(e.sum()):6d} | do day ~ {edge_thickness(e):.2f}"
        if gt is not None:
            p, r, f = evaluate(e, gt)
            line += f" | P={p:.3f} R={r:.3f} F1={f:.3f}"
        print(line)
    return e_h, e_s


def exp_d0(img, gt, out, d0s=(5, 15, 30, 60, 100)):
    """Hinh 2: anh huong cua ban kinh cat D0."""
    fig, ax = plt.subplots(1, len(d0s), figsize=(4 * len(d0s), 4.2))
    print("\n=== ANH HUONG CUA BAN KINH CAT D0 ===")
    for a, d0 in zip(ax, d0s):
        e = ideal_hpf_edges(img, d0)
        a.imshow(e, cmap="gray")
        t = f"D0 = {d0}"
        if gt is not None:
            p, r, f = evaluate(e, gt)
            t += f"\nF1 = {f:.3f}"
            print(f"D0 = {d0:3d} | P={p:.3f} R={r:.3f} F1={f:.3f} | pixel bien = {int(e.sum())}")
        a.set_title(t)
    _hide_ticks(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "2_anh_huong_D0.png"), dpi=130)
    plt.close()


def exp_noise(img, gt, d0, out, base_h, base_s, rng,
              sigmas=(0, 5, 10, 20, 30), n_rep=5):
    """Hinh 3 va 4: do nhay voi nhieu Gauss.
    base_h, base_s: so pixel bien cua anh sach (de chuan hoa do thi)."""
    rows = []
    fig, ax = plt.subplots(3, len(sigmas), figsize=(3.6 * len(sigmas), 11))
    print("\n=== DO NHAY VOI NHIEU GAUSS (trung binh %d lan) ===" % n_rep)
    print("sigma | Ideal: F1  | Sobel: F1  | Ideal: #px | Sobel: #px" if gt is not None
          else "sigma | Ideal: #px | Sobel: #px")
    for j, s in enumerate(sigmas):
        f_h, f_s, n_h, n_s = [], [], [], []
        for k in range(n_rep):
            noisy = img + rng.normal(0, s, img.shape)
            eh, es = ideal_hpf_edges(noisy, d0), sobel_edges(noisy)
            n_h.append(eh.sum()); n_s.append(es.sum())
            if gt is not None:
                f_h.append(evaluate(eh, gt)[2]); f_s.append(evaluate(es, gt)[2])
            if k == 0:
                ax[0, j].imshow(np.clip(noisy, 0, 255), cmap="gray", vmin=0, vmax=255)
                ax[1, j].imshow(eh, cmap="gray"); ax[2, j].imshow(es, cmap="gray")
                ax[0, j].set_title(f"sigma = {s}")
        rows.append((s, np.mean(f_h) if f_h else np.nan, np.mean(f_s) if f_s else np.nan,
                     np.mean(n_h), np.mean(n_s)))
        r = rows[-1]
        if gt is not None:
            print(f"{s:5d} | {r[1]:10.3f} | {r[2]:10.3f} | {r[3]:10.0f} | {r[4]:10.0f}")
        else:
            print(f"{s:5d} | {r[3]:10.0f} | {r[4]:10.0f}")
    ax[0, 0].set_ylabel("Anh nhieu"); ax[1, 0].set_ylabel("Ideal HPF + Otsu"); ax[2, 0].set_ylabel("Sobel + Otsu")
    _hide_ticks(ax)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "3_nhieu_Gauss.png"), dpi=120)
    plt.close()

    rows = np.array(rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    if gt is not None:
        ax[0].plot(rows[:, 0], rows[:, 1], "o-", label="Ideal HPF")
        ax[0].plot(rows[:, 0], rows[:, 2], "s-", label="Sobel")
        ax[0].set_ylabel("F1 (dung sai 2 px)"); ax[0].set_title("Chat luong bien theo muc nhieu")
        ax[0].set_xlabel("do lech chuan nhieu sigma"); ax[0].legend(); ax[0].grid(alpha=.3)
    else:
        ax[0].axis("off")
    ax[1].plot(rows[:, 0], rows[:, 3] / max(base_h, 1), "o-", label="Ideal HPF")
    ax[1].plot(rows[:, 0], rows[:, 4] / max(base_s, 1), "s-", label="Sobel")
    ax[1].set_xlabel("do lech chuan nhieu sigma"); ax[1].set_ylabel("so pixel bien / so pixel bien anh sach")
    ax[1].set_title("Muc tang bien gia"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "4_do_thi_nhieu.png"), dpi=130)
    plt.close()
