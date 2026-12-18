"""Do do chat luong anh bien."""
import numpy as np
from image_utils import binary_dilate, binary_erode4


def evaluate(pred, gt, tol=2):
    """Precision / Recall / F1 voi dung sai tol pixel."""
    gt_d = binary_dilate(gt, tol)
    pr_d = binary_dilate(pred, tol)
    prec = (pred & gt_d).sum() / max(pred.sum(), 1)
    rec = (gt & pr_d).sum() / max(gt.sum(), 1)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    return prec, rec, f1


def edge_thickness(edge):
    """Do day trung binh cua net bien: xoi mon dan, moi pixel duoc diem = so lan song sot."""
    if edge.sum() == 0:
        return 0.0
    depth = np.zeros(edge.shape)
    cur = edge.copy()
    while cur.any():
        depth += cur
        cur = binary_erode4(cur)
    return float(2 * depth[edge].mean())
