"""Per-frame online MOT evaluator (requires GT).

Metrics computed:
  TP, FP, FN     – per-frame and cumulative
  IDSw           – ID switch: GT object re-matched to a different prediction ID
  Fragm          – fragmentation: GT trajectory resumes after ≥1 missed frame
  MOTA           – cumulative: 1 - (FP + FN + IDSw) / GT_total
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _iou_matrix(pred_boxes, gt_boxes):
    """Compute IoU matrix (N_pred x N_gt), boxes in xyxy."""
    px1, py1, px2, py2 = pred_boxes[:, 0], pred_boxes[:, 1], pred_boxes[:, 2], pred_boxes[:, 3]
    gx1, gy1, gx2, gy2 = gt_boxes[:, 0],  gt_boxes[:, 1],  gt_boxes[:, 2],  gt_boxes[:, 3]

    ix1 = np.maximum(px1[:, None], gx1[None, :])
    iy1 = np.maximum(py1[:, None], gy1[None, :])
    ix2 = np.minimum(px2[:, None], gx2[None, :])
    iy2 = np.minimum(py2[:, None], gy2[None, :])
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)

    area_p = (px2 - px1) * (py2 - py1)
    area_g = (gx2 - gx1) * (gy2 - gy1)
    union  = area_p[:, None] + area_g[None, :] - inter
    return inter / np.maximum(union, 1e-6)


class MotEvaluator:
    IOU_THRESH = 0.5

    def __init__(self, gt_path):
        self.gt = self._load_gt(gt_path)

        self.gt_id_to_pred_id = {}   # gt_id -> last matched pred_id
        self.gt_tracked_last  = set()
        self.gt_ever_tracked  = set()
        self.gt_in_gap        = set()  # tracked → missed → waiting to resurface

        self.total_gt   = 0
        self.total_tp   = 0
        self.total_fp   = 0
        self.total_fn   = 0
        self.total_idsw = 0
        self.total_fragm = 0

    def _load_gt(self, gt_path):
        gt_by_frame = {}
        with open(gt_path) as f:
            for line in f:
                p = line.strip().split(',')
                if len(p) < 7:
                    continue
                frame_id = int(p[0])
                track_id = int(p[1])
                x, y, w, h = float(p[2]), float(p[3]), float(p[4]), float(p[5])
                conf  = int(p[6])
                cls   = int(p[7]) if len(p) > 7 else 1
                if conf == 0 or cls != 1:
                    continue
                gt_by_frame.setdefault(frame_id, []).append({
                    'id':   track_id,
                    'bbox': [x, y, x + w, y + h],
                })
        return gt_by_frame

    def update(self, frame_id, tracks):
        """Match tracks to GT for this frame and update cumulative stats.

        tracks: np.array (N, ≥5) – columns x1,y1,x2,y2,id,...
        Returns dict with per-frame and cumulative stats.
        """
        gt_objs = self.gt.get(frame_id, [])
        self.total_gt += len(gt_objs)

        if len(tracks) == 0 and len(gt_objs) == 0:
            self._advance_gaps(set())
            return self._make_stats(0, 0, 0, 0, 0)

        pred_boxes = tracks[:, :4] if len(tracks) > 0 else np.empty((0, 4))
        pred_ids   = tracks[:, 4].astype(int) if len(tracks) > 0 else np.array([], dtype=int)
        gt_boxes   = np.array([o['bbox'] for o in gt_objs]) if gt_objs else np.empty((0, 4))
        gt_ids     = [o['id'] for o in gt_objs]

        matches = []
        if len(pred_boxes) > 0 and len(gt_boxes) > 0:
            iou_mat = _iou_matrix(pred_boxes, gt_boxes)
            rows, cols = linear_sum_assignment(-iou_mat)
            matches = [(r, c) for r, c in zip(rows, cols) if iou_mat[r, c] >= self.IOU_THRESH]

        matched_pred = {r for r, _ in matches}
        gt_active_now = set()
        idsw  = 0
        fragm = 0

        for pred_idx, gt_idx in matches:
            gt_id   = gt_ids[gt_idx]
            pred_id = pred_ids[pred_idx]
            gt_active_now.add(gt_id)

            if gt_id in self.gt_in_gap:
                fragm += 1
                self.gt_in_gap.discard(gt_id)

            if gt_id in self.gt_id_to_pred_id and self.gt_id_to_pred_id[gt_id] != pred_id:
                idsw += 1
            self.gt_id_to_pred_id[gt_id] = pred_id

        self._advance_gaps(gt_active_now)

        tp = len(matches)
        fp = len(pred_boxes) - tp
        fn = len(gt_objs)   - tp

        self.total_tp    += tp
        self.total_fp    += fp
        self.total_fn    += fn
        self.total_idsw  += idsw
        self.total_fragm += fragm

        return self._make_stats(tp, fp, fn, idsw, fragm)

    def _advance_gaps(self, gt_active_now):
        """Update gap-tracking sets after matching."""
        for gt_id in self.gt_ever_tracked - gt_active_now:
            if gt_id in self.gt_tracked_last:
                self.gt_in_gap.add(gt_id)
        self.gt_tracked_last = gt_active_now
        self.gt_ever_tracked |= gt_active_now

    def _make_stats(self, tp, fp, fn, idsw, fragm):
        gt_denom   = max(1, self.total_gt)
        det_denom  = max(1, self.total_tp + self.total_fp)
        mota  = 1.0 - (self.total_fp + self.total_fn + self.total_idsw) / gt_denom
        prec  = self.total_tp / det_denom
        rec   = self.total_tp / gt_denom
        # AssA: fraction of TP matches where the GT kept the same pred ID (no switch)
        assa  = 1.0 - self.total_idsw / max(1, self.total_tp)
        return {
            'tp': tp, 'fp': fp, 'fn': fn, 'idsw': idsw, 'fragm': fragm,
            'cum_idsw':  self.total_idsw,
            'cum_fragm': self.total_fragm,
            'mota': mota,
            'prec': prec,
            'rec':  rec,
            'assa': assa,
        }
