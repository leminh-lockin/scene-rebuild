"""Mask of the single object in a product picture on a plain background (SAM 2.1 on CPU, checked against the background colour).

python -m production.cutout a.png [b.png ...]   -> a_mask.png next to each picture"""
import sys
from pathlib import Path

import cv2
import numpy as np


def main(paths):
    import torch
    from transformers import Sam2Model, Sam2Processor
    from scenerebuild.perception.run import SAM
    torch.set_num_threads(6)
    proc = Sam2Processor.from_pretrained(SAM[0], revision=SAM[1])
    model = Sam2Model.from_pretrained(SAM[0], revision=SAM[1]).eval()
    for p in map(Path, paths):
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        edge = np.concatenate([lab[:12].reshape(-1, 3), lab[-12:].reshape(-1, 3), lab[:, :12].reshape(-1, 3), lab[:, -12:].reshape(-1, 3)])
        diff = np.linalg.norm(lab - np.median(edge, 0), axis=-1)
        ys, xs = np.nonzero(cv2.morphologyEx((diff > 28).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))))
        box = [[[float(np.percentile(xs, .2)), float(np.percentile(ys, .2)), float(np.percentile(xs, 99.8)), float(np.percentile(ys, 99.8))]]]
        inp = proc(images=img, input_boxes=box, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp)
        m = proc.post_process_masks(out.pred_masks, inp["original_sizes"])[0][0].numpy()
        m = m[int(out.iou_scores[0, 0].argmax())] > 0
        m &= diff > 6                                  # holes between legs show the background
        m |= (diff > 60) & (cv2.dilate(m.astype(np.uint8), np.ones((9, 9))) > 0)
        n, lb, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
        m = np.isin(lb, [i for i in range(1, n) if st[i, 4] > 0.002 * m.sum()])
        n, lb, st, _ = cv2.connectedComponentsWithStats((~m).astype(np.uint8), connectivity=4)
        m |= np.isin(lb, [i for i in range(1, n) if st[i, 4] < 0.003 * m.sum()])   # specks, not real openings
        cv2.imwrite(str(p.with_name(p.stem + "_mask.png")), m.astype(np.uint8) * 255)
        print(p.name, round(float(m.mean()), 3))


if __name__ == "__main__":
    main(sys.argv[1:])
