"""Task 2: measure edge-support evidence for every checkable component. No PRESENT/MISSING decisions.

S(d) = fraction of a component's mask-outline pixels that have a real-image Canny edge within d px
(nominal pose: outline used exactly where the mask puts it, no shift/rotation search).

Run:  .venv\\Scripts\\python.exe evidence.py
"""
import os
from collections import Counter

import numpy as np
import cv2

from loader import ROOT, DATASET, load_test_case

SIGMA, CANNY_LOW, CANNY_HIGH = 1.5, 50, 150
D_VALUES = (2, 4, 8)
D_SPLIT = 4             # d used for the neighbour split, local density and crop colouring
DENSITY_MARGIN = 20     # px around the bbox for local edge density
CROP_MARGIN, CROP_ZOOM = 40, 2
OUT_DIR = os.path.join(ROOT, "outputs", "task2")
KERNEL8 = np.ones((3, 3), np.uint8)   # 8-connected erosion

TC1, TC2 = DATASET, os.path.join(DATASET, "TestCase2")
RUNS = [("tc1", TC1, "BG_00.png"), ("tc1", TC1, "BG_00_TestImage.png"), ("tc1", TC1, "BG_00_TestImage2.png"),
        ("tc1", TC1, "BG_00_TestImage3.png"), ("tc2", TC2, "BG_00.png")]
TARGETS = {"tc1": (24, 10, 25, 7), "tc2": (28, 29, 30, 31)}


# --------------------------------------------------------------------------- edges

def edge_maps(bgr):
    """Global Canny edges for the whole image and the distance of every pixel to the nearest edge."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), SIGMA)
    edges = cv2.Canny(blur, CANNY_LOW, CANNY_HIGH, L2gradient=True)
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return edges, dist


# --------------------------------------------------------------------------- outline

def outline_of(mask):
    """Boundary pixels of a boolean mask (mask minus its 8-connected erosion), as (rows, cols).

    The mask is padded with 1 px of zeros first: a tightly cropped blob touches the array edge, and
    erosion must treat outside-the-array as background, otherwise edge-touching outline pixels vanish.
    """
    padded = np.pad(mask.astype(np.uint8), 1)
    eroded = cv2.erode(padded, KERNEL8, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    rows, cols = np.nonzero(padded & (1 - eroded))
    return rows - 1, cols - 1


def neighbour_labels(labels_padded, blob_padded, oy, ox, r, c, sid):
    """For each outline pixel (r, c in blob coords): the most common other ID among its 8 neighbours
    lying outside the blob; 0 ('background') if there is none. Ties -> smallest ID."""
    h, w = blob_padded.shape
    win = labels_padded[oy:oy + h, ox:ox + w]        # labels_padded has +1 offset, blob_padded too
    out = np.zeros(len(r), np.int32)
    for k, (y, x) in enumerate(zip(r + 1, c + 1)):
        cnt = Counter()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy or dx) and not blob_padded[y + dy, x + dx]:
                    lab = int(win[y + dy, x + dx])
                    if lab not in (0, sid):
                        cnt[lab] += 1
        if cnt:
            best = max(cnt.values())
            out[k] = min(l for l, n in cnt.items() if n == best)
    return out


# --------------------------------------------------------------------------- crops

def save_crop(path, real, edges, dist, comp, ys, xs):
    x, y, w, h = comp["bbox"]
    H, W = edges.shape
    x0, y0 = max(0, x - CROP_MARGIN), max(0, y - CROP_MARGIN)
    x1, y1 = min(W, x + w + CROP_MARGIN), min(H, y + h + CROP_MARGIN)
    img = (real[y0:y1, x0:x1] * 0.4).astype(np.uint8)
    img[edges[y0:y1, x0:x1] > 0] = (255, 255, 255)
    ok = dist[ys, xs] <= D_SPLIT
    img[ys[ok] - y0, xs[ok] - x0] = (0, 200, 0)
    img[ys[~ok] - y0, xs[~ok] - x0] = (0, 0, 255)
    img = cv2.resize(img, None, fx=CROP_ZOOM, fy=CROP_ZOOM, interpolation=cv2.INTER_NEAREST)
    assert cv2.imwrite(path, img), f"failed to write {path}"


# --------------------------------------------------------------------------- main

if __name__ == "__main__":
    # outline sanity check: a filled 9x9 square has 9*4 - 4 = 32 boundary pixels
    sq = np.ones((9, 9), bool)
    assert len(outline_of(sq)[0]) == 32, f"9x9 square outline: expected 32, got {len(outline_of(sq)[0])}"
    print("outline check passed: 9x9 square -> 32 px")
    print(f"Canny: Gaussian sigma {SIGMA}, thresholds {CANNY_LOW}/{CANNY_HIGH}, L2gradient; d = {D_VALUES}")

    os.makedirs(OUT_DIR, exist_ok=True)
    written, s4_table = [], {}

    for tag, case_dir, real_name in RUNS:
        print(f"\n===== {tag} / {real_name}")
        tc = load_test_case(case_dir, real_name)
        real, labels = tc["real"], tc["labels"]
        edges, dist = edge_maps(real)
        H, W = labels.shape
        print(f"   edge density (whole image): {(edges > 0).mean():.4f}")
        labels_padded = np.pad(labels, 1)

        print(f"   {'ID':>3}  {'name':28}  {'outline':>7}  {'S(2)':>5}  {'S(4)':>5}  {'S(8)':>5}  {'local_dens':>10}")
        for comp in tc["components"]:
            if not comp["checkable"]:
                assert "scores" not in comp
                continue
            ox, oy = comp["offset"]
            r, c = outline_of(comp["blob_mask"])
            assert len(r) > 0, f"{tag}/{real_name} ID {comp['id']}: empty outline"
            ys, xs = r + oy, c + ox
            dvals = dist[ys, xs]
            scores = {d: float((dvals <= d).mean()) for d in D_VALUES}
            vals = [scores[d] for d in D_VALUES]
            assert all(0.0 <= v <= 1.0 for v in vals) and vals == sorted(vals), \
                f"{tag}/{real_name} ID {comp['id']}: bad scores {vals}"
            x, y, w, h = comp["bbox"]
            win = dist[max(0, y - DENSITY_MARGIN):min(H, y + h + DENSITY_MARGIN),
                       max(0, x - DENSITY_MARGIN):min(W, x + w + DENSITY_MARGIN)]
            local = float((win <= D_SPLIT).mean())
            comp["scores"] = scores
            print(f"   {comp['id']:>3}  {comp['name'][:28]:28}  {len(r):>7}  {scores[2]:>5.3f}  "
                  f"{scores[4]:>5.3f}  {scores[8]:>5.3f}  {local:>10.3f}")

            if comp["id"] in TARGETS[tag]:
                s4_table[(tag, comp["id"], real_name)] = scores[4]
                blob_padded = np.pad(comp["blob_mask"], 1)
                nb = neighbour_labels(labels_padded, blob_padded, oy, ox, r, c, comp["id"])
                parts = []
                for lab in sorted(set(nb.tolist())):
                    sel = nb == lab
                    parts.append(f"vs {lab}: {sel.sum()} px S(4)={float((dvals[sel] <= D_SPLIT).mean()):.3f}")
                assert sum(int((nb == lab).sum()) for lab in set(nb.tolist())) == len(r)
                print(f"        split by neighbour ID: " + " | ".join(parts))
                path = os.path.join(OUT_DIR, f"{tag}_{os.path.splitext(real_name)[0]}_id{comp['id']:02d}.png")
                save_crop(path, real, edges, dist, comp, ys, xs)
                written.append(path)

        missing = [c["id"] for c in tc["components"] if c["checkable"] and "scores" not in c]
        assert not missing, f"{tag}/{real_name}: checkable components without scores: {missing}"

    print("\n===== S(4) of explicit-target components across images")
    for tag in ("tc1", "tc2"):
        names = [n for t, _, n in RUNS if t == tag]
        print(f"   {tag}: {'ID':>3}  " + "  ".join(f"{n[:20]:>20}" for n in names))
        for sid in TARGETS[tag]:
            print(f"        {sid:>3}  " + "  ".join(f"{s4_table[(tag, sid, n)]:>20.3f}" for n in names))

    assert len(written) == 20, f"expected 20 crops written, got {len(written)}"
    absent = [p for p in written if not os.path.isfile(p)]
    assert not absent, f"crop files missing after write: {absent}"
    print(f"\n{len(written)} crops written to {os.path.relpath(OUT_DIR, ROOT)}")
    print("ALL CHECKS PASSED")
