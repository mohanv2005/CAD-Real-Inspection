"""Draw detect.py's decisions: one composite per image (real left, CAD right) + outputs/results.csv.

PRESENT green on both; MISSING red outline + red fill on real, red outline on CAD; UNCERTAIN orange on both;
NOT_CHECKABLE not drawn (count in header). Outlines come from each component's blob_mask (largest blob
only; stray slivers dropped by the loader). The CAD render is brightened for display only.
Writes outputs/vis/<key>.png (full resolution) and outputs/vis/<key>.jpg (1600 px wide, quality 80).
Run:  .venv\\Scripts\\python.exe visualize.py
"""
import os
import csv
import shutil

import numpy as np
import cv2

from loader import ROOT
from detect import run

OUT_DIR = os.path.join(ROOT, "outputs", "vis")
CSV_PATH = os.path.join(ROOT, "outputs", "results.csv")
CSV_DOCS = os.path.join(ROOT, "docs", "results.csv")          # tracked copy (outputs/ is gitignored)
DOCS_EXAMPLE = "tc2_bg"                                       # composite copied to docs/ for the README
JPEG_W, JPEG_Q = 1600, 80
FILL_ALPHA = 0.35
COLORS = {"PRESENT": (0, 200, 0), "MISSING": (0, 0, 255), "UNCERTAIN": (0, 165, 255)}   # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX
REASON_TEXT = {"FLAT_INTERIOR": "no structure in region (absent / painted over)",   # header only; CSV keeps codes
               "CORNER_LOW": "hex corners not found (empty hole)",
               "LOW_TEXTURE": "surface covered / occluded",
               "BELOW_T_HI": "weak outline evidence"}
EXPECTED = {"tc1_bg": (14, 0, 0, 18), "tc1_ti": (12, 2, 0, 18), "tc1_ti2": (13, 0, 1, 18),
            "tc1_ti3": (13, 0, 1, 18), "tc2_bg": (6, 2, 0, 24)}


def brighten(cad):
    """Linear gain so the 99th percentile of non-black CAD pixels maps to 255 (display only)."""
    gray = cv2.cvtColor(cad, cv2.COLOR_BGR2GRAY)
    p99 = float(np.percentile(gray[gray > 0], 99))
    gain = 255.0 / max(p99, 1.0)
    return np.clip(cad.astype(np.float32) * gain, 0, 255).astype(np.uint8), gain


def contours_of(comp):
    blob = comp["blob_mask"].astype(np.uint8)
    n, _ = cv2.connectedComponents(blob, connectivity=8)
    assert n == 2, f"ID {comp['id']}: blob_mask has {n - 1} blobs, expected the largest only"
    cs, _ = cv2.findContours(blob, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE, offset=tuple(comp["offset"]))
    return cs


def put_text(img, text, org, scale, color, thick):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def label_pos(comp, cls, tw, th, lw, W):
    """Hex bolts: centred above the part; ID 2 (box): inside the middle of its top edge; others: right of the part."""
    ox, oy = comp["offset"]
    h, w = comp["blob_mask"].shape
    if comp["id"] == 2:
        ys, xs = np.nonzero(comp["blob_mask"])
        xm = int(np.median(xs))                         # middle column; its topmost pixel is the top edge
        x, y = ox + xm - tw // 2, oy + int(ys[xs == xm].min()) + 3 * lw + th
    elif cls == "hex":
        x, y = ox + w // 2 - tw // 2, oy - lw - 2      # centred above the bolt
    else:
        x, y = ox + w + lw + 2, oy + th
    return int(min(max(x, 2), W - tw - 2)), int(max(y, th + 2))


def draw_panel(img, comps, decisions, results, lw, lscale, lthick, fill):
    H, W = img.shape[:2]
    for comp in comps:
        if not comp["checkable"]:
            continue
        status = decisions[comp["id"]][0]
        col = COLORS[status]
        if fill and status == "MISSING":
            ox, oy = comp["offset"]
            h, w = comp["blob_mask"].shape
            region = img[oy:oy + h, ox:ox + w]
            m = comp["blob_mask"]
            region[m] = ((1 - FILL_ALPHA) * region[m] + FILL_ALPHA * np.array(col, np.float32)).astype(np.uint8)
        cv2.drawContours(img, contours_of(comp), -1, col, lw, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(str(comp["id"]), FONT, lscale, lthick)
        x, y = label_pos(comp, results[comp["id"]]["cls"], tw, th, lw, W)
        put_text(img, str(comp["id"]), (x, y), lscale, (255, 255, 255), lthick)


def composite(key, d):
    tc = d["tc"]
    real, (cad, gain) = tc["real"].copy(), brighten(tc["cad"])
    assert real.shape == cad.shape, f"{key}: real {real.shape} vs CAD {cad.shape}"
    H, W = real.shape[:2]
    u = 2 * W / JPEG_W                                  # full-res pixels per JPEG pixel
    lw = max(3, round(W / 400))
    lscale, lthick = 0.45 * u, max(1, round(u))
    draw_panel(real, tc["components"], d["decisions"], d["results"], lw, lscale, lthick, fill=True)
    draw_panel(cad, tc["components"], d["decisions"], d["results"], lw, lscale, lthick, fill=False)

    c = d["counts"]

    def listed(status):
        ids = [f"ID {i} ({REASON_TEXT.get(r, r)})" for i, (s, r) in d["decisions"].items() if s == status]
        return f"{status}: " + (", ".join(ids) if ids else "none")

    tscale, tthick, line_h = 0.6 * u, max(1, round(1.2 * u)), int(28 * u)
    lines = [f"{key}  {tc['case_dir'].replace(ROOT, '').lstrip(os.sep)}{os.sep}{d['name']}   "
             f"P {c['PRESENT']}  M {c['MISSING']}  U {c['UNCERTAIN']}  NC {c['NOT_CHECKABLE']} (not drawn)   |   "
             f"left: real photo, right: CAD render (brightened x{gain:.1f} for display only)",
             None,                                       # legend line (drawn with swatches)
             listed("MISSING"),
             listed("UNCERTAIN")]
    header = np.full((line_h * len(lines) + line_h // 2, 2 * W, 3), 40, np.uint8)
    x0 = int(10 * u)
    for k, text in enumerate(lines):
        y = line_h * (k + 1)
        if text is not None:
            put_text(header, text, (x0, y), tscale, (255, 255, 255), tthick)
            continue
        x = x0
        for label, col in (("PRESENT", COLORS["PRESENT"]), ("MISSING (red fill on real)", COLORS["MISSING"]),
                           ("UNCERTAIN", COLORS["UNCERTAIN"])):
            sw = int(18 * u)
            cv2.rectangle(header, (x, y - sw), (x + sw, y), col, -1)
            x += sw + int(6 * u)
            put_text(header, label, (x, y), tscale, (255, 255, 255), tthick)
            x += cv2.getTextSize(label, FONT, tscale, tthick)[0][0] + int(24 * u)
    sep = np.full((H, max(2, lw), 3), 255, np.uint8)
    body = np.hstack([real, sep, cad])
    header = cv2.resize(header, (body.shape[1], header.shape[0])) if header.shape[1] != body.shape[1] else header
    return np.vstack([header, body])


def csv_rows(key, d):
    rows = []
    for comp in d["tc"]["components"]:
        sid = comp["id"]
        if not comp["checkable"]:
            rows.append([key, sid, comp["name"], "", "NOT_CHECKABLE", comp["reason"], "", "", "", ""])
            continue
        r = d["results"][sid]
        status, reason = d["decisions"][sid]
        t = d["th"][r["cls"]]
        f = lambda v: "" if v is None else f"{v:.3f}"          # noqa: E731
        rows.append([key, sid, comp["name"], r["cls"], status, reason, f(r["score"]), f(r["corner"]),
                     f(t["present_thr"]), f(t.get("missing_max"))])
    return rows


if __name__ == "__main__":
    out = run()
    os.makedirs(OUT_DIR, exist_ok=True)
    written, rows, total_kb = [], [], 0.0
    print("\nvisualisation:")
    for key, d in out.items():
        c = d["counts"]
        n_ids = len(d["tc"]["components"])
        assert (c["PRESENT"], c["MISSING"], c["UNCERTAIN"], c["NOT_CHECKABLE"]) == EXPECTED[key], (key, c)
        assert sum(c.values()) == n_ids, (key, c, n_ids)
        img = composite(key, d)
        png, jpg = os.path.join(OUT_DIR, f"{key}.png"), os.path.join(OUT_DIR, f"{key}.jpg")
        assert cv2.imwrite(png, img), png
        small = cv2.resize(img, (JPEG_W, round(img.shape[0] * JPEG_W / img.shape[1])), interpolation=cv2.INTER_AREA)
        assert cv2.imwrite(jpg, small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q]), jpg
        written += [png, jpg]
        kb = os.path.getsize(jpg) / 1024
        total_kb += kb
        rows += csv_rows(key, d)
        print(f"   {key:8} composite {img.shape[1]}x{img.shape[0]}  jpeg {small.shape[1]}x{small.shape[0]} "
              f"{kb:6.1f} KB  ({c['PRESENT']}/{c['MISSING']}/{c['UNCERTAIN']}/{c['NOT_CHECKABLE']})")
    print(f"   JPEG total {total_kb:.1f} KB")
    example = os.path.join(ROOT, "docs", f"{DOCS_EXAMPLE}.jpg")
    shutil.copyfile(os.path.join(OUT_DIR, f"{DOCS_EXAMPLE}.jpg"), example)
    print(f"   copied {DOCS_EXAMPLE}.jpg -> {os.path.relpath(example, ROOT)}")

    for path in (CSV_PATH, CSV_DOCS):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["image", "id", "name", "class", "status", "reason", "score", "corner", "threshold",
                         "missing_max"])
            wr.writerows(rows)
    with open(CSV_PATH, "rb") as a, open(CSV_DOCS, "rb") as b:
        assert a.read() == b.read(), "docs/results.csv differs from outputs/results.csv"

    assert len(written) == 10 and all(os.path.isfile(p) for p in written), written
    with open(CSV_PATH, newline="", encoding="utf-8") as fh:
        back = list(csv.DictReader(fh))
    assert len(back) == sum(len(d["tc"]["components"]) for d in out.values()), len(back)
    for key in out:
        st = [r["status"] for r in back if r["image"] == key]
        got = tuple(st.count(s) for s in ("PRESENT", "MISSING", "UNCERTAIN", "NOT_CHECKABLE"))
        assert got == EXPECTED[key], (key, got)
    print(f"   {len(back)} CSV rows -> {os.path.relpath(CSV_PATH, ROOT)}; 10 images -> {os.path.relpath(OUT_DIR, ROOT)}")
    print("ALL VISUALISATION CHECKS PASSED")
