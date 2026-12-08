"""Decide PRESENT / MISSING / UNCERTAIN for every checkable component and compare with the validation targets.

Evidence: direction-aware edge score. For each outline pixel p with outward normal n,
    ratio(p) = max_{t=-4..4} |g(p + t n) . n| / max(ring median |g|, floor)
score = median ratio over the outline, maximised over shifts (+/-8 px; hex parts +/-4 px) and, for hex
parts, rotations about the blob centroid (0-55 deg). Hex parts are decided on the corner score at the
best pose. Thresholds are calibrated per setup (test case) from its labelled images, with 0.9 slack on
the present minimum. Hex parts with interior/ring texture < 0.5 are UNCERTAIN (LOW_TEXTURE: occluded).

Run:  .venv\\Scripts\\python.exe detect.py
"""
import os
import time
import statistics

import numpy as np
import cv2

from loader import DATASET, load_test_case
from evidence import outline_of

IMG_SIGMA, MASK_SIGMA = 1.0, 2.0
T_RANGE = np.arange(-4, 5, dtype=np.float32)            # profile offsets along the normal (px)
RING_IN, RING_OUT, RING_MIN_PX, EXCL_PX = 10, 30, 200, 3
FLOOR_FRAC = 0.25                                        # floor = 0.25 x image median |g|
FLAT_FRAC = 0.10                                         # FLAT_INTERIOR: interior median |g| < 0.1 x floor
CORNER_FRAC, INTERIOR_ERODE, PAD = 0.20, 3, 12
SHIFTS = np.array([(dx, dy) for dy in range(-8, 9, 2) for dx in range(-8, 9, 2)], np.float32)
HEX_SHIFTS = np.array([(dx, dy) for dy in range(-4, 5, 2) for dx in range(-4, 5, 2)], np.float32)
HEX_ANGLES = tuple(range(0, 60, 5))
ROUND_IOU, HEX_IOU = 0.95, 0.85                          # self-overlap at 30 deg / 60 deg
TEXTURE_MIN = 0.5                                        # hex: interior/ring median below this -> LOW_TEXTURE
SLACK = 0.9                                              # present threshold = 0.9 x present minimum

TC1, TC2 = DATASET, os.path.join(DATASET, "TestCase2")
IMAGES = [("tc1_bg", TC1, "BG_00.png"), ("tc1_ti", TC1, "BG_00_TestImage.png"),
          ("tc1_ti2", TC1, "BG_00_TestImage2.png"), ("tc1_ti3", TC1, "BG_00_TestImage3.png"),
          ("tc2_bg", TC2, "BG_00.png")]


# --------------------------------------------------------------------------- evidence

def gradients(gray_f32):
    """Blurred Sobel gradient of the image, its magnitude, and the contrast-scaled floor."""
    b = cv2.GaussianBlur(gray_f32, (0, 0), IMG_SIGMA)
    gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return dict(gx=gx, gy=gy, mag=mag, floor=FLOOR_FRAC * float(np.median(mag)))


def outline_normals(blob):
    """Outline pixels (r, c in blob coords) and outward unit normals from the blurred mask."""
    r, c = outline_of(blob)
    m = cv2.GaussianBlur(np.pad(blob.astype(np.float32), PAD), (0, 0), MASK_SIGMA)
    mx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3)[r + PAD, c + PAD]
    my = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3)[r + PAD, c + PAD]
    norm = np.sqrt(mx * mx + my * my)
    assert (norm > 0).all(), "zero mask gradient at an outline pixel"
    return r, c, -mx / norm, -my / norm


def ring_median(g, blob, offset, omap=None, sid=None):
    """Median |g| in the ring 10-30 px outside the blob, minus pixels within 3 px of other outlines."""
    ox, oy = offset
    H, W = g["mag"].shape
    h, w = blob.shape
    m = RING_OUT + 2
    x0, y0, x1, y1 = max(0, ox - m), max(0, oy - m), min(W, ox + w + m), min(H, oy + h + m)
    win = np.zeros((y1 - y0, x1 - x0), np.uint8)
    win[oy - y0:oy - y0 + h, ox - x0:ox - x0 + w] = blob
    d = cv2.distanceTransform(1 - win, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = (d > RING_IN) & (d <= RING_OUT)
    if omap is not None:
        ow = omap[y0:y1, x0:x1]
        other = ((ow != 0) & (ow != sid)).astype(np.uint8)
        if other.any():
            ring &= ~(cv2.distanceTransform(1 - other, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= EXCL_PX)
    n = int(ring.sum())
    return (float(np.median(g["mag"][y0:y1, x0:x1][ring])) if n else 0.0), n


def interior_median(g, blob, offset):
    """Median |g| inside the blob after a 3-px erosion (whole blob if erosion empties it)."""
    er = cv2.erode(np.pad(blob.astype(np.uint8), 1), np.ones((3, 3), np.uint8), iterations=INTERIOR_ERODE,
                   borderType=cv2.BORDER_CONSTANT, borderValue=0)[1:-1, 1:-1].astype(bool)
    ys, xs = np.nonzero(er if er.any() else blob)
    return float(np.median(g["mag"][ys + offset[1], xs + offset[0]]))


def shape_class(blob):
    """'round' if the blob looks the same rotated 30 deg, 'hex' if rotated 60 deg, else 'other'."""
    ys, xs = np.nonzero(blob)
    pad = int(np.ceil(np.hypot(*blob.shape) / 2)) + 2
    P = np.pad(blob.astype(np.uint8), pad)
    centre = (float(xs.mean() + pad), float(ys.mean() + pad))

    def iou(angle):
        M = cv2.getRotationMatrix2D(centre, angle, 1.0)
        R = cv2.warpAffine(P, M, (P.shape[1], P.shape[0]), flags=cv2.INTER_NEAREST)
        return float((P & R).sum() / (P | R).sum())

    i30, i60 = iou(30), iou(60)
    cls = "round" if i30 >= ROUND_IOU else "hex" if i60 >= HEX_IOU else "other"
    return cls, i30, i60


def pose_search(g, blob, offset, denom, angles, corners, shifts=SHIFTS):
    """Best median ratio over shifts x angles. Returns best pose, its corner score, and the nominal score."""
    zero_shift = int(np.nonzero((shifts == 0).all(axis=1))[0][0])
    ox, oy = offset
    r, c, nx, ny = outline_normals(blob)
    px, py = (c + ox).astype(np.float32), (r + oy).astype(np.float32)
    br, bc = np.nonzero(blob)
    cx, cy = float(bc.mean() + ox), float(br.mean() + oy)
    corner_sel = None
    if corners:
        dist = np.hypot(px - cx, py - cy)
        corner_sel = dist >= np.quantile(dist, 1 - CORNER_FRAC)

    best, nominal = None, None
    for a in angles:
        th = np.deg2rad(a)
        cs, sn = np.float32(np.cos(th)), np.float32(np.sin(th))
        rx, ry = cx + cs * (px - cx) - sn * (py - cy), cy + sn * (px - cx) + cs * (py - cy)
        rnx, rny = cs * nx - sn * ny, sn * nx + cs * ny
        X = rx[None, :] + shifts[:, 0:1]                  # (n_shifts, n_outline)
        Y = ry[None, :] + shifts[:, 1:2]
        prof = np.zeros(X.shape, np.float32)
        for t in T_RANGE:
            mx, my = (X + t * rnx).astype(np.float32), (Y + t * rny).astype(np.float32)
            sx = cv2.remap(g["gx"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            sy = cv2.remap(g["gy"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            prof = np.maximum(prof, np.abs(sx * rnx + sy * rny))
        ratio = prof / denom
        med = np.median(ratio, axis=1)
        if a == 0:
            nominal = float(med[zero_shift])
        k = int(np.argmax(med))
        if best is None or med[k] > best["score"]:
            best = dict(score=float(med[k]), angle=a, dx=int(shifts[k, 0]), dy=int(shifts[k, 1]),
                        corner=float(np.median(ratio[k, corner_sel])) if corners else None)
    best["nominal"] = nominal
    return best


def analyse(g, comp, omap, cls, hex_shifts=HEX_SHIFTS):
    blob, offset, sid = comp["blob_mask"], comp["offset"], comp["id"]
    ring_med, ring_px = ring_median(g, blob, offset, omap, sid)
    interior = interior_median(g, blob, offset)
    res = dict(id=sid, name=comp["name"], cls=cls, ring_med=ring_med, ring_px=ring_px, interior=interior,
               texture=interior / ring_med if ring_med > 0 else None, floor=g["floor"])
    if ring_px < RING_MIN_PX:
        res.update(score=None, corner=None, nominal=None, angle=None, dx=None, dy=None)
        return res
    denom = max(ring_med, g["floor"])
    if cls == "hex":
        res.update(pose_search(g, blob, offset, denom, HEX_ANGLES, True, hex_shifts))
    else:
        res.update(pose_search(g, blob, offset, denom, (0,), False))
    return res


def outline_map(components, shape):
    om = np.zeros(shape, np.int32)
    for comp in components:
        if comp["checkable"]:
            r, c = outline_of(comp["blob_mask"])
            om[r + comp["offset"][1], c + comp["offset"][0]] = comp["id"]
    return om


# --------------------------------------------------------------------------- decisions

def decide(res, th):
    """th = this setup's thresholds: {cls: {present_thr[, missing_max]}}."""
    if res["interior"] < FLAT_FRAC * res["floor"]:
        return "MISSING", "FLAT_INTERIOR"
    if res["score"] is None:
        return "UNCERTAIN", "RING_TOO_SMALL"
    if res["cls"] == "hex" and res["texture"] is not None and res["texture"] < TEXTURE_MIN:
        return "UNCERTAIN", "LOW_TEXTURE"
    t = th[res["cls"]]
    if res["cls"] == "hex" and "missing_max" in t:
        s, pm, mm = res["corner"], t["present_thr"], t["missing_max"]
        if mm < pm:                       # separated: the gap is UNCERTAIN
            if s >= pm:
                return "PRESENT", "CORNER_HIGH"
            return ("MISSING", "CORNER_LOW") if s <= mm else ("UNCERTAIN", "CORNER_IN_GAP")
        if s > mm:                        # overlapping: the overlap is UNCERTAIN
            return "PRESENT", "CORNER_HIGH"
        return ("MISSING", "CORNER_LOW") if s < pm else ("UNCERTAIN", "CORNER_IN_OVERLAP")
    s = res["corner"] if res["cls"] == "hex" else res["score"]   # no missing examples: PRESENT or UNCERTAIN
    return ("PRESENT", "SCORE_HIGH") if s >= t["present_thr"] else ("UNCERTAIN", "BELOW_T_HI")


def targets(key, ids):
    """Allowed statuses per checkable ID (CLAUDE.md 'Validation targets'), plus notes."""
    allowed = {i: {"PRESENT"} for i in ids}              # false-alarm rule
    explicit = {"tc1_ti": {24: {"MISSING"}, 10: {"MISSING"}},
                "tc1_ti2": {24: {"PRESENT"}, 10: {"PRESENT", "UNCERTAIN"}},
                "tc1_ti3": {25: {"UNCERTAIN"}, 7: {"PRESENT"}},
                "tc2_bg": {30: {"MISSING"}, 31: {"MISSING"}, 28: {"PRESENT"}, 29: {"PRESENT"}}}
    allowed.update(explicit.get(key, {}))
    notes = {}
    if key.startswith("tc1"):
        notes[27] = "pending visual check"
    else:
        notes.update({15: "pending visual check", 19: "pending visual check"})
    if key == "tc1_ti2":
        notes[10] = "ALTERED_APPEARANCE flag not implemented"
    return allowed, notes


# --------------------------------------------------------------------------- sanity checks

def sanity_checks():
    disk = np.zeros((81, 81), np.uint8)
    cv2.circle(disk, (40, 40), 30, 1, -1)
    r, c, nx, ny = outline_normals(disk.astype(bool))
    rad = np.stack([c - 40.0, r - 40.0])
    rad /= np.linalg.norm(rad, axis=0)
    assert (rad[0] * nx + rad[1] * ny).min() > 0.95, "disk normals not radial"

    rng = np.random.default_rng(0)
    img = (50 + rng.normal(0, 5, (200, 200))).astype(np.float32)
    img[60:140, 60:140] += 50
    g = gradients(img)
    sq = np.ones((80, 80), bool)
    real = pose_search(g, sq, (60, 60), max(ring_median(g, sq, (60, 60))[0], g["floor"]), (0,), False)["nominal"]
    off = pose_search(g, sq, (80, 80), max(ring_median(g, sq, (80, 80))[0], g["floor"]), (0,), False)["nominal"]
    assert real > 3 * off, f"synthetic square: real {real:.2f} vs shifted {off:.2f}"

    cls = {n: shape_class(m)[0] for n, m in (("disk", disk.astype(bool)), ("square", sq))}
    assert cls == {"disk": "round", "square": "other"}, cls
    print(f"sanity checks passed (disk normals radial; square real {real:.2f} vs shifted {off:.2f}; "
          f"classes {cls})")


# --------------------------------------------------------------------------- main

def fmt(v, spec):
    return format(v, spec) if v is not None else "-".rjust(int(spec.split(".")[0].lstrip(">")) if spec[0] == ">" else 1)


def run():
    """Full pipeline with the printed report. Returns {key: dict(name, tc, results, decisions, counts,
    n_nc, th)}; decisions = {id: (status, reason)}, th = that setup's thresholds per class."""
    t_start = time.perf_counter()
    sanity_checks()

    tcs, grads = {}, {}
    for key, case_dir, name in IMAGES:
        tcs[key] = load_test_case(case_dir, name)
        grads[key] = gradients(cv2.cvtColor(tcs[key]["real"], cv2.COLOR_BGR2GRAY).astype(np.float32))

    # shape classes and outline maps: once per test case (the mask is the same for all its images)
    classes, omaps = {}, {}
    for case in ("tc1", "tc2"):
        comps = tcs[f"{case}_bg"]["components"]
        omaps[case] = outline_map(comps, tcs[f"{case}_bg"]["labels"].shape)
        print(f"\n{case} shape classes (IoU at 30 / 60 deg):")
        for comp in comps:
            if comp["checkable"]:
                cls, i30, i60 = shape_class(comp["blob_mask"])
                classes[(case, comp["id"])] = cls
                print(f"   ID {comp['id']:>2} {comp['name'][:30]:30} {cls:6} {i30:.3f} / {i60:.3f}")

    # evidence for every checkable component in every image
    results, t_img = {}, {}
    for key, _, _ in IMAGES:
        t0 = time.perf_counter()
        case = key[:3]
        results[key] = {c["id"]: analyse(grads[key], c, omaps[case], classes[(case, c["id"])])
                        for c in tcs[key]["components"] if c["checkable"]}
        t_img[key] = time.perf_counter() - t0

    # contrast invariance: halving TC1 BG_00 must not change any score
    half = gradients(cv2.cvtColor(tcs["tc1_bg"]["real"], cv2.COLOR_BGR2GRAY).astype(np.float32) * 0.5)
    for c in tcs["tc1_bg"]["components"]:
        if c["checkable"]:
            a, b = results["tc1_bg"][c["id"]], analyse(half, c, omaps["tc1"], classes[("tc1", c["id"])])
            for k in ("score", "nominal", "corner", "interior", "ring_med"):
                if a[k] is not None:
                    scale = 0.5 if k in ("interior", "ring_med") else 1.0
                    assert abs(a[k] * scale - b[k]) <= 1e-4 * max(1.0, abs(a[k])), f"contrast ID {c['id']} {k}"
    print("\ncontrast check passed: TC1 BG_00 scores unchanged when the image is halved")

    # per-setup calibration from each test case's labelled images (FLAT_INTERIOR components excluded)
    def flat(r):
        return r["interior"] < FLAT_FRAC * r["floor"]
    calib = {"tc1": ([("tc1_bg", i) for i in results["tc1_bg"]], [("tc1_ti", 24), ("tc1_ti", 10)]),
             "tc2": ([("tc2_bg", i) for i in results["tc2_bg"] if i not in (30, 31)], [("tc2_bg", 30), ("tc2_bg", 31)])}
    print(f"\nper-setup calibration (FLAT_INTERIOR excluded; present threshold = {SLACK} x present min):")
    th = {}
    for case, (present, missing) in calib.items():
        th[case] = {}
        for cls in ("hex", "round", "other"):
            field = "corner" if cls == "hex" else "score"
            pv = {f"{k}:{i}": results[k][i][field] for k, i in present
                  if results[k][i]["cls"] == cls and not flat(results[k][i]) and results[k][i][field] is not None}
            mv = {f"{k}:{i}": results[k][i][field] for k, i in missing
                  if results[k][i]["cls"] == cls and not flat(results[k][i]) and results[k][i][field] is not None}
            if not pv:
                continue
            pmin = min(pv, key=pv.get)
            th[case][cls] = dict(present_thr=SLACK * pv[pmin])
            line = (f"   {case} {cls:5} ({field}): present n={len(pv)} min {pv[pmin]:.3f} ({pmin}) "
                    f"median {statistics.median(pv.values()):.3f} -> threshold {SLACK * pv[pmin]:.3f}")
            if mv:
                mmax = max(mv, key=mv.get)
                th[case][cls]["missing_max"] = mv[mmax]
                gap = SLACK * pv[pmin] - mv[mmax]
                line += f" | missing n={len(mv)} max {mv[mmax]:.3f} ({mmax}) | gap {gap:+.3f} -> " + \
                        ("separated, gap = UNCERTAIN" if gap > 0 else "overlap = UNCERTAIN")
            else:
                line += " | no missing calibration examples -> PRESENT if >= threshold, else UNCERTAIN"
            print(line)
    print(f"   FLAT_INTERIOR rule: interior median |g| < {FLAT_FRAC} x floor (MISSING)")
    print(f"   LOW_TEXTURE rule (hex only): interior / ring median < {TEXTURE_MIN} (UNCERTAIN)")

    # decisions, tables, target comparison
    mismatches, notes_all, summary, out = [], [], [], {}
    for key, _, name in IMAGES:
        counts = {"PRESENT": 0, "MISSING": 0, "UNCERTAIN": 0}
        decisions = {}
        allowed, notes = targets(key, list(results[key]))
        floor = grads[key]["floor"]
        n_nc = sum(not c["checkable"] for c in tcs[key]["components"])
        print(f"\n===== {key} ({name})  floor {floor:.3f}  flat-limit {FLAT_FRAC * floor:.3f}  "
              f"NOT_CHECKABLE: {n_nc}  time {t_img[key]:.1f}s")
        print(f"   {'ID':>3} {'class':5} {'status':9} {'reason':17} {'score':>6} {'nomin':>6} {'corner':>6} "
              f"{'ang':>3} {'dx':>3} {'dy':>3} {'ring':>6} {'inter':>6} {'tex':>6}  target")
        for sid, r in results[key].items():
            status, reason = decide(r, th[key[:3]])
            counts[status] += 1
            decisions[sid] = (status, reason)
            ok = status in allowed[sid]
            tgt = "/".join(sorted(allowed[sid]))
            note = f"  [{notes[sid]}]" if sid in notes else ""
            print(f"   {sid:>3} {r['cls']:5} {status:9} {reason:17} {fmt(r['score'], '>6.3f')} "
                  f"{fmt(r['nominal'], '>6.3f')} {fmt(r['corner'], '>6.3f')} {fmt(r['angle'], '>3')} "
                  f"{fmt(r['dx'], '>3')} {fmt(r['dy'], '>3')} {r['ring_med']:>6.3f} {r['interior']:>6.3f} "
                  f"{fmt(r['texture'], '>6.3f')}  {tgt}{'' if ok else '  <-- MISMATCH'}{note}")
            if not ok:
                mismatches.append(f"{key} ID {sid}: expected {tgt}, got {status} ({reason}){note}")
            if sid in notes:
                notes_all.append(f"{key} ID {sid}: {notes[sid]}")
        summary.append(f"   {key:8} PRESENT {counts['PRESENT']:>2}  MISSING {counts['MISSING']:>2}  "
                       f"UNCERTAIN {counts['UNCERTAIN']:>2}  NOT_CHECKABLE {n_nc:>2}")
        out[key] = dict(name=name, tc=tcs[key], results=results[key], decisions=decisions,
                        counts=dict(counts, NOT_CHECKABLE=n_nc), n_nc=n_nc, th=th[key[:3]])

    print("\nSUMMARY:")
    print("\n".join(summary))
    print(f"\nMISMATCHES: {len(mismatches)}")
    for m in mismatches:
        print(f"   {m}")
    print("NOTES:")
    for n in notes_all:
        print(f"   {n}")
    print(f"\ntotal run time {time.perf_counter() - t_start:.1f}s")
    return out


if __name__ == "__main__":
    run()
