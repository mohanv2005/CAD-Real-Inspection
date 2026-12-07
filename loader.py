"""Load and validate one test case: real image, CAD render, component mask, JSON mapping.

Returns the list of components, each marked checkable or NOT_CHECKABLE (with a reason).
It does not decide presence/absence. The dataset is only read.

Run:  .venv\\Scripts\\python.exe loader.py
"""
import os
import json

import numpy as np
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(ROOT, "dataset")
CAD_NAME, MASK_NAME, JSON_NAME = "FG_00.png", "Mask_00_00.bmp", "0000.json"
MIN_THICKNESS = 3.0  # px; max distance-transform value of the largest blob (pixel-scale dependent)


# --------------------------------------------------------------------------- helpers

def warn(warnings, msg):
    """Print a warning and record it so callers (and the checks) can inspect it."""
    print(f"   WARNING: {msg}")
    warnings.append(msg)


def load_mapping(json_path, mask_filename, warnings):
    """Read {StencilValue: Name} from the JSON's single top-level key, whatever it is called."""
    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)
    if len(data) != 1:
        raise ValueError(f"{json_path}: expected 1 top-level key, found {list(data)}")
    key = next(iter(data))
    if key != mask_filename:
        warn(warnings, f"JSON key {key!r} does not match mask filename {mask_filename!r}")
    mapping = {}
    for entry in data[key]:
        sid = entry["StencilValue"]
        if not isinstance(sid, int) or not 1 <= sid <= 255:
            raise ValueError(f"{json_path}: invalid StencilValue {sid!r}")
        if sid in mapping:
            raise ValueError(f"{json_path}: duplicate StencilValue {sid}")
        mapping[sid] = entry["Name"]
    return mapping


def load_label_mask(path):
    """Component-ID image. Verified encoding: 3-channel uint8 decode, B=G=0, ID in channel 2 (R)."""
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise ValueError(f"{path}: could not be read")
    if m.dtype != np.uint8 or m.ndim != 3 or m.shape[2] != 3:
        raise ValueError(f"{path}: expected 3-channel uint8, got shape {m.shape} dtype {m.dtype}")
    if m[..., 0].any() or m[..., 1].any():
        raise ValueError(f"{path}: B/G channels are not all zero; verified mask encoding does not hold")
    return m[..., 2].copy()


def load_image(path):
    """Return (BGR uint8 image, number of pixels with alpha < 255). Alpha is dropped."""
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise ValueError(f"{path}: could not be read")
    if a.dtype != np.uint8:
        raise ValueError(f"{path}: expected uint8, got {a.dtype}")
    if a.ndim == 2:
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR), 0
    if a.shape[2] == 3:
        return a, 0
    if a.shape[2] == 4:
        return a[..., :3].copy(), int((a[..., 3] < 255).sum())
    raise ValueError(f"{path}: unsupported channel count {a.shape[2]}")


# --------------------------------------------------------------------------- components

def extract_components(labels, mapping, warnings, min_thickness=MIN_THICKNESS):
    """One dict per JSON ID. Checkable = largest blob's max distance-transform >= min_thickness.

    Stray blobs (everything except the largest blob of an ID) are dropped, not merged.
    """
    present = set(np.unique(labels).tolist()) - {0}
    for sid in sorted(present - set(mapping)):
        warn(warnings, f"mask ID {sid} is not in the JSON; skipped")

    components = []
    for sid in sorted(mapping):
        comp = dict(id=sid, name=mapping[sid], checkable=False, reason=None, thickness=0.0, area=0,
                    n_stray=0, stray_area=0, bbox=None, blob_mask=None, offset=None)
        components.append(comp)
        if sid not in present:
            comp["reason"] = "ABSENT_FROM_MASK"
            continue

        # crop to this ID's extent, with a 1-px zero border so the image edge counts as background
        sel = labels == sid
        rows, cols = np.nonzero(sel.any(axis=1))[0], np.nonzero(sel.any(axis=0))[0]
        y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        crop = np.zeros((y1 - y0 + 2, x1 - x0 + 2), np.uint8)
        crop[1:-1, 1:-1] = sel[y0:y1, x0:x1]

        n, cc, stats, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        main = 1 + int(np.argmax(areas))
        blob = (cc == main).astype(np.uint8)
        thickness = float(cv2.distanceTransform(blob, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).max())

        bx, by, bw, bh, barea = stats[main]
        ox, oy = int(x0 + bx - 1), int(y0 + by - 1)          # crop coords -> image coords (undo border)
        comp.update(thickness=round(thickness, 2), area=int(barea),
                    n_stray=int(n - 2), stray_area=int(areas.sum() - barea),
                    bbox=(ox, oy, int(bw), int(bh)),
                    blob_mask=blob[by:by + bh, bx:bx + bw].astype(bool), offset=(ox, oy))
        if thickness >= min_thickness:
            comp["checkable"] = True
        else:
            comp["reason"] = "TOO_THIN"
    return components


# --------------------------------------------------------------------------- test case

def load_test_case(case_dir, real_name):
    """Load real image + CAD render + mask + JSON from case_dir and extract components."""
    warnings = []
    real, real_alpha = load_image(os.path.join(case_dir, real_name))
    cad, cad_alpha = load_image(os.path.join(case_dir, CAD_NAME))
    labels = load_label_mask(os.path.join(case_dir, MASK_NAME))
    shapes = {real_name: real.shape[:2], CAD_NAME: cad.shape[:2], MASK_NAME: labels.shape}
    if len(set(shapes.values())) != 1:
        raise ValueError(f"{case_dir}: image sizes differ (no registration in this step): {shapes}")
    if real_alpha:
        warn(warnings, f"{real_name}: {real_alpha} px with alpha < 255 (alpha dropped)")
    if cad_alpha:
        warn(warnings, f"{CAD_NAME}: {cad_alpha} px with alpha < 255 (alpha dropped)")
    mapping = load_mapping(os.path.join(case_dir, JSON_NAME), MASK_NAME, warnings)
    components = extract_components(labels, mapping, warnings)
    return dict(case_dir=case_dir, real_name=real_name, real=real, cad=cad, labels=labels,
                mapping=mapping, components=components, warnings=warnings,
                real_alpha=real_alpha, cad_alpha=cad_alpha)


def print_summary(tc):
    h, w = tc["labels"].shape
    comps = tc["components"]
    n_chk = sum(c["checkable"] for c in comps)
    print(f"   size {w}x{h}; components: {len(comps)} in JSON, {n_chk} checkable, "
          f"{len(comps) - n_chk} NOT_CHECKABLE")
    print(f"   {'ID':>3}  {'name':30}  {'status':28}  {'thick':>7}  {'area':>8}  {'strays':>6}  {'stray_px':>8}")
    for c in comps:
        status = "checkable" if c["checkable"] else f"NOT_CHECKABLE ({c['reason']})"
        print(f"   {c['id']:>3}  {c['name'][:30]:30}  {status:28}  {c['thickness']:>7.2f}  "
              f"{c['area']:>8}  {c['n_stray']:>6}  {c['stray_area']:>8}")


# --------------------------------------------------------------------------- checks

if __name__ == "__main__":
    TC1, TC2 = DATASET, os.path.join(DATASET, "TestCase2")
    EXPECTED = {  # from CLAUDE.md "Validation targets" / confirmed stray-pixel analysis
        TC1: dict(checkable={2, 6, 7, 8, 9, 10, 16, 22, 23, 24, 25, 26, 27, 32},
                  absent={29, 30, 31}, key_warning=False),
        TC2: dict(checkable={2, 15, 19, 28, 29, 30, 31, 32},
                  absent={1, 3, 6, 10, 12, 13, 18, 20, 26, 27}, key_warning=True),
    }
    RUNS = [(TC1, "BG_00.png", 0), (TC1, "BG_00_TestImage.png", 0), (TC1, "BG_00_TestImage2.png", 304),
            (TC1, "BG_00_TestImage3.png", 0), (TC2, "BG_00.png", 0)]

    for case_dir, real_name, alpha_expected in RUNS:
        tag = f"{os.path.relpath(case_dir, ROOT)} / {real_name}"
        print(f"===== {tag}")
        tc = load_test_case(case_dir, real_name)
        print_summary(tc)
        exp, comps = EXPECTED[case_dir], tc["components"]

        ids = [c["id"] for c in comps]
        assert sorted(ids) == sorted(tc["mapping"]) and len(ids) == len(set(ids)), \
            f"{tag}: every JSON ID must appear exactly once"
        got_chk = {c["id"] for c in comps if c["checkable"]}
        assert got_chk == exp["checkable"], f"{tag}: checkable expected {sorted(exp['checkable'])}, got {sorted(got_chk)}"
        got_absent = {c["id"] for c in comps if c["reason"] == "ABSENT_FROM_MASK"}
        assert got_absent == exp["absent"], f"{tag}: ABSENT_FROM_MASK expected {sorted(exp['absent'])}, got {sorted(got_absent)}"
        thin_expected = set(ids) - exp["checkable"] - exp["absent"]
        got_thin = {c["id"] for c in comps if c["reason"] == "TOO_THIN"}
        assert got_thin == thin_expected, f"{tag}: TOO_THIN expected {sorted(thin_expected)}, got {sorted(got_thin)}"
        assert tc["real_alpha"] == alpha_expected, f"{tag}: alpha<255 px expected {alpha_expected}, got {tc['real_alpha']}"
        assert tc["cad_alpha"] == 0, f"{tag}: CAD alpha<255 px expected 0, got {tc['cad_alpha']}"
        key_warned = any("JSON key" in w for w in tc["warnings"])
        assert key_warned == exp["key_warning"], f"{tag}: JSON-key warning expected {exp['key_warning']}, got {key_warned}"

        if case_dir == TC2:  # bolt mapping: 30 TL, 31 TR, 28 BL, 29 BR
            centre = {c["id"]: (c["bbox"][0] + c["bbox"][2] / 2, c["bbox"][1] + c["bbox"][3] / 2)
                      for c in comps if c["id"] in (28, 29, 30, 31)}
            assert centre[30][0] < centre[31][0], f"{tag}: 30 should be left of 31"
            assert centre[28][0] < centre[29][0], f"{tag}: 28 should be left of 29"
            assert min(centre[28][1], centre[29][1]) > max(centre[30][1], centre[31][1]), \
                f"{tag}: 28 and 29 should be below 30 and 31"
        print(f"   checks passed for {tag}")

    print("ALL CHECKS PASSED")
