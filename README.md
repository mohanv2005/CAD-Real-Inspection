# CAD vs Real Image Component Inspection

Checks, for every component in a CAD model, whether it is present in a real photo of the assembled
part. For each test case the input is a CAD render, a component-ID mask and a JSON name map, plus one or
more real photos taken from the same viewpoint. Every component is reported as PRESENT, MISSING,
UNCERTAIN or NOT_CHECKABLE, and the results are drawn on both the real photo and the CAD render. Classical
computer vision only (OpenCV + numpy), no machine learning.

Submission document: [docs/submission.pdf](docs/submission.pdf) ·
Problem Statement 2 architecture: [docs/PS2_architecture.md](docs/PS2_architecture.md)

## Results

| Image | P | M | U | NC | Key findings |
|---|---|---|---|---|---|
| TC1 BG_00 | 14 | 0 | 0 | 18 | All parts present (reference image) |
| TC1 TestImage | 12 | 2 | 0 | 18 | IDs 24 (bolt) and 10 (washer) MISSING: painted out |
| TC1 TestImage2 | 13 | 0 | 1 | 18 | ID 24 (rotated, blurred bolt) PRESENT; ID 10 (washer) UNCERTAIN: weak outline |
| TC1 TestImage3 | 13 | 0 | 1 | 18 | ID 25 UNCERTAIN: bolt scribbled over |
| TC2 BG_00 | 6 | 2 | 0 | 24 | IDs 30, 31 (top bolts) MISSING: empty holes; 28, 29 PRESENT |

P = PRESENT, M = MISSING, U = UNCERTAIN, NC = NOT_CHECKABLE (hidden or sliver-only in the CAD view).
Per-component results: [docs/results.csv](docs/results.csv).

![TC2: top bolts 30 and 31 missing (red), all other parts present (green)](docs/tc2_bg.jpg)

*TC2 BG_00: real photo (left) and CAD render (right, brightened for display). The empty holes of bolts
30 and 31 are reported MISSING; every other checkable part is PRESENT.*

## How it works

- **Checkable rule.** A component is checked only if its largest region in the mask is at least 3 px
  thick. IDs that appear only as 1-px render slivers, or not at all, are NOT_CHECKABLE.
- **Direction-aware edge score.** The component's mask outline is laid over the real photo. At each
  outline pixel the image gradient is measured along the outline normal (best of ±4 px), and divided by
  the median gradient in a ring 10–30 px around the part. The score is the median over the outline, so it
  is independent of overall lighting contrast (a busy background around a part can still lower its score).
- **Pose search.** The outline is shifted by up to ±8 px to absorb small CAD-to-photo misalignment. Hex
  bolts are searched over ±4 px and 0–55° rotation (their angle about their own axis is arbitrary), and
  are scored on their corners.
- **Per-setup calibration.** Each test case (camera and lighting) has its own thresholds, set to 0.9 ×
  the weakest score in its known-good reference image; TC2's missing threshold comes from its empty bolt
  holes.
- **Flat-interior rule.** A region with almost no image structure inside it (median gradient below 0.1 ×
  the image's typical level) is MISSING: the part has been removed or painted over.
- **Low-texture rule.** A hex bolt whose surface is much smoother than its surroundings (interior / ring
  gradient below 0.5) is UNCERTAIN: it is probably covered or occluded.

## How to run

Requires Python 3.11.

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Place the dataset in `dataset/` (not included in this repository: it is owned by VizExperts):

```
dataset/                 BG_00.png, BG_00_TestImage*.png, FG_00.png, Mask_00_00.bmp, 0000.json
dataset/TestCase2/       BG_00.png, FG_00.png, Mask_00_00.bmp, 0000.json
```

Then run, in this order:

1. `python detect.py`: runs sanity checks, prints the per-setup thresholds and a per-image table
   (status, reason and scores for every component), a summary per image, and any mismatches against the
   expected results. Writes no files.
2. `python visualize.py`: runs `detect.py`'s pipeline, then writes one composite per image to
   `outputs/vis/` (full-resolution PNG and a 1600-px JPEG), `outputs/results.csv`, and the tracked copies
   `docs/results.csv` and `docs/tc2_bg.jpg`. Prints each JPEG's size.
3. `python build_pdf.py`: builds `outputs/submission.pdf` from the JPEGs, `docs/results.csv` and
   `docs/PS2_architecture.md`, checks that it is under 1 MB, and copies it to `docs/submission.pdf`.
   Prints the page count and size.

`build_pdf.py` needs Windows, because it embeds Arial and Consolas from `C:\Windows\Fonts`.
`detect.py` and `visualize.py` run on any platform.

## Repository layout

```
loader.py                  loads a test case: images, mask IDs, JSON names; checkable-component rule
evidence.py                early edge-support (Canny) experiment; detect.py reuses its outline_of()
detect.py                  evidence scores, per-setup calibration, PRESENT/MISSING/UNCERTAIN decisions
visualize.py               composites (real + CAD) and results.csv
build_pdf.py               submission PDF (< 1 MB)
requirements.txt           pinned dependencies
docs/PS2_architecture.md   Problem Statement 2: position, orientation and dimension check (design)
docs/results.csv           per-component results for all 5 images
docs/tc2_bg.jpg            example composite (TC2)
docs/submission.pdf        submission document
```

## Limitations

- Thresholds are calibrated on the same images they are scored on, and the rule limits were chosen from
  one to four examples each; the results are not an accuracy estimate on unseen data.
- TC1's defects are digital edits; only TC2 contains physically missing parts.
- The check runs CAD → real only: extra parts that are not in the CAD model are not detected.
- Thresholds are in pixels and assume similar resolution and near-alignment of CAD and photo.
- One view: parts hidden or sliver-thin in the CAD view cannot be judged.

Full list in [docs/submission.pdf](docs/submission.pdf); how this would extend to position, orientation
and dimension checks in [docs/PS2_architecture.md](docs/PS2_architecture.md).
