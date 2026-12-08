# Problem Statement 2: Position and Dimension Verification (High-Level Architecture)

**Goal:** for every part that Problem Statement 1 reports as PRESENT, check whether it is at the correct
location, in the correct orientation and of the correct size compared with the CAD model, within an
engineering tolerance.

## Pipeline

```
┌──────────────────────────────────────────────────────────────────┐
│ 0. Station calibration (once per setup)                          │
│    camera intrinsics, fixed lighting/fixture,                    │
│    golden-sample image -> evidence thresholds (as PS1)           │
└─────────────────────────────────┬────────────────────────────────┘
                                  ▼
┌─────────────────────────────────┴────────────────────────────────┐
│ 1. Inputs: CAD model (3D geometry, nominal poses,                │
│    dimensions, tolerances) + real image(s)                       │
└─────────────────────────────────┬────────────────────────────────┘
                                  ▼
┌─────────────────────────────────┴────────────────────────────────┐
│ 2. Global CAD-to-image registration (camera pose)                │
│    PnP on fiducials/CAD features, refined by edge alignment;     │
│    homography for planar faces. Gate: reprojection error         │
└─────────────────────────────────┬────────────────────────────────┘
                                  ▼
┌─────────────────────────────────┴────────────────────────────────┐
│ 3. Presence check (Problem Statement 1)                          │
│    PRESENT / MISSING / UNCERTAIN / NOT_CHECKABLE                 │
└─────────────────────────────────┬────────────────────────────────┘
                                  ▼
┌─────────────────────────────────┴────────────────────────────────┐
│ 4. Per-part localisation and fitting (PRESENT parts only)        │
│    local search (shift, rotation, scale) around the CAD pose;    │
│    sub-pixel circle fits (washers, holes), line fits (hex flats) │
└─────────────────────────────────┬────────────────────────────────┘
                                  ▼
┌─────────────────────────────────┴────────────────────────────────┐
│ 5. Measurement in mm + tolerance check                           │
│    position, orientation, size -> OK / OUT_OF_POSITION /         │
│    WRONG_SIZE / WRONG_ORIENTATION / NOT_MEASURABLE               │
└─────────────────────────────────┬────────────────────────────────┘
                                  ▼
┌─────────────────────────────────┴────────────────────────────────┐
│ 6. Report: per-part table + overlay with displacement arrows     │
└──────────────────────────────────────────────────────────────────┘
```

## Stages

**0. Station calibration (once per setup).** Calibrate the camera (intrinsics, lens distortion) with a
checkerboard, and fix the lighting and part fixture. Record a known-good "golden" assembly to set the
evidence thresholds. Problem Statement 1 already uses this per-setup calibration, because the two test
cases score on different scales.

**1. Inputs.** Use the CAD model itself, not only a rendered image: 3D geometry, each part's nominal pose,
its nominal dimensions and its tolerances (from the drawing / GD&T).

**2. Registration.** Estimate the camera pose relative to the CAD model with PnP from 2D–3D correspondences
(fiducial markers on the fixture, or distinctive CAD features such as box corners). Refine it by aligning
projected CAD edges with image edges. For a single planar face, a homography is enough. Reject the image if
the reprojection error is above a limit.

**3. Presence.** Run Problem Statement 1. Only PRESENT parts are measured; MISSING parts are already
defects, and UNCERTAIN parts are sent for manual review.

**4. Localisation.** Search locally around each part's projected CAD pose for the best fit. Problem
Statement 1 already does this: it reports each part's best shift (dx, dy) and, for hex parts, its rotation.
Refine with sub-pixel fitting: circles for washers and holes (Hough / least squares), lines for hex flats
and plate edges.

**5. Measurement and tolerances.**
- Position error: E_p = ‖p_measured − p_CAD‖, converted from pixels to mm using the registered face plane
  (mm per pixel from the homography / camera model).
- Orientation error: angle between the measured and CAD orientation, taken modulo the part's symmetry.
  A hex bolt's rotation about its own axis is ignored (it is arbitrary after tightening); for asymmetric
  parts (brackets, plates) orientation is checked.
- Dimension error: E_d = |D_measured − D_CAD| for fitted diameters, widths and lengths; this also catches a
  wrong part (e.g. an M8 bolt where an M10 is specified).
- Each error is compared with that part's tolerance. If the measurement uncertainty is not well below the
  tolerance (rule of thumb: under 1/10, as in gauge R&R studies), the result is NOT_MEASURABLE rather than
  OK.

**6. Report.** A per-part table (ID, name, status, E_p, orientation error, E_d, tolerance, uncertainty) and
an overlay showing the fitted outline against the CAD outline, with displacement arrows.

## Limitations and what they would need

- **Depth is not visible in one 2D photo.** A bolt that is not fully tightened or a part that is not seated
  differs mainly in height. Detecting this needs stereo cameras, structured light, a depth sensor or
  several calibrated views.
- **Perspective.** Measurements are only reliable on faces whose plane is known from registration; parts
  seen edge-on (e.g. the side bolts) can be checked for presence but not measured accurately.
- **Resolution sets the accuracy.** The achievable accuracy is roughly the mm-per-pixel scale divided by the
  sub-pixel fitting gain; it must be checked against each tolerance before deployment.
- **Extra parts are not detected.** The check runs CAD -> real only. A part present in the assembly but
  absent from the CAD view (e.g. the nut on TestCase1's inner left wall) needs a reverse check: flag strong
  image structure inside a part's region that no CAD outline explains.
- **Validation data.** Thresholds and tolerances must be validated on held-out assemblies with known,
  measured defects, which the supplied dataset (5 images) cannot provide.
