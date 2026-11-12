#!/usr/bin/env python3
"""
detectSun.py - Sun detection for the solar navigation capstone.

Prototype for iPhone 16 Pro 0.5x (ultrawide) photos. It follows the same
pipeline planned for the fisheye camera:

    1. Image frame      grayscale frame of the sky
    2. Smoothing        small-kernel single-pass Gaussian blur
    3. Thresholding     static | percent | mean | gaussian | otsu
    4. Components       cv2.connectedComponentsWithStats()
    5. Validation       flux / aspect ratio / fill / size scoring -> pick the Sun
    6. Refinement       intensity-weighted centroid on the UNFILTERED image
    7. Angles           pixel -> off-axis angle (theta, phi) -> az / el

Outputs shown on the image (all relative to the camera, so they stay
correct no matter how the phone is tilted)
----------------------------------------------------------------------
  Pixel (x, y)    Sun centre in pixels from the TOP-LEFT corner of the image
                  (x grows to the right, y grows downward). Refined to
                  sub-pixel accuracy with an intensity-weighted centroid.
                  Every angle below is computed from this.
  Camera X / Y    Sun angle away from the image centre, split in two:
                    X > 0 -> Sun is RIGHT of centre, X < 0 -> left
                    Y > 0 -> Sun is ABOVE centre,    Y < 0 -> below
                  e.g. "+8.61 / +4.80 deg" = 8.61 deg right, 4.80 deg up.
                  This is what a sun sensor normally reports; combine it
                  with the IMU to get the Sun's direction in the world.
  Off-axis angle  Total angle between the camera's pointing direction and
                  the Sun (0 deg = dead centre). Roughly sqrt(X^2 + Y^2)
                  for small angles, but computed exactly from the pixel
                  distance to the image centre.
  The angles depend on the focal length, so they are only correct for an
  uncropped original photo (iPhone: shoot 4:3 at 0.5x).

Lens models
-----------
  rectilinear (default): iPhone ultrawide photos are distortion-corrected by
      iOS, so a pinhole model is close:  theta = atan(r / f)
  fisheye: equidistant model for the real fisheye lens later:  theta = r / f

Focal length in pixels comes from the EXIF "FocalLengthIn35mmFilm" tag
(13 mm on the iPhone 16 Pro ultrawide), using the 35 mm diagonal (43.27 mm):
    f_px = f35 / 43.27 * image_diagonal_px
You can override it with --f35 or --fov.

Sky azimuth / elevation
-----------------------
If the camera points straight up (zenith) and you know which compass heading
the TOP of the image points to (--heading), the script also reports the
Sun's azimuth (deg clockwise from North) and elevation. Looking up at the sky
mirrors the image, so with North at the top, East is on the LEFT.
Without --heading you still get camera-frame angles.

Usage
-----
    python detectSun.py IMG_0123.jpg
    python detectSun.py photos/ --out results/            # whole folder
    python detectSun.py sky.jpg --thresh otsu --show
    python detectSun.py sky.jpg --heading 30               # top of photo faces 30 deg
    python detectSun.py sky.jpg --model fisheye --fov 185  # later, real fisheye

Requires: opencv-python, numpy. Optional: Pillow (EXIF), pillow-heif (HEIC).
"""

import argparse
import json
import math
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

DIAG_35MM = math.hypot(36.0, 24.0)       # 43.27 mm
IPHONE16PRO_ULTRAWIDE_F35 = 13.0         # mm, 35 mm equivalent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".heic", ".heif"}


# --------------------------------------------------------------------------
# 1. Image frame
# --------------------------------------------------------------------------
def load_image(path: Path):
    """Return (BGR image at full resolution, focal length 35mm-equivalent or None)."""
    f35 = None
    img = None
    try:
        from PIL import Image, ImageOps
        try:
            import pillow_heif  # type: ignore
            pillow_heif.register_heif_opener()
        except ImportError:
            pass
        with Image.open(path) as pil:
            exif = pil.getexif()
            try:
                f35 = exif.get_ifd(0x8769).get(0xA405)  # FocalLengthIn35mmFilm
            except Exception:
                f35 = None
            pil = ImageOps.exif_transpose(pil).convert("RGB")
            img = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    except ImportError:
        pass
    except Exception:
        img = None

    if img is None:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)  # applies EXIF orientation
    if img is None:
        hint = ""
        if path.suffix.lower() in (".heic", ".heif"):
            hint = (" (HEIC: run 'pip install pillow-heif', or set iPhone "
                    "Settings > Camera > Formats > Most Compatible to shoot JPEG)")
        raise IOError(f"Could not read {path}{hint}")
    return img, (float(f35) if f35 else None)


def to_gray(bgr: np.ndarray) -> np.ndarray:
    """Luminance, like a mono sensor. Blue sky stays mid-grey while the white
    Sun and its glare stay near 255."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


# --------------------------------------------------------------------------
# 2. Smoothing
# --------------------------------------------------------------------------
def smooth(gray: np.ndarray, ksize: int) -> np.ndarray:
    ksize = max(1, ksize | 1)  # must be odd
    return cv2.GaussianBlur(gray, (ksize, ksize), 0)


# --------------------------------------------------------------------------
# 3. Dynamic thresholding
# --------------------------------------------------------------------------
def threshold(img: np.ndarray, mode: str, value: float, block: int, c: float):
    """Return (binary mask, threshold level used or None for adaptive modes)."""
    if mode == "static":
        level = value
    elif mode == "percent":
        level = value * float(img.max())
    elif mode == "otsu":
        level, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return mask, float(level)
    elif mode in ("mean", "gaussian"):
        method = (cv2.ADAPTIVE_THRESH_MEAN_C if mode == "mean"
                  else cv2.ADAPTIVE_THRESH_GAUSSIAN_C)
        if block <= 0:  # auto: ~1/6 of the image so the whole Sun fits in a block
            block = max(img.shape) // 6
        block = max(3, block | 1)
        # Negative C: pixel must be brighter than its neighbourhood by |C|
        mask = cv2.adaptiveThreshold(img, 255, method, cv2.THRESH_BINARY, block, -abs(c))
        # A saturated Sun is a flat plateau, which a local threshold only sees as
        # a ring, so always keep near-max pixels too.
        peak = float(img.max())
        mask |= ((img >= 0.98 * peak).astype(np.uint8) * 255)
        # Adaptive alone also lights up cloud edges; also require global brightness
        mask &= ((img >= 0.6 * peak).astype(np.uint8) * 255)
        return mask, None
    else:
        raise ValueError(f"unknown threshold mode {mode}")
    _, mask = cv2.threshold(img, level, 255, cv2.THRESH_BINARY)
    return mask, float(level)


# --------------------------------------------------------------------------
# 4. Connected components + 5. Candidate validation
# --------------------------------------------------------------------------
@dataclass
class Candidate:
    label: int
    x: int
    y: int
    w: int
    h: int
    area: int
    cx: float           # geometric centroid
    cy: float
    flux: float         # sum of smoothed intensity inside the blob
    mean: float
    aspect: float       # bbox aspect, >= 1
    fill: float         # area / bbox area (disk ~ 0.785)
    saturated: float    # fraction of pixels >= 250
    core_r: float = 0.0     # radius of the largest circle that fits inside the blob
    roundness: float = 0.0  # circularity of the blob after glare spikes are removed
    glare: float = 0.0      # brightness of the ring around the blob (0..1)
    score: float = 0.0


def find_candidates(mask, smoothed, gray, min_area, max_area_frac):
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return [], labels
    lab = labels.ravel()
    flux = np.bincount(lab, weights=smoothed.ravel().astype(np.float64), minlength=n)
    sat = np.bincount(lab, weights=(gray.ravel() >= 250).astype(np.float64), minlength=n)
    max_area = max_area_frac * mask.size

    cands = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_area or area > max_area:
            continue
        c = Candidate(
            label=i, x=x, y=y, w=w, h=h, area=area,
            cx=float(cents[i][0]), cy=float(cents[i][1]),
            flux=float(flux[i]), mean=float(flux[i] / area),
            aspect=max(w, h) / max(1, min(w, h)),
            fill=area / float(w * h),
            saturated=float(sat[i] / area),
        )
        blob = np.pad((labels[y:y + h, x:x + w] == i).astype(np.uint8), 2)
        c.core_r, c.roundness = core_shape(blob)
        c.glare = glare_ring(smoothed, mask, c)
        cands.append(c)
    return cands, labels


def core_shape(blob):
    """Strip thin glare spikes with an opening sized to the blob's inscribed
    circle, then measure circularity 4*pi*A/P^2 (disk = 1, square ~0.785)."""
    dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    r_in = float(dist.max())
    k = max(3, int(r_in * 1.2) | 1)
    core = cv2.morphologyEx(blob, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if core.sum() == 0:
        core = blob
    contours, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    area, perim = cv2.contourArea(cnt), cv2.arcLength(cnt, True)
    circ = 4 * math.pi * area / (perim * perim) if perim > 0 else 0.0
    return r_in, min(1.0, circ)


def glare_ring(smoothed, mask, c, inner=1.5, outer=4.0):
    """Mean brightness of a ring around the blob's core, ignoring thresholded
    pixels. The Sun sits inside a bright glare halo; a sunlit roof or window
    is surrounded by sky, trees or shadow. Returns 0..1 relative to the
    image's dark level (10th percentile)."""
    r = max(c.core_r, 2.0)
    r0, r1 = inner * r, outer * r + 3
    H, W = smoothed.shape
    x0, x1 = int(max(0, c.cx - r1)), int(min(W, c.cx + r1 + 1))
    y0, y1 = int(max(0, c.cy - r1)), int(min(H, c.cy + r1 + 1))
    ys, xs = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xs - c.cx, ys - c.cy)
    ring = (d >= r0) & (d <= r1) & (mask[y0:y1, x0:x1] == 0)
    if ring.sum() < 10:
        return 0.0
    bg = float(np.percentile(smoothed, 10))
    peak = max(bg + 1.0, float(smoothed.max()))
    return float(np.clip((smoothed[y0:y1, x0:x1][ring].mean() - bg) / (peak - bg), 0, 1))


def score_candidates(cands):
    """Higher is more Sun-like: bright, saturated, round core, sitting inside
    a bright glare halo. Glare spikes don't count against the Sun because
    roundness is measured after they are stripped off."""
    if not cands:
        return
    max_core = max(c.core_r for c in cands) or 1.0
    for c in cands:
        bright_term = (c.mean / 255.0) ** 2
        sat_term = 0.5 + 0.5 * c.saturated
        round_term = 0.3 + 0.7 * c.roundness
        glare_term = 0.05 + c.glare               # the main Sun vs. roof separator
        size_term = math.sqrt(c.core_r / max_core)
        c.score = bright_term * sat_term * round_term * glare_term * size_term
    cands.sort(key=lambda c: c.score, reverse=True)


# --------------------------------------------------------------------------
# 6. Sub-pixel refinement on the unfiltered image
# --------------------------------------------------------------------------
def refine_centroid(gray: np.ndarray, labels: np.ndarray, c: Candidate, level):
    """Intensity-weighted centroid of the raw (unblurred) pixels belonging to
    the winning blob (slightly dilated), with the threshold level subtracted.
    Restricting to the blob stops a nearby bright roof or cloud pulling it."""
    pad = max(3, int(c.core_r * 0.3))
    x0, y0 = max(0, c.x - pad), max(0, c.y - pad)
    x1, y1 = min(gray.shape[1], c.x + c.w + pad), min(gray.shape[0], c.y + c.h + pad)
    support = (labels[y0:y1, x0:x1] == c.label).astype(np.uint8)
    support = cv2.dilate(support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                            (2 * pad + 1, 2 * pad + 1)))
    roi = gray[y0:y1, x0:x1].astype(np.float64)
    bg = level if level is not None else np.percentile(roi, 50)
    wgt = np.clip(roi - bg, 0, None) * support
    total = wgt.sum()
    if total <= 0:
        return c.cx, c.cy
    ys, xs = np.mgrid[y0:y1, x0:x1]
    return float((wgt * xs).sum() / total), float((wgt * ys).sum() / total)


# --------------------------------------------------------------------------
# 7. Pixel -> angles
# --------------------------------------------------------------------------
def focal_px(width, height, model, f35=None, fov_deg=None):
    diag = math.hypot(width, height)
    if fov_deg:  # FOV given across the image diagonal (or image circle for fisheye)
        half = math.radians(fov_deg) / 2
        r_max = diag / 2 if model == "rectilinear" else min(width, height) / 2
        return r_max / (math.tan(half) if model == "rectilinear" else half)
    f35 = f35 or IPHONE16PRO_ULTRAWIDE_F35
    return f35 / DIAG_35MM * diag


def pixel_to_angles(u, v, width, height, f, model, cx=None, cy=None, heading=None):
    cx = width / 2 if cx is None else cx
    cy = height / 2 if cy is None else cy
    dx, dy = u - cx, v - cy                     # +x right, +y down
    r = math.hypot(dx, dy)
    theta = math.atan(r / f) if model == "rectilinear" else r / f   # off-axis angle
    out = {
        "off_axis_deg": math.degrees(theta),
        # Camera-frame angles: right / up of the boresight
        "cam_x_deg": math.degrees(math.atan2(dx, f)) if model == "rectilinear"
                     else math.degrees(dx / f),
        "cam_y_deg": math.degrees(math.atan2(-dy, f)) if model == "rectilinear"
                     else math.degrees(-dy / f),
        # Camera pointed at zenith: elevation = 90 - off-axis angle
        "elevation_deg": 90.0 - math.degrees(theta),
        "azimuth_deg": None,
    }
    if heading is not None:
        # Looking up mirrors the sky: East = image LEFT when North is image top
        az = math.degrees(math.atan2(-dx, -dy)) + heading
        out["azimuth_deg"] = az % 360.0
    return out


# --------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------
def draw_crosshair(img, u, v, radius, color=(255, 60, 60), thick=2):
    h, w = img.shape[:2]
    cv2.line(img, (0, int(v)), (w, int(v)), (0, 0, 255), thick)
    cv2.line(img, (int(u), 0), (int(u), h), (0, 255, 0), thick)
    cv2.circle(img, (int(u), int(v)), int(radius), color, thick + 1, cv2.LINE_AA)


def annotate_result(bgr_full, result, cands, best, scale):
    """Full-resolution copy of the photo with bounding boxes and an info panel."""
    img = bgr_full.copy()
    H, W = img.shape[:2]
    t = max(1, int(round(max(W, H) / 1000)))          # line thickness
    fs = max(0.3, max(W, H) / 2200)                   # font scale
    font = cv2.FONT_HERSHEY_SIMPLEX

    def to_full(c):
        return (int(c.x / scale), int(c.y / scale),
                int((c.x + c.w) / scale), int((c.y + c.h) / scale))

    # Top rejected candidates: thin orange boxes with their score
    others = [c for c in cands if best is None or c.label != best.label]
    for c in others[:5]:
        x0, y0, x1, y1 = to_full(c)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 165, 255), t, cv2.LINE_AA)
        cv2.putText(img, f"{c.score:.2f}", (x0, max(0, y0 - 6 * t)), font,
                    fs * 0.8, (0, 165, 255), t, cv2.LINE_AA)

    if result["found"]:
        u, v = result["pixel"]
        draw_crosshair(img, u, v, radius=max(W, H) / 40, thick=t)
        # Sun bounding box (green), padded a little
        x0, y0, x1, y1 = to_full(best)
        pad = 4 * t
        cv2.rectangle(img, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad),
                      (0, 255, 0), t + 1, cv2.LINE_AA)
        tag = "SUN"
        (tw, th), _ = cv2.getTextSize(tag, font, fs, t)
        ty = y0 - pad - 8 * t if y0 - pad - th - 10 * t > 0 else y1 + pad + th + 8 * t
        cv2.rectangle(img, (x0 - pad, ty - th - 6 * t), (x0 - pad + tw + 10 * t, ty + 4 * t),
                      (0, 255, 0), -1)
        cv2.putText(img, tag, (x0 - pad + 5 * t, ty), font, fs, (0, 0, 0), t, cv2.LINE_AA)

        az = result["azimuth_deg"]
        # Info panel: only measurements that are valid at ANY camera tilt.
        #   Pixel (x, y)   - Sun centre in px from the top-left corner
        #                    (x right, y down); all angles come from this.
        #   Camera X / Y   - angle right(+)/left(-) and up(+)/down(-) of the
        #                    image centre, e.g. +8.61 / +4.80 deg.
        #   Off-axis angle - total angle from the camera's pointing direction
        #                    to the Sun (0 = dead centre).
        # Elevation/azimuth need the camera orientation (level mount or IMU),
        # so they are only in the JSON output, not on the image.
        lines = [
            ("SUN DETECTED", ""),
            ("Pixel (x, y)", f"{u:.1f}, {v:.1f}"),
            ("Camera X / Y", f"{result['cam_x_deg']:+.2f} / {result['cam_y_deg']:+.2f} deg"),
            ("Off-axis angle", f"{result['off_axis_deg']:.2f} deg"),
        ]
        title_color = (0, 255, 0)
    else:
        lines = [("SUN NOT FOUND", ""),
                 ("Reason", result.get("reject_reason", ""))]
        title_color = (0, 0, 255)

    # Info panel: dark box in the top-left corner, labels and values in two columns
    def layout(fs, t):
        def tw(s):
            return cv2.getTextSize(s, font, fs, t)[0][0]
        pad = max(4, int(12 * fs))
        line_h = int(cv2.getTextSize("Ag", font, fs, t)[0][1] * 1.9)
        col1 = max([tw(a) for a, b in lines if b] or [0]) + 2 * pad
        width = max(col1 + tw(b) if b else tw(a) for a, b in lines) + 2 * pad
        return pad, line_h, col1, width

    # Shrink the text until the panel fits inside ~60% of the image width
    pad, line_h, col1, width = layout(fs, t)
    while width > 0.6 * W and fs > 0.25:
        fs *= 0.9
        t = max(1, int(round(t * 0.9)))
        pad, line_h, col1, width = layout(fs, t)
    height = line_h * len(lines) + pad
    x0, y0 = pad, pad
    x1, y1 = min(W - 1, x0 + width), min(H - 1, y0 + height)
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    for i, (a, b) in enumerate(lines):
        y = y0 + line_h * (i + 1)
        color = title_color if i == 0 else (240, 240, 240)
        if i == len(lines) - 1 and not b and i > 0:
            color = (170, 170, 170)
        cv2.putText(img, a, (x0 + pad, y), font, fs, color, t, cv2.LINE_AA)
        if b:
            cv2.putText(img, b, (x0 + pad + col1, y), font, fs,
                        (255, 255, 120), t, cv2.LINE_AA)
    return img


def pipeline_strip(gray, smoothed, mask, cands, best, refined, tile=320):
    """Five panels like the slide: raw, smooth, threshold, components, validate."""
    def fit(im):
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        s = tile / max(im.shape[:2])
        im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)),
                        interpolation=cv2.INTER_AREA)
        canvas = np.zeros((tile, tile, 3), np.uint8)
        oy, ox = (tile - im.shape[0]) // 2, (tile - im.shape[1]) // 2
        canvas[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
        return canvas, s, ox, oy

    panels = []
    for im, title in ((gray, "Raw frame"), (smoothed, "Smooth"), (mask, "Threshold")):
        p, *_ = fit(im)
        panels.append((p, title))

    comp, s, ox, oy = fit(mask)
    for c in cands:
        col = (0, 255, 0) if best and c.label == best.label else (0, 165, 255)
        cv2.rectangle(comp, (int(c.x * s) + ox, int(c.y * s) + oy),
                      (int((c.x + c.w) * s) + ox, int((c.y + c.h) * s) + oy), col, 1)
    panels.append((comp, "Components"))

    val, s, ox, oy = fit(gray)
    for c in cands:
        if best and c.label != best.label:
            cv2.drawMarker(val, (int(c.cx * s) + ox, int(c.cy * s) + oy),
                           (0, 0, 255), cv2.MARKER_TILTED_CROSS, 8, 1)
    if refined:
        cv2.circle(val, (int(refined[0] * s) + ox, int(refined[1] * s) + oy),
                   10, (0, 255, 0), 2)
    panels.append((val, "Validate"))

    out = []
    for p, title in panels:
        bar = np.full((28, tile, 3), 25, np.uint8)
        cv2.putText(bar, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (235, 235, 235), 1, cv2.LINE_AA)
        out.append(np.vstack([p, bar]))
    gap = np.full((tile + 28, 6, 3), 25, np.uint8)
    row = out[0]
    for o in out[1:]:
        row = np.hstack([row, gap, o])
    return row


# --------------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------------
def detect_sun(path: Path, args):
    bgr_full, exif_f35 = load_image(path)
    H, W = bgr_full.shape[:2]

    # Work on a downscaled copy for speed; map results back to full res.
    scale = min(1.0, args.work_size / max(H, W))
    bgr = cv2.resize(bgr_full, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_AREA) if scale < 1 else bgr_full
    gray = to_gray(bgr)                                            # 1
    smoothed = smooth(gray, args.blur)                             # 2
    mask, level = threshold(smoothed, args.thresh, args.value,     # 3
                            args.block, args.c)
    if args.open > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (args.open, args.open))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    min_area = max(1, int(args.min_area * scale * scale))
    cands, labels = find_candidates(mask, smoothed, gray, min_area, args.max_area)  # 4
    score_candidates(cands)                                         # 5

    result = {"file": str(path), "image_size": [W, H], "found": False,
              "threshold_mode": args.thresh, "threshold_level": level,
              "num_candidates": len(cands)}
    # Sun-or-not decision. Percent-of-max thresholding ALWAYS finds something
    # (every photo has a brightest spot), so the winner must also pass
    # absolute checks: the Sun clips the sensor, a white wall usually doesn't.
    valid = [c for c in cands
             if c.saturated >= args.min_sat and c.score >= args.min_score]
    if cands and not valid:
        top = cands[0]
        reasons = []
        if top.saturated < args.min_sat:
            reasons.append(f"only {top.saturated * 100:.0f}% saturated "
                           f"(need {args.min_sat * 100:.0f}%)")
        if top.score < args.min_score:
            reasons.append(f"score {top.score:.3f} < {args.min_score}")
        result["reject_reason"] = "; ".join(reasons) or "no candidate passed"
        result["best_rejected"] = {
            "pixel": [round(top.cx / scale, 1), round(top.cy / scale, 1)],
            "saturated_pct": round(top.saturated * 100, 1),
            "score": round(top.score, 4)}
    elif not cands:
        result["reject_reason"] = "nothing above threshold"

    best, refined_work = None, None
    if valid:
        best = valid[0]
        refined_work = refine_centroid(gray, labels, best, level)   # 6
        # pixel-centre aware mapping from the downscaled image back to full res
        u = (refined_work[0] + 0.5) / scale - 0.5
        v = (refined_work[1] + 0.5) / scale - 0.5
        f35 = args.f35 or exif_f35
        f = focal_px(W, H, args.model, f35=f35, fov_deg=args.fov)
        angles = pixel_to_angles(u, v, W, H, f, args.model, heading=args.heading)  # 7
        result.update({
            "found": True,
            "pixel": [round(u, 2), round(v, 2)],
            "geometric_centroid": [round(best.cx / scale, 2), round(best.cy / scale, 2)],
            "blob_area_px": int(best.area / (scale * scale)),
            "score": round(best.score, 4),
            "lens_model": args.model,
            "f35_mm": f35 or (None if args.fov else IPHONE16PRO_ULTRAWIDE_F35),
            "focal_px": round(f, 1),
            **{k: (round(v_, 3) if isinstance(v_, float) else v_) for k, v_ in angles.items()},
            "runner_up_scores": [round(c.score, 4) for c in cands[1:4]],
        })

    # Outputs
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{path.stem}_pipeline.jpg"),
                    pipeline_strip(gray, smoothed, mask, cands, best, refined_work))
        annotated = annotate_result(bgr_full, result, cands, best, scale)
        out_path = out_dir / f"{path.stem}_sun.jpg"
        cv2.imwrite(str(out_path), annotated)
        result["annotated_image"] = str(out_path)

    if args.show:
        cv2.imshow("pipeline", pipeline_strip(gray, smoothed, mask, cands, best, refined_work))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return result


def main():
    p = argparse.ArgumentParser(description="Detect the Sun in a sky image.")
    p.add_argument("input", help="image file or folder of images")
    p.add_argument("--out", default="output", help="output folder ('' to disable)")
    p.add_argument("--show", action="store_true", help="show the pipeline window")
    p.add_argument("--work-size", type=int, default=1280,
                   help="long side (px) used for processing")
    p.add_argument("--blur", type=int, default=5, help="Gaussian kernel size (odd)")
    p.add_argument("--thresh", default="percent",
                   choices=["static", "percent", "mean", "gaussian", "otsu"])
    p.add_argument("--value", type=float, default=0.95,
                   help="level for static (0-255) or fraction of max for percent")
    p.add_argument("--block", type=int, default=0,
                   help="adaptive block size in work px (0 = auto, 1/6 of image)")
    p.add_argument("--c", type=float, default=10, help="adaptive offset")
    p.add_argument("--open", type=int, default=3,
                   help="morphological opening kernel to drop specks (0 = off)")
    p.add_argument("--min-area", type=int, default=50,
                   help="minimum blob area in full-res px")
    p.add_argument("--max-area", type=float, default=0.15,
                   help="max blob area as fraction of the image")
    p.add_argument("--min-sat", type=float, default=0.2,
                   help="min fraction of the blob that must be saturated (>=250) "
                        "to count as the Sun; set 0 if the ND film stops the Sun clipping")
    p.add_argument("--min-score", type=float, default=0.02,
                   help="min validation score to count as the Sun")
    p.add_argument("--model", default="rectilinear", choices=["rectilinear", "fisheye"])
    p.add_argument("--f35", type=float, help="35mm-equiv focal length (overrides EXIF)")
    p.add_argument("--fov", type=float, help="diagonal FOV in deg (overrides focal)")
    p.add_argument("--heading", type=float,
                   help="compass heading (deg) the TOP of the image points to, "
                        "camera aimed at zenith -> enables azimuth")
    args = p.parse_args()
    if args.thresh == "static" and args.value <= 1:
        args.value = 240

    src = Path(args.input)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMG_EXTS) \
        if src.is_dir() else [src]
    results = []
    for f in files:
        try:
            r = detect_sun(f, args)
        except Exception as e:  # keep going in batch mode
            r = {"file": str(f), "found": False, "error": str(e)}
        results.append(r)
        print(json.dumps(r, indent=2))
    if args.out and len(results) > 1:
        with open(Path(args.out) / "results.json", "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()