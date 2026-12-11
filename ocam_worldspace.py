#!/usr/bin/env python3
"""
Load an OCamCalib model (Omni_Calib_Results.mat), load a fisheye image, and
re-project it into world-space views:

  1. Raw image (with the calibrated center marked)
  2. Equidistant fisheye: radius is proportional to angle off the optical axis
  3. Equirectangular: azimuth (x) vs elevation (y) about the optical axis
  4. Perspective view looking in any chosen direction

Camera frame used for output (OpenCV convention, right-handed):
  X = image right (column direction), Y = image down (row direction),
  Z = optical axis, pointing out of the lens.
  azimuth   = atan2(Y, X): 0 at image-right, increasing toward image-down
  elevation = 90 deg at the optical axis, 0 deg at the plane perpendicular to it

Usage:
  python ocam_worldspace.py Omni_Calib_Results.mat sky.png
  python ocam_worldspace.py calib.mat sky.png --view-az 90 --view-off 60 --save out.png

Requires: numpy scipy opencv-python matplotlib
"""
import argparse
import os
import re
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


# --------------------------------------------------------------------------
# Calibration model
# --------------------------------------------------------------------------
def load_ocam(path):
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    keys = [k for k in mat if not k.startswith("__")]
    if "ocam_model" in mat:
        m = mat["ocam_model"]
    elif "calib_data" in mat:
        # Newer toolbox versions save the whole calib_data object instead.
        cd = mat["calib_data"]
        if not hasattr(cd, "ocam_model"):
            sys.exit(
                f"{path} stores 'calib_data' as a MATLAB class object, which SciPy cannot read.\n"
                "Convert it once in MATLAB, then use the new file:\n"
                f"    load('{os.path.basename(path)}');\n"
                "    ocam_model = calib_data.ocam_model;\n"
                "    save('ocam_model.mat', 'ocam_model');")
        m = cd.ocam_model
    else:
        sys.exit(f"{path} has neither 'ocam_model' nor 'calib_data' (found: {keys})")
    missing = [k for k in ("ss", "xc", "yc", "c", "d", "e", "width", "height")
               if not hasattr(m, k)]
    if missing:
        sys.exit(f"{path}: ocam_model is missing {missing}")
    return dict(
        ss=np.atleast_1d(m.ss).astype(float),    # cam2world poly, ASCENDING (a0, a1, a2...)
        pol=np.atleast_1d(m.pol).astype(float) if hasattr(m, "pol") else None,  # computed later if absent
        xc=float(m.xc) - 1, yc=float(m.yc) - 1,  # center: xc = ROW, yc = COLUMN; MATLAB 1-based -> 0-based
        c=float(m.c), d=float(m.d), e=float(m.e),
        width=int(m.width), height=int(m.height),
    )


def find_inverse_poly(ss, radius, tol=0.01, max_order=20):
    """Compute the world2cam polynomial 'pol' from 'ss' (port of the toolbox's findinvpoly).
    For each angle theta, find the radius rho where ss(rho) / rho = tan(theta), then fit
    rho = polyval(pol, theta) with the lowest order that keeps the max error under tol pixels."""
    ssr = np.asarray(ss, float)[::-1]            # descending order for np.roots
    theta = np.arange(-np.pi / 2, 1.20 + 1e-9, 0.01)
    r = np.full(theta.shape, np.inf)
    for j, t in enumerate(theta):
        coef = ssr.copy()
        coef[-2] -= np.tan(t)                    # linear term minus tan(theta)
        roots = np.roots(coef)
        good = roots[(np.abs(roots.imag) < 1e-9) & (roots.real > 0) & (roots.real < radius)]
        if len(good) == 1:
            r[j] = good[0].real
    ok = np.isfinite(r)
    if ok.sum() < 10:
        sys.exit("Could not invert the ss polynomial (too few valid angles). Check ss and the image size.")
    for order in range(2, max_order + 1):
        pol = np.polyfit(theta[ok], r[ok], order)
        maxerr = np.max(np.abs(r[ok] - np.polyval(pol, theta[ok])))
        if maxerr <= tol:
            break
    print(f"Computed inverse polynomial 'pol': order {order}, max fit error {maxerr:.4f} px")
    return pol


def cam2world(row, col, o):
    """Pixel (row, col) -> unit ray in the TOOLBOX frame (x=row, y=col, z negative toward scene)."""
    row = np.asarray(row, float)
    col = np.asarray(col, float)
    invdet = 1.0 / (o["c"] - o["d"] * o["e"])
    xp = invdet * ((row - o["xc"]) - o["d"] * (col - o["yc"]))
    yp = invdet * (-o["e"] * (row - o["xc"]) + o["c"] * (col - o["yc"]))
    rho = np.hypot(xp, yp)
    zp = np.polyval(o["ss"][::-1], rho)
    n = np.sqrt(xp**2 + yp**2 + zp**2)
    return np.stack([xp / n, yp / n, zp / n], axis=-1)


def world2cam(ray, o):
    """Ray in the TOOLBOX frame (...,3) -> pixel (row, col)."""
    ray = np.asarray(ray, float)
    x, y, z = ray[..., 0], ray[..., 1], ray[..., 2]
    norm = np.hypot(x, y)
    norm = np.where(norm == 0, 1e-12, norm)
    theta = np.arctan2(z, norm)
    rho = np.polyval(o["pol"], theta)            # pol is already in polyval (descending) order
    xs, ys = x / norm * rho, y / norm * rho
    row = xs * o["c"] + ys * o["d"] + o["xc"]
    col = xs * o["e"] + ys + o["yc"]
    return row, col


def roundtrip_error(o, n=2000, frac=0.8):
    """Per-point pixel error of pixel -> ray -> pixel over random points in the image circle."""
    rng = np.random.default_rng(0)
    R = frac * min(o["width"], o["height"]) / 2
    r = R * np.sqrt(rng.random(n))
    a = rng.random(n) * 2 * np.pi
    row, col = o["xc"] + r * np.cos(a), o["yc"] + r * np.sin(a)
    r2, c2 = world2cam(cam2world(row, col, o), o)
    return np.nan_to_num(np.hypot(r2 - row, c2 - col), nan=1e9)


def check_model(o):
    """Large round-trip error means ss/pol disagree, are mis-ordered, or row/col are swapped."""
    err = roundtrip_error(o)
    print(f"Model round-trip error: mean {err.mean():.3f} px, max {err.max():.3f} px")
    if err.max() > 1.0:
        print("WARNING: round-trip error > 1 px. Check polynomial order, row/col swap, or the .mat file.")


# --------------------------------------------------------------------------
# Resampling
# --------------------------------------------------------------------------
def sample(img, X, Y, Z, o, fov_deg):
    """Sample the fisheye image along rays given in the output (OpenCV-style) camera frame."""
    n = np.sqrt(X**2 + Y**2 + Z**2)
    X, Y, Z = X / n, Y / n, Z / n
    rays = np.stack([Y, X, -Z], axis=-1)         # -> toolbox frame (x=row, y=col, z=-forward)
    row, col = world2cam(rays, o)
    h, w = img.shape[:2]
    off = np.degrees(np.arccos(np.clip(Z, -1, 1)))
    valid = (
        np.isfinite(row) & np.isfinite(col) & (off <= fov_deg / 2)
        & (row >= 0) & (row <= h - 1) & (col >= 0) & (col <= w - 1)
    )
    row = np.nan_to_num(row, nan=-1).astype(np.float32)
    col = np.nan_to_num(col, nan=-1).astype(np.float32)
    out = cv2.remap(img, col, row, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out[~valid] = 0
    return out


def view_equidistant(img, o, fov, size=720):
    v, u = np.mgrid[0:size, 0:size].astype(float)
    u -= (size - 1) / 2
    v -= (size - 1) / 2
    R = size / 2
    r = np.hypot(u, v)
    off = np.radians(fov / 2) * np.minimum(r / R, 1.0)
    s = np.sin(off) / np.maximum(r, 1e-9)
    out = sample(img, s * u, s * v, np.cos(off), o, fov)
    out[r > R] = 0
    return out


def view_equirect(img, o, fov, width=1440):
    el_min = 90.0 - fov / 2
    height = max(2, int(width * (90.0 - el_min) / 360.0))
    az = np.radians(np.linspace(180, -180, width, endpoint=False))   # decreasing to the right: avoids a mirrored panorama
    el = np.radians(np.linspace(90, el_min, height))
    az, el = np.meshgrid(az, el)
    out = sample(img, np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el), o, fov)
    return out, el_min


def view_perspective(img, o, fov, look_az, look_off, view_fov=90, w=1280, h=960):
    az, off = np.radians(look_az), np.radians(look_off)
    F = np.array([np.sin(off) * np.cos(az), np.sin(off) * np.sin(az), np.cos(off)])
    ref = np.array([1.0, 0, 0]) if abs(F[0]) < 0.9 else np.array([0, 1.0, 0])
    right = ref - ref.dot(F) * F
    right /= np.linalg.norm(right)
    down = np.cross(F, right)                    # right x down = forward (right-handed)
    f = (w / 2) / np.tan(np.radians(view_fov) / 2)
    v, u = np.mgrid[0:h, 0:w].astype(float)
    u -= (w - 1) / 2
    v -= (h - 1) / 2
    rays = f * F + u[..., None] * right + v[..., None] * down
    return sample(img, rays[..., 0], rays[..., 1], rays[..., 2], o, fov)


# --------------------------------------------------------------------------
# Display
# --------------------------------------------------------------------------
def to_display(img):
    if img.dtype != np.uint8:
        img = (255.0 * img / max(float(img.max()), 1.0)).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def show(imgs, o, fov, size, el_min, args):
    raw, eqd, eqr, persp = [to_display(i) for i in imgs]
    cmap = "gray" if raw.ndim == 2 else None
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))

    ax[0, 0].imshow(raw, cmap=cmap)
    ax[0, 0].plot(o["yc"], o["xc"], "r+", ms=14)
    ax[0, 0].set_title("Raw image (red + = calibrated center)")

    ax[0, 1].imshow(eqd, cmap=cmap)
    c = (size - 1) / 2
    for a in (30, 60, 90):
        if a < fov / 2:
            ax[0, 1].add_patch(plt.Circle((c, c), (size / 2) * a / (fov / 2), fill=False,
                                          ec="yellow", lw=0.8, ls="--"))
            ax[0, 1].text(c, c - (size / 2) * a / (fov / 2), f"{a}°", color="yellow", fontsize=8)
    ax[0, 1].set_title("Equidistant fisheye (rings = angle off optical axis)")

    ax[1, 0].imshow(eqr, cmap=cmap, extent=[180, -180, el_min, 90], aspect="auto")
    ax[1, 0].set_xlabel("Azimuth (deg): 0 = image right, 90 = image down (axis reversed so the view is not mirrored)")
    ax[1, 0].set_ylabel("Elevation (deg): 90 = optical axis")
    ax[1, 0].set_title("Equirectangular (azimuth / elevation)")

    ax[1, 1].imshow(persp, cmap=cmap)
    ax[1, 1].set_title(f"Perspective view: az {args.view_az:g}°, {args.view_off:g}° off axis, "
                       f"{args.view_fov:g}° FOV")

    for a in ax.flat[[0, 1, 3]]:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f"Saved {args.save}")
    if not args.no_show:
        plt.show()


# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("calib", help="calibration file: calib_results.txt (Export data), or .mat / .m containing ocam_model values")
    p.add_argument("image", help="fisheye image taken at the calibrated resolution")
    p.add_argument("--fov", type=float, default=220.0, help="usable lens FOV in degrees (default 220)")
    p.add_argument("--view-az", type=float, default=0.0, help="perspective view azimuth (deg)")
    p.add_argument("--view-off", type=float, default=0.0, help="perspective view angle off optical axis (deg)")
    p.add_argument("--view-fov", type=float, default=90.0, help="perspective view FOV (deg)")
    p.add_argument("--look-at", type=float, nargs=2, metavar=("ROW", "COL"),
                   help="point the perspective view at this raw-image pixel (overrides --view-az/--view-off)")
    p.add_argument("--save", help="save the figure to this path")
    p.add_argument("--no-show", action="store_true", help="don't open a window")
    args = p.parse_args()

    o = load_ocam(args.calib)

    img = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"Could not read image: {args.image}")
    o["width"] = o["width"] or img.shape[1]      # .m files may not include the image size
    o["height"] = o["height"] or img.shape[0]
    if o["pol"] is None:                         # the documented ocam_model has no 'pol'
        radius = np.hypot(o["width"] / 2, o["height"] / 2)
        o["pol"] = find_inverse_poly(o["ss"], radius)
    check_model(o)
    if img.shape[1] != o["width"] or img.shape[0] != o["height"]:
        print(f"WARNING: image is {img.shape[1]}x{img.shape[0]} but calibration is "
              f"{o['width']}x{o['height']}. Results will be wrong unless these match.")

    if args.look_at:
        ray = cam2world(args.look_at[0], args.look_at[1], o)       # toolbox frame (x=row, y=col)
        X, Y, Z = ray[1], ray[0], -ray[2]                          # -> output frame
        args.view_az = float(np.degrees(np.arctan2(Y, X)))
        args.view_off = float(np.degrees(np.arccos(np.clip(Z, -1, 1))))
        print(f"Looking at pixel (row {args.look_at[0]:g}, col {args.look_at[1]:g}): "
              f"azimuth {args.view_az:.1f} deg, {args.view_off:.1f} deg off axis")

    size = 720
    eqd = view_equidistant(img, o, args.fov, size)
    eqr, el_min = view_equirect(img, o, args.fov)
    persp = view_perspective(img, o, args.fov, args.view_az, args.view_off, args.view_fov)
    show([img, eqd, eqr, persp], o, args.fov, size, el_min, args)


if __name__ == "__main__":
    main()