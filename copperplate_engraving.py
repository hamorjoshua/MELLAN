#!/usr/bin/env python3
"""
MELLAN — deterministic copperplate / banknote portrait engraving.

Renders a portrait photograph as a continuous relief-warped intaglio
engraving: black ink lines on white paper, cross-hatched shadows, a straight
diagonal background ruling and an oval vignette.

Instead of tracing individual streamlines, every layer is a continuous
phase-modulated threshold screen (after Ostromoukhov, "Digital Facial
Engraving", SIGGRAPH 1999): an analytic triangle wave evaluated over a
smoothly warped coordinate field u(x, y) and compared against local tone.
Lines therefore never break, fork or collide, and their width varies
continuously with the underlying image.

Dependencies: numpy, opencv-python.

Usage:
    python copperplate_engraving.py portrait.jpg engraving.png
    python copperplate_engraving.py portrait.jpg out.png --line-period 6 --warp-strength 22
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #

@dataclass
class EngravingParams:
    work_dim: int = 1600              # longest edge of the working canvas (px)
    line_period: float = 7.0          # primary screen spacing (px at work_dim)
    warp_strength: float = 18.0       # relief displacement amplitude (px)
    shadow_lift: float = 0.45         # retinex blend that opens deep shadows
    crosshatch_threshold: float = 0.56
    deep_shadow_threshold: float = 0.76
    bg_angle: float = -34.0           # background ruling angle (degrees)
    primary_angle: float = -7.0
    secondary_angle: float = 54.0
    tertiary_angle: float = -62.0
    burin_noise: float = 1.2          # hand-cut irregularity amplitude (px)
    aa: float = 0.14                  # anti-aliasing ramp in wave units
    vignette: bool = True
    seed: int = 7


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def gblur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur with kernel size derived from sigma, reflected borders."""
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REFLECT101)


def percentile_stretch(img: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / max(b - a, 1e-6), 0.0, 1.0)


def resize_to_work_dim(img: np.ndarray, work_dim: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = work_dim / float(max(h, w))
    if abs(scale - 1.0) < 1e-6:
        return img.copy()
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=interp)


def to_bgr(img: np.ndarray) -> np.ndarray:
    """Normalise a decoded image (gray, BGR or BGRA; any depth) to 8-bit BGR.

    Transparent pixels are composited over white paper.
    """
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(img)


def load_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if img.ndim == 2 or img.shape[2] == 3:
        # IMREAD_UNCHANGED ignores EXIF orientation; re-read so phone photos
        # come out upright (alpha images keep the unchanged read).
        upright = cv2.imread(path, cv2.IMREAD_COLOR)
        if upright is not None:
            img = upright
    return to_bgr(img)


def lowfreq_noise(shape: tuple[int, int], cell: int, rng: np.random.Generator) -> np.ndarray:
    """Smooth zero-mean, unit-std noise: a coarse random grid upsampled cubically."""
    h, w = shape
    gh, gw = max(2, h // cell), max(2, w // cell)
    grid = rng.standard_normal((gh, gw)).astype(np.float32)
    noise = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    return (noise - noise.mean()) / (noise.std() + 1e-6)


# --------------------------------------------------------------------------- #
# Stage 1: subject masking
# --------------------------------------------------------------------------- #

def estimate_foreground_mask(img_bgr: np.ndarray, iterations: int = 5) -> np.ndarray:
    """Soft figure/background mask in [0, 1] via GrabCut on a 500 px proxy."""
    h, w = img_bgr.shape[:2]
    scale = 500.0 / max(h, w)
    small = cv2.resize(img_bgr, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    sh, sw = small.shape[:2]

    # Centred portrait box (0.05w, 0.03h, 0.90w, 0.96h). The strip above it
    # and the side strips beside the head (top 55 %) are hard background, so
    # the backdrop colour model is learned from the backdrop alone.
    # Below shoulder height the frame edges are ambiguous: portraits are
    # cropped through the torso, so a dark suit often touches the frame,
    # while a backdrop lit with a gradient may also reach it. Those edge
    # pixels are seeded as probable background only if their colour matches
    # the hard backdrop; everything else starts as probable foreground.
    x0, y0 = int(0.05 * sw), int(0.03 * sh)
    x1, y1 = x0 + int(0.90 * sw), y0 + int(0.96 * sh)
    shoulder = int(0.55 * sh)
    hard_bg = np.zeros((sh, sw), bool)
    hard_bg[:y0, :] = True
    hard_bg[:shoulder, :x0] = True
    hard_bg[:shoulder, x1:] = True
    edge = np.zeros((sh, sw), bool)
    edge[:, :x0] = True
    edge[:, x1:] = True
    edge[y1:, :] = True

    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = lab[hard_bg]
    mu = ref.mean(axis=0)
    sd = np.maximum(ref.std(axis=0), (4.0, 2.0, 2.0))
    backdrop_like = np.sqrt((((lab - mu) / (6.0 * sd)) ** 2).sum(axis=-1)) < 1.0

    mask = np.full((sh, sw), cv2.GC_PR_FGD, np.uint8)
    mask[edge & backdrop_like] = cv2.GC_PR_BGD
    mask[hard_bg] = cv2.GC_BGD

    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    # GrabCut seeds its GMMs with k-means on OpenCV's global RNG: pin it so
    # repeated calls in one process give identical masks.
    cv2.setRNGSeed(12345)
    try:
        cv2.grabCut(small, mask, None, bgd, fgd, iterations, cv2.GC_INIT_WITH_MASK)
        fg = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        fg = np.zeros((sh, sw), np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    fg = _clean_mask(fg, min_frac=0.02)

    # GrabCut can fail on flat or tiny images: fall back to a centred ellipse.
    if fg.mean() < 0.02:
        fg = np.zeros((sh, sw), np.uint8)
        cv2.ellipse(fg, (sw // 2, sh // 2), (int(0.40 * sw), int(0.46 * sh)), 0, 0, 360, 1, -1)

    fg = cv2.resize(fg.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(gblur(fg, 4.0), 0.0, 1.0)


def _clean_mask(fg: np.ndarray, min_frac: float) -> np.ndarray:
    """Fill interior holes and drop specks smaller than `min_frac` of the frame."""
    h, w = fg.shape
    # Holes: background pixels not reachable from the border.
    padded = np.pad(1 - fg, 1, constant_values=1).astype(np.uint8)
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 2)
    fg = np.where(padded[1:-1, 1:-1] == 1, 1, fg).astype(np.uint8)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_frac * h * w
    return keep[labels]


# --------------------------------------------------------------------------- #
# Stage 2: tone preparation
# --------------------------------------------------------------------------- #

def prepare_engraving_tones(gray_u8: np.ndarray, shadow_lift: float):
    """Return (darkness, dark_creases, luma), all float32 in [0, 1]."""
    smooth = cv2.bilateralFilter(gray_u8, d=7, sigmaColor=22, sigmaSpace=22)
    smooth = smooth.astype(np.float32) / 255.0

    # Retinex-style shadow recovery.
    illum = gblur(smooth, 95.0)
    retinex = percentile_stretch((smooth + 0.08) / (illum + 0.42), 1.0, 99.0)
    balanced = (1.0 - shadow_lift) * np.power(smooth, 0.78) + shadow_lift * retinex

    # Micro-contrast (unsharp mask).
    balanced = np.clip(balanced + 0.45 * (balanced - gblur(balanced, 3.0)), 0.0, 1.0)

    # Cap darkness so the deepest shadows keep slight line separation.
    darkness = (1.0 - balanced) * 0.90

    # Fine dark creases: pixels darker than their surroundings.
    dark_creases = np.clip((gblur(smooth, 3.2) - gblur(smooth, 1.0)) * 3.0, 0.0, 1.0)

    return darkness.astype(np.float32), dark_creases.astype(np.float32), smooth


# --------------------------------------------------------------------------- #
# Stage 3: continuous relief warp field
# --------------------------------------------------------------------------- #

def build_warp_field(luma: np.ndarray, warp_strength: float, burin_noise: float,
                     rng: np.random.Generator) -> np.ndarray:
    """Scalar displacement (px) added to every screen's phase coordinate."""
    h, w = luma.shape
    relief = 0.65 * gblur(luma, 48.0) + 0.35 * gblur(luma, 15.0)
    relief = relief - relief.mean()

    xn = (np.arange(w, dtype=np.float32) - 0.5 * w) / (0.5 * w)
    arch = (0.14 * xn ** 2 * h * 0.11)[None, :]

    wobble = burin_noise * lowfreq_noise((h, w), 32, rng)
    return (warp_strength * relief + arch + wobble).astype(np.float32)


def phase_coordinate(shape: tuple[int, int], angle_deg: float) -> np.ndarray:
    """Signed distance across lines running at angle_deg (image y points down)."""
    h, w = shape
    t = np.deg2rad(angle_deg)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    # Lines run along (cos t, -sin t); u measures distance along their normal.
    return xs * np.float32(np.sin(t)) + ys * np.float32(np.cos(t))


def triangle_wave(u: np.ndarray, period: float) -> np.ndarray:
    """0 at line centres, 1 halfway between lines."""
    return np.abs(((u / period) % 1.0) * 2.0 - 1.0)


def line_screen(wave: np.ndarray, width: np.ndarray, aa: float) -> np.ndarray:
    """Paper value (1 = white, 0 = ink) for a line screen of local half-width `width`."""
    coverage = np.clip((width - wave) / aa + 0.5, 0.0, 1.0)
    # Fade hairlines out smoothly as width -> 0 instead of leaving a grey seam.
    coverage *= np.clip(width / aa, 0.0, 1.0)
    return 1.0 - coverage


# --------------------------------------------------------------------------- #
# Stage 4: screens & compositing
# --------------------------------------------------------------------------- #

def engrave_portrait(img_bgr: np.ndarray, p: EngravingParams, verbose: bool = False) -> np.ndarray:
    t0 = time.time()
    rng = np.random.default_rng(p.seed)

    img = resize_to_work_dim(img_bgr, p.work_dim)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    fg = estimate_foreground_mask(img)
    bg = 1.0 - fg
    if verbose:
        print(f"[mellan] {w}x{h} mask done ({time.time() - t0:.2f}s)")

    darkness, dark_creases, luma = prepare_engraving_tones(gray, p.shadow_lift)
    warp = build_warp_field(luma, p.warp_strength, p.burin_noise, rng)

    dmax = 0.90  # ceiling of `darkness`

    def gated_width(threshold: float, max_width: float) -> np.ndarray:
        return np.clip((darkness - threshold) / max(dmax - threshold, 1e-3), 0.0, 1.0) * max_width

    layers = [
        # (angle, period multiplier, activation threshold, max width ratio)
        (p.primary_angle, 1.00, 0.05, 0.72),
        (p.secondary_angle, 1.08, p.crosshatch_threshold, 0.56),
        (p.tertiary_angle, 1.15, p.deep_shadow_threshold, 0.48),
    ]
    fg_ink = np.ones((h, w), np.float32)
    for angle, mult, thr, max_w in layers:
        width = gated_width(thr, max_w)
        if not np.any(width > 1e-3):
            continue
        u = phase_coordinate((h, w), angle) + warp
        fg_ink = np.minimum(fg_ink, line_screen(triangle_wave(u, p.line_period * mult), width, p.aa))

    crease_mask = 1.0 - dark_creases
    fg_ink *= 0.30 + 0.70 * crease_mask

    # Straight, unwarped banknote ruling behind the figure.
    u_bg = phase_coordinate((h, w), p.bg_angle)
    bg_ink = line_screen(triangle_wave(u_bg, p.line_period * 1.45),
                         np.full((h, w), 0.18, np.float32), p.aa)

    canvas = fg * fg_ink + bg * bg_ink

    if p.vignette:
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        ax, ay = 0.44 * w, 0.47 * h
        r = np.sqrt(((xs - 0.5 * w) / ax) ** 2 + ((ys - 0.5 * h) / ay) ** 2)
        # Anti-aliased edge roughly 1.5 px wide.
        edge = 1.5 / min(ax, ay)
        inside = np.clip((1.0 - r) / edge + 0.5, 0.0, 1.0)
        canvas = canvas * inside + (1.0 - inside)

    if verbose:
        print(f"[mellan] engraving done ({time.time() - t0:.2f}s)")
    return (np.clip(canvas, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv=None) -> argparse.Namespace:
    d = EngravingParams()
    ap = argparse.ArgumentParser(
        description="MELLAN: deterministic copperplate / banknote portrait engraving.")
    ap.add_argument("input", help="input portrait image")
    ap.add_argument("output", help="output PNG path")
    ap.add_argument("--work-dim", type=int, default=d.work_dim,
                    help="longest edge of the working canvas in px (default %(default)s)")
    ap.add_argument("--line-period", type=float, default=d.line_period,
                    help="primary line spacing in px (default %(default)s)")
    ap.add_argument("--warp-strength", type=float, default=d.warp_strength,
                    help="relief warp amplitude in px (default %(default)s)")
    ap.add_argument("--shadow-lift", type=float, default=d.shadow_lift,
                    help="retinex shadow recovery blend 0-1 (default %(default)s)")
    ap.add_argument("--crosshatch-threshold", type=float, default=d.crosshatch_threshold,
                    help="darkness where secondary cross-hatching starts (default %(default)s)")
    ap.add_argument("--deep-shadow-threshold", type=float, default=d.deep_shadow_threshold,
                    help="darkness where tertiary hatching starts (default %(default)s)")
    ap.add_argument("--bg-angle", type=float, default=d.bg_angle,
                    help="background ruling angle in degrees (default %(default)s)")
    ap.add_argument("--primary-angle", type=float, default=d.primary_angle,
                    help="primary screen angle in degrees (default %(default)s)")
    ap.add_argument("--burin-noise", type=float, default=d.burin_noise,
                    help="hand-cut wobble amplitude in px (default %(default)s)")
    ap.add_argument("--no-vignette", action="store_true", help="disable the oval vignette")
    ap.add_argument("--seed", type=int, default=d.seed, help="noise seed (default %(default)s)")
    ap.add_argument("-q", "--quiet", action="store_true", help="suppress progress output")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    params = EngravingParams(
        work_dim=a.work_dim, line_period=a.line_period, warp_strength=a.warp_strength,
        shadow_lift=a.shadow_lift, crosshatch_threshold=a.crosshatch_threshold,
        deep_shadow_threshold=a.deep_shadow_threshold, bg_angle=a.bg_angle,
        primary_angle=a.primary_angle, burin_noise=a.burin_noise,
        vignette=not a.no_vignette, seed=a.seed)
    out = engrave_portrait(load_bgr(a.input), params, verbose=not a.quiet)
    if not cv2.imwrite(a.output, out):
        print(f"Could not write {a.output}", file=sys.stderr)
        return 1
    if not a.quiet:
        print(f"[mellan] wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
