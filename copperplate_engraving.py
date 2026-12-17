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
from pathlib import Path

import cv2
import numpy as np

from engraving_core import (Photo, add_region_args, build_warp, estimate_foreground_mask,
                            gblur, load_bgr, load_photo, load_regions, prepare_photo,
                            print_bands, recover_tones, resize_to_work_dim, smoothstep, subject_center, to_bgr)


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
    aa: float = 0.14                  # edge softness (0.14 = one output pixel)
    vignette: bool = True
    seed: int = 7
    bg_density: float = 0.13        # fraction of background filled with ink
    detail: float = 1.0             # local contrast and feature emphasis
    auto_exposure: bool = True      # restore dim or washed-out source tones
    isolate: bool = True            # separate the figure from the backdrop
    print_scale: int = 1            # re-screen at 1x or 2x without changing the design


def _plate_fields(photo, p):
    """Model broad planes separately from etched creases and point highlights."""
    y = photo.smooth
    balanced = recover_tones(photo, p.shadow_lift, p.detail)
    balanced = np.power(balanced, 1.0 - 0.40 * p.shadow_lift)
    fine = gblur(photo.gray, 0.85)
    relief = fine - gblur(y, 3.2) + 0.45 * (y - gblur(y, 7.0))
    balanced = np.clip(balanced + p.detail * 0.52 * relief, 0, 1)
    darkness = (1.0 - balanced) * 0.90

    # A dark line on the shadow side of a feature, relief on the lit side.
    # Keep midtone planes clean rather than overlaying a continuous grey wash.
    crease = smoothstep(0.034, 0.17, -relief * p.detail)
    glint = smoothstep(0.045, 0.21, relief * p.detail)
    glint = np.maximum(glint, smoothstep(0.86, 0.98, photo.gray))
    return darkness, crease, glint


def screen_widths(darkness, cross_from, deep_from):
    """Share ink across screens without a sudden jump in density at either gate."""
    def gate(start):
        return np.clip((darkness - start) / max(0.90 - start, 1e-3), 0, 1)

    target = np.clip((darkness - 0.025) / 0.875, 0, 1) * 0.93
    # Redistribute ink from the primary line to diamonds progressively.
    # Multiplying paper fractions models the area left open at crossings.
    cross = gate(cross_from) * 0.54
    deep = gate(deep_from) * 0.46
    primary = np.clip(1 - (1 - target) / ((1 - cross) * (1 - deep)), 0, 0.76)
    return primary, cross, deep


def engrave_portrait(img_bgr: np.ndarray, p: EngravingParams, verbose: bool = False,
                     *, prepared: Photo | None = None,
                     regions=None, vector: bool = False) -> np.ndarray | bytes:
    if p.work_dim <= 0 or p.line_period <= 0:
        raise ValueError("work_dim and line_period must be positive")
    if not 0 <= p.shadow_lift <= 1:
        raise ValueError("shadow_lift must be in [0, 1]")
    t0 = time.time()
    rng = np.random.default_rng(p.seed)
    photo = prepared or prepare_photo(img_bgr, p.work_dim, p.isolate, p.auto_exposure)
    h, w = photo.gray.shape
    if verbose:
        print(f"[mellan] {w}x{h} mask done ({time.time() - t0:.2f}s)")

    darkness, crease, glint = _plate_fields(photo, p)
    warp = build_warp(photo, p.warp_strength, p.burin_noise, rng)
    # The key line and a narrow margin of paper separate the two directions
    # of cutting at the silhouette, even for a pale shirt on a light wall.
    edge = gblur(photo.fg, 3.0)
    center_x = subject_center(photo.fg) if p.vignette else w / 2
    density = np.clip(np.float32(p.bg_density), 0, 1)
    softness = max(p.aa / 0.14, 0.1)

    def paint(band):
        bend = band.sample(warp)
        widths = screen_widths(band.sample(darkness), p.crosshatch_threshold,
                               p.deep_shadow_threshold)
        layers = ((p.primary_angle, 1.00, 1.0), (p.secondary_angle, 1.08, -0.56),
                  (p.tertiary_angle, 1.15, 0.42))
        paper = 1.0
        for (angle, mult, direction), width in zip(layers, widths):
            if np.any(width):
                paper = paper * (1 - band.screen(angle, p.line_period * mult,
                                                 direction * bend, width, softness))
        paper *= 1 - 0.86 * band.sample(crease)
        paper += (1 - paper) * band.sample(glint) * 0.86

        fg = band.sample(photo.fg)
        border = band.sample(edge)
        key = smoothstep(0.15, 0.42, fg - border)
        paper *= 1 - key * 0.86
        if p.isolate and density > 0:
            ruling = band.screen(p.bg_angle, p.line_period * 1.45, 0, density, softness, background=True)
            background = 1 - ruling * (1 - smoothstep(0.07, 0.40, border))
        else:
            background = 1.0
        canvas = fg * paper + (1 - fg) * background

        if p.vignette:
            ax, ay = 0.44 * w, 0.47 * h
            x = (band.x + 0.5 - center_x) / ax
            y = (band.y + 0.5 - 0.5 * h) / ay
            distance = (1 - np.sqrt(x * x + y * y)) * min(ax, ay)
            inside = np.clip(distance * band.scale + 0.5, 0, 1)
            canvas = 1 - (1 - canvas) * inside
        return canvas

    out = print_bands((h, w), p.print_scale, paint, regions=regions, vector=vector)
    if verbose:
        print(f"[mellan] engraving done ({time.time() - t0:.2f}s)")
    return out


# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv=None) -> argparse.Namespace:
    d = EngravingParams()
    ap = argparse.ArgumentParser(
        description="MELLAN: deterministic copperplate / banknote portrait engraving.")
    ap.add_argument("input", help="input portrait image")
    ap.add_argument("output", help="output PNG or SVG path")
    add_region_args(ap)
    ap.add_argument("--work-dim", type=int, default=d.work_dim,
                    help="longest edge before print scaling (default %(default)s)")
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
    ap.add_argument("--bg-density", type=float, default=d.bg_density,
                    help="fraction of background covered by ruling (0 for blank paper)")
    ap.add_argument("--detail", type=float, default=d.detail,
                    help="local contrast and feature emphasis (0 to 2)")
    ap.add_argument("--no-auto-exposure", action="store_true", help="preserve the source exposure")
    ap.add_argument("--full-image", action="store_true", help="skip subject isolation")
    ap.add_argument("--print-scale", type=int, choices=(1, 2), default=d.print_scale,
                    help="multiply output dimensions while keeping the same composition")
    ap.add_argument("-q", "--quiet", action="store_true", help="suppress progress output")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    params = EngravingParams(
        work_dim=a.work_dim, line_period=a.line_period, warp_strength=a.warp_strength,
        shadow_lift=a.shadow_lift, crosshatch_threshold=a.crosshatch_threshold,
        deep_shadow_threshold=a.deep_shadow_threshold, bg_angle=a.bg_angle,
        primary_angle=a.primary_angle, burin_noise=a.burin_noise,
        vignette=not a.no_vignette, seed=a.seed,
        bg_density=a.bg_density, detail=a.detail, isolate=not a.full_image, print_scale=a.print_scale,
        auto_exposure=not a.no_auto_exposure)
    vector = Path(a.output).suffix.lower() == ".svg"
    try:
        out = engrave_portrait(
            load_photo(a.input), params, verbose=not a.quiet, regions=load_regions(a), vector=vector)
        if vector:
            Path(a.output).write_bytes(out)
        elif not cv2.imwrite(a.output, out):
            raise OSError(f"Could not write {a.output}")
    except (ValueError, OSError, cv2.error) as exc:
        print(exc, file=sys.stderr)
        return 1
    if not a.quiet:
        print(f"[mellan] wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
