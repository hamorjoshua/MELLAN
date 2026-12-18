#!/usr/bin/env python3
"""
MELLAN — deterministic copperplate / banknote portrait engraving.

Renders a portrait photograph as a continuous relief-warped intaglio
engraving: black ink lines on white paper, cross-hatched shadows, a straight
diagonal background ruling and an oval vignette.

The Mellan, Banknote and Etching techniques share a pressure-modulated
burin. Spiral traces a single expanding curve. Classic retains the earlier
three continuous screens.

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

from engraving_form import eye_detail, flow, impression
from engraving_core import (Laser, add_laser_args, laser_from_args, write_print, Photo, add_region_args, build_warp, coverage, estimate_foreground_mask,
                            gblur, load_bgr, load_photo, load_regions, prepare_photo,
                            print_bands, recover_tones, resize_to_work_dim, smoothstep,
                            subject_center, to_bgr, validate_controls)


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
    guided: bool = True             # local five-point face guidance
    paper: bool = False             # textured colour PNG
    technique: str = "mellan"
    print_scale: int = 1            # re-screen at 1x or 2x without changing the design
    denoise: bool = True            # adapt to sensor grain before recovering contrast
    midtones: float = 0.0           # darker to lighter, preserving black and white

    def validate(self):
        validate_controls(self)
        if not 0 <= self.shadow_lift <= 1:
            raise ValueError("shadow_lift must be in [0, 1]")
        if not 0 <= self.detail <= 2:
            raise ValueError("detail must be in [0, 2]")
        if self.technique not in ("mellan", "banknote", "etching", "classic", "spiral"):
            raise ValueError("Unknown technique")
        if self.technique == "spiral" and self.line_period < 1:
            raise ValueError("Spiral line spacing must be at least one pixel.")


def _plate_fields(photo, p):
    """Model broad planes separately from etched creases and point highlights."""
    y = photo.smooth
    balanced = recover_tones(photo, p.shadow_lift, p.detail, p.midtones)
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


def _pressure(phase, along, pitch, width):
    """Slow changes in hand pressure down each stroke, coherent across its width."""
    lane = np.floor(phase / pitch)
    run = along / pitch
    variation = np.sin(lane * 5.73 + run * 0.32) + 0.54*np.sin(lane * 2.41 - run * 0.59)
    weight = width * (1 - width)
    return phase + 0.033 * pitch * variation * weight, width + 0.105 * variation * weight


def _hatching(phase, along, pitch, width):
    """Stagger the ends of adjacent secondary cuts in lighter shadows."""
    lane = np.floor(phase / pitch)
    stagger = np.sin(lane*11.31 + along*(0.36/pitch))
    gate = smoothstep(-0.78, -0.18, stagger)
    width = width * (1 + (1 - smoothstep(0.04, 0.28, width)) * (gate*1.31 - 1))
    return _pressure(phase, along, pitch, width)


def _polish(darkness, warp, form, p):
    """Carry pressure a short distance along each local tangent, sparing features."""
    # Integrate the width on either side of a point along its local stroke.
    # Estimate the tangent in strips with a one-row derivative halo.
    h, w = darkness.shape
    t = np.deg2rad(p.primary_angle)
    offset = max(0.85, p.line_period * 0.42)
    result = np.empty_like(darkness)
    x = np.arange(w, dtype=np.float32)[None, :]
    for start in range(0, h, 128):
        stop = min(h, start + 128)
        top = max(0, start - 1)
        section = warp[top:stop+1]
        rows = slice(start-top, stop-top)
        dx = cv2.Sobel(section, cv2.CV_32F, 0, 1, scale=0.125)[rows] + np.float32(np.cos(t))
        dy = -cv2.Sobel(section, cv2.CV_32F, 1, 0, scale=0.125)[rows] - np.float32(np.sin(t))
        y = np.arange(start, stop, dtype=np.float32)[:, None]
        mid = darkness[start:stop]
        total = np.zeros_like(mid)
        for step in (-offset, offset):
            side = cv2.remap(darkness, x + dx*step, y + dy*step,
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            total += (side - mid) * (1 - smoothstep(0.05, 0.23, np.abs(side - mid)))
        result[start:stop] = mid + 0.32 * total
    focus = form.field("focus", darkness.shape)
    return result + focus*(darkness-result)


# Bound the temporary coordinate and tone arrays while sampling the spiral.
_SPIRAL_BATCH_SAMPLES = 256 * 1024


def _spiral(photo, p, darkness, crease, glint, vector, laser=None):
    """One Archimedean spiral. Sample pressure once along its centre, then
    offset both sides radially so adjacent turns always have a gap.
    """
    h, w = darkness.shape
    pitch = p.line_period
    cx, cy = subject_center(photo.fg), h * 0.5
    if p.vignette:
        ax, ay = w * 0.44, h * 0.47
    else:
        ax = ay = min(cx, w-cx, cy) * 0.98
    radius = np.sqrt(ax * ay)
    if radius <= 2 * pitch:
        raise ValueError("Spiral needs a larger working size or finer spacing.")
    # A fixed angular sampling per turn keeps opposing edges aligned.
    # Choose a step no larger than one design pixel at the outside edge.
    samples = max(64, int(np.ceil(2*np.pi*max(ax, ay))))
    turns = int(radius / pitch - 0.5)
    if turns * samples > 12000000 or max(turns, samples+1) >= 32767:
        raise ValueError("Spiral is too dense. Increase the line spacing.")
    fraction = np.arange(samples, dtype=np.float32) / samples
    theta = fraction * (2*np.pi) + np.deg2rad(np.float32(p.primary_angle))
    dx = np.cos(theta) * np.float32(ax / radius)
    dy = np.sin(theta) * np.float32(ay / radius)

    def half_width(r):
        px, py = cx - 0.5 + r * dx, cy - 0.5 + r * dy

        def read(field):
            return cv2.remap(field, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        value = read(darkness)
        value += (1-value)*read(crease)*0.85
        value *= 1 - read(glint)*0.88
        if p.isolate:
            fg = read(photo.fg)
            value = value * fg + (1 - fg) * p.bg_density
        half = pitch * (0.035 + np.clip(value*0.51, 0, 0.43))
        half *= smoothstep(0, pitch, r) * smoothstep(0, pitch, turns*pitch-r)
        return half

    if vector:
        # Lay out the outward and returning edges in one contiguous polygon.
        count = turns * samples
        outline = np.empty((2*count, 2), np.float32)
        outer = outline[:count].reshape(turns, samples, 2)
        inner = outline[count:][::-1].reshape(turns, samples, 2)
    else:
        widths = np.empty((turns, samples + 1), np.float32)

    batch = max(1, _SPIRAL_BATCH_SAMPLES // samples)
    for start in range(0, turns, batch):
        end = min(start + batch, turns)
        r = (np.arange(start, end, dtype=np.float32)[:, None] + fraction) * pitch
        half = half_width(r)
        if vector:
            for edge, rad in ((outer, r+half), (inner, r-half)):
                edge[start:end, :, 0] = cx + dx*rad
                edge[start:end, :, 1] = cy + dy*rad
        else:
            widths[start:end, :-1] = half * (2 / pitch)

    if vector:
        from engraving_svg import svg_polygons

        polygon = cv2.approxPolyDP(outline, min(0.055, pitch*0.009), True).reshape(-1, 2)
        return svg_polygons((h, w), [np.rint(polygon * 20).astype(np.int32)])

    # Interpolate across the seam into the first sample of the next turn.
    widths[:-1, -1] = widths[1:, 0]
    widths[-1, -1] = 0
    wx, wy = np.float32(radius / ax), np.float32(radius / ay)
    start = np.deg2rad(np.float32(p.primary_angle))

    def paint(band):
        x = (band.x + 0.5 - cx) * wx
        y = (band.y + 0.5 - cy) * wy
        r = np.hypot(x, y)
        a = np.arctan2(y, x)
        fraction = ((a - start) / (2*np.pi)) % 1
        turn = np.floor(r / pitch - fraction + 0.5)
        width = band.printable(cv2.remap(widths, fraction * samples, turn, cv2.INTER_LINEAR), pitch)
        distance = 2 * np.abs(r / pitch - fraction - turn)
        gradient = np.hypot(wx*np.cos(a), wy*np.sin(a))
        return 1 - coverage(distance, width, 2*gradient / (pitch*band.scale))

    return print_bands((h, w), p.print_scale, paint, laser=laser)


def engrave_portrait(img_bgr: np.ndarray, p: EngravingParams, verbose: bool = False,
                     *, prepared: Photo | None = None,
                     regions=None, vector: bool = False,
                     laser: Laser | None = None) -> np.ndarray | bytes:
    p.validate()
    if p.technique == "spiral" and regions:
        raise ValueError("Spiral uses a single line. Remove the regional masks.")
    t0 = time.time()
    photo = prepared or prepare_photo(
        img_bgr, p.work_dim, p.isolate, p.auto_exposure, p.guided and p.technique != "classic", p.denoise)
    h, w = photo.gray.shape
    if verbose:
        print(f"[mellan] {w}x{h} mask done ({time.time() - t0:.2f}s)")

    darkness, crease, glint = _plate_fields(photo, p)
    classic = p.technique == "classic"
    spiral = p.technique == "spiral"
    form = None if classic or (spiral and not p.guided) else photo.form(p.guided)
    if form is not None and form.points is not None:
        eyes = form.field("eyes", (h, w))
        accent = eye_detail(photo, form)
        ink = 1 - smoothstep(0.09, 0.37, photo.gray + 0.06*accent)
        crease = np.maximum(crease, ink*eyes)
        glint = np.maximum(glint, eyes*smoothstep(0.60, 0.89, photo.gray))
        del ink, accent, eyes
    if spiral:
        out = _spiral(photo, p, darkness, crease, glint, vector, laser)
        if laser is not None or vector or not p.paper:
            return out
        return impression(out, p.seed, p.print_scale, wood=False)

    warp = build_warp(photo, p.warp_strength, p.burin_noise, np.random.default_rng(p.seed))
    if not classic:
        warp *= 0.44
        warp += flow(form, (h, w), p.primary_angle, p.warp_strength)
        darkness = _polish(darkness, warp, form, p)
        secondary = flow(form, (h, w), p.secondary_angle, p.warp_strength)
    # No contour at the silhouette: the change of tone and line direction
    # between the figure and the background ruling carries the edge.
    center_x = subject_center(photo.fg) if p.vignette else w / 2
    density = np.clip(np.float32(p.bg_density), 0, 1)
    softness = max(p.aa / 0.14, 0.1)

    def paint(band):
        bend = band.sample(warp)
        tone = band.sample(darkness)
        first, cross, deep = screen_widths(tone, p.crosshatch_threshold,
                                          p.deep_shadow_threshold)
        if classic:
            shade = -0.56*bend
            tool = None
        else:
            hair, cloth = band.proxy(form.hair), band.proxy(form.cloth)
            eyes = band.proxy(form.eyes)
            material = np.maximum(hair, cloth)
            # Let a single swelling line carry the flesh tones. Keep
            # intersections for deeper planes, hair and the weave of fabric.
            target = 1 - (1-first)*(1-cross)*(1-deep)
            if p.technique == "mellan":
                cross *= 0.21 + 0.63*material
                cross += (target - cross) * material * 0.39 * smoothstep(0.31, 0.69, tone)
                # Let the lightest planes breathe between long burin cuts.
                target *= 0.14 + 0.86*smoothstep(0.03, 0.26, target)
                deep *= 0.22*material
                cross = np.minimum(target * 0.84, cross)
            elif p.technique == "etching":
                deep *= 0.62
            cross *= 1-eyes
            deep *= 1-eyes
            first = np.clip(1 - (1-target)/((1-cross)*(1-deep)), 0, 0.95)
            shade = -0.88*bend + 0.92*band.sample(secondary)
            tool = _pressure
        layers = ((p.primary_angle, 1.00, bend, first),
                  (p.secondary_angle, 1.08, shade, cross),
                  (p.tertiary_angle, 1.15, 0.42*bend, deep))
        paper = 1.0
        for angle, mult, phase, width in layers:
            if np.any(width):
                nib = _hatching if not classic and mult != 1 else tool
                paper = paper * (1 - band.screen(angle, p.line_period * mult,
                                                 phase, width, softness, tool=nib))
        if p.technique == "banknote" and np.any(cross):
            # Intersect two narrow half-period-shifted screens. Each dark
            # lozenge sits in an open cell, including inside a rotated mask.
            dot = 0.17 * smoothstep(0.075, 0.31, cross)
            def gap(phase, along, pitch, width):
                return phase + 0.5*pitch, width
            a = band.screen(p.primary_angle, p.line_period, bend, dot, tool=gap)
            b = band.screen(p.secondary_angle, p.line_period*1.08, shade, dot, tool=gap)
            paper *= 1 - a*b
        paper *= 1 - 0.86 * band.sample(crease)
        paper += (1 - paper) * band.sample(glint) * 0.86

        fg = band.sample(photo.fg)
        if p.isolate and density > 0:
            background = 1 - band.screen(p.bg_angle, p.line_period * 1.45, 0, density,
                                         softness, background=True)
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

    out = print_bands((h, w), p.print_scale, paint, regions=regions, vector=vector, laser=laser)
    if verbose:
        print(f"[mellan] engraving done ({time.time() - t0:.2f}s)")
    if laser is not None or vector or not p.paper:
        return out
    return impression(out, p.seed, p.print_scale, wood=False)


# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv=None) -> argparse.Namespace:
    d = EngravingParams()
    ap = argparse.ArgumentParser(
        description="MELLAN: deterministic copperplate / banknote portrait engraving.")
    ap.add_argument("input", help="input portrait image")
    ap.add_argument("output", help="output PNG or SVG path")
    add_region_args(ap)
    add_laser_args(ap)
    ap.add_argument("--no-guidance", action="store_true", help="disable local face detection")
    ap.add_argument("--paper", action="store_true", help="simulate ink and paper in the raster output")
    ap.add_argument("--technique", choices=("mellan", "banknote", "etching", "spiral", "classic"),
                    default=d.technique, help="copperplate technique")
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
    ap.add_argument("--midtones", type=float, default=d.midtones,
                    help="darken or lighten midtones (-1 to 1)")
    ap.add_argument("--no-denoise", action="store_true", help="skip adaptive grain reduction")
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
        guided=not a.no_guidance, paper=a.paper, technique=a.technique,
        auto_exposure=not a.no_auto_exposure, denoise=not a.no_denoise, midtones=a.midtones)
    vector = Path(a.output).suffix.lower() == ".svg"
    try:
        laser = laser_from_args(a)
        out = engrave_portrait(
            load_photo(a.input), params, verbose=not a.quiet, regions=load_regions(a),
            vector=vector, laser=laser)
        write_print(a.output, out, laser)
    except (ValueError, OSError, cv2.error) as exc:
        print(exc, file=sys.stderr)
        return 1
    if not a.quiet:
        print(f"[mellan] wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
