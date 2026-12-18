# MELLAN
Copperplate/Intaglio Portrait Engraving

`copperplate_engraving.py` turns a portrait photograph into a continuous,
relief-warped intaglio / banknote engraving: black ink lines on white paper,
diamond cross-hatching in the shadows, straight diagonal ruling behind the
figure and an oval vignette. It is named after the 17th-century engraver
Claude Mellan.

The strokes are generated procedurally. By default, a bundled 233 kB
[YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
neural network locates five facial landmarks on the device. Turn off
**Follow face contours** under Advanced or pass `--no-guidance` to skip
the detector. The app uses the photograph for all tones and facial
detail. It never uploads a photo or stores landmarks.

[Compare the new and Classic prints](docs/PROOFS.md).

The sister project
[WARD](https://github.com/hamorjoshua/WARD) renders the inverse style: a
white-line woodcut / scratchboard print.

## Quick start

[Open the MELLAN studio](https://hamorjoshua.github.io/MELLAN/) to engrave a photo in your browser. To run the renderer locally:

```bash
pip install -r requirements.txt
python copperplate_engraving.py portrait.jpg engraving.png
```

For a sharper print with the same line pattern, keep the working size fixed
and choose **2× Print** in the app, or use

```bash
python copperplate_engraving.py portrait.jpg print.png --print-scale 2
```

For a scalable print, choose **Download SVG** or give the CLI an
`.svg` output path. The file contains black ink outlines and a white
page. It preserves cutouts and variable widths. Pen plotters will
follow both edges of a stroke. The PNG scale setting has no effect on SVG.

```bash
python copperplate_engraving.py portrait.jpg print.svg
```

Keep `engraving_core.py`, `engraving_form.py`, `engraving_svg.py` and
the `models/` folder alongside the renderer. The Python packages are
NumPy and OpenCV. Without usable landmarks, local direction follows
the photograph’s edges and broad lighting.

For a laser printer, choose **Printer → Laser** and a print size in the
app, or pass `--laser` with the long edge in inches. The PNG is pure
black and white at the printer's 600 dpi. Lines and gaps too fine for
toner widen to a printable width or drop out. Print it at 100% (actual
size), not fit to page. If your printer prints light, choose **Darker**
(`--laser-tone darker`). Choose **Lighter** if dark areas fill in.

```bash
python copperplate_engraving.py portrait.jpg laser.png --laser 6
```

Choose **Ink and paper** or use `--paper` for a textured colour PNG.
The default raster stays 8-bit grayscale. The Python renderer returns
a BGR array when paper is enabled. SVG always preserves the clean ink
geometry, so a single set of controls can produce both masters.

## Adjusting a portrait

Use **Split** to compare the original on the left with the print on the
right. Drag the divider or use the arrow keys. Shift moves it in larger
steps. At **100%**, drag the print to check the eyes and hair.

- If cheeks or clothing lose detail in solid ink, raise **Midtones**.
  Lower it if the face looks washed out. Start with ±0.2. This setting
  carries across styles and affects both PNG and SVG.
- **Advanced → Reduce photo noise** checks for grain before enhancing
  detail. Turn it off for deliberately grainy scans or fine textures
  the filter smooths too much.
- Use **Undo** and **Redo** for settings, style changes, masks and resets.
  Ctrl/⌘ Z undoes the last edit. Add Shift to redo. Up to 30 edits and
  six distinct masks stay in memory for the current photo.

## Local line direction and spacing

Open **Region masks** after choosing a photo. Load grayscale masks
that match the crop and orientation of the portrait. White selects
a region, black leaves the lines alone and gray blends. Use a narrow
feather along edges. **Reset all** clears masks. Undo can recover them
until the edit leaves history, you open a new photo or you reload the app.

```bash
python copperplate_engraving.py portrait.jpg print.svg \
  --mask-hair hair.png --hair-angle -55 --hair-spacing 0.75 \
  --mask-clothing coat.png --clothing-angle 30 --clothing-spacing 1.3
```

Rotation is relative to the global line angle. Spacing accepts 0.5–2
times the global period. Use `--mask-skin`, `--skin-angle` and
`--skin-spacing` for skin. The default skin settings protect the
original lines wherever masks overlap. Skin takes precedence over hair,
then clothing. All three masks are optional and independent of the
silhouette supplied by a transparent photo.

## Options

| Flag | Default | What it does |
| :--- | :--- | :--- |
| `--no-guidance` | off | Skip the local face detector |
| `--paper` | off | Render a colour ink and paper proof for raster output |
| `--technique` | `mellan` | Choose `mellan`, `banknote`, `etching`, `spiral` or `classic` |
| `--work-dim` | `1600` | Longest edge before print scaling, in px |
| `--line-period` | `7.0` | Primary line spacing in px. Higher means bolder, lower means finer |
| `--warp-strength` | `18.0` | How strongly the lines bend over the facial relief (px) |
| `--shadow-lift` | `0.45` | Local tone recovery that opens up dark cheeks and clothing |
| `--crosshatch-threshold` | `0.56` | Darkness where the +54° cross-hatch screen starts |
| `--deep-shadow-threshold` | `0.76` | Darkness where the −62° third screen starts |
| `--primary-angle` | `-7` | Angle of the main tonal screen (degrees) |
| `--bg-angle` | `-34` | Angle of the straight background ruling (degrees) |
| `--burin-noise` | `1.2` | Hand-cut wobble amplitude (px) |
| `--no-vignette` | off | Keep the full rectangle instead of the oval |
| `--bg-density` | `0.13` | Ink fraction for background ruling. Set to zero for plain paper |
| `--detail` | `1.0` | Contrast of fine features, glints and creases (0–2) |
| `--midtones` | `0` | Darken (−1) or lighten (+1) intermediate tones |
| `--no-denoise` | off | Skip adaptive grain reduction |
| `--no-auto-exposure` | off | Leave the input exposure alone before local tone mapping |
| `--full-image` | off | Process the whole photo without masking the backdrop |
| `--print-scale` | `1` | Render lines at 1× or 2× the working dimensions |
| `--laser` | off | Black-and-white PNG for a laser printer, this many inches on the long edge |
| `--laser-dpi` | `600` | Printer resolution for `--laser` |
| `--laser-tone` | `normal` | `lighter` or `darker` lines for printers that print heavy or light |
| `--seed` | `7` | Seed for the burin-noise field |
| `-q` | off | Quiet: no progress output |

You can also use it as a library:

```python
import cv2
from copperplate_engraving import EngravingParams, engrave_portrait, load_bgr

out = engrave_portrait(load_bgr("portrait.jpg"), EngravingParams(line_period=6.0))
cv2.imwrite("engraving.png", out)
```

## Reference test case

`examples/obama.jpg` is the reference portrait. It is the 2009 official
portrait of Barack Obama by Pete Souza, a White House photograph and a US
federal government work in the public domain. `examples/obama_copperplate.png` is its
render at default settings:

```bash
python copperplate_engraving.py examples/obama.jpg examples/obama_copperplate.png
```

<p align="center">
  <img src="examples/obama.jpg" width="32%" alt="Reference portrait">
  <img src="examples/obama_copperplate.png" width="32%" alt="Rendered output">
</p>

`tests/test_example.py` runs the pipeline on this photo. It checks that the
grey backdrop is masked out while the face, shirt and dark suit (which runs
off the frame edges) stay in the figure, and it checks the ink coverage of
the render.

## Choosing a print

**Mellan** uses long swelling lines and light secondary hatching.
**Banknote** adds close-set crossings and tiny lozenges in darker cells.
**Etching** uses coarser lines on a rectangular page. **Classic** keeps
the original three screens. The app presets also adjust spacing and tone.
The CLI technique switch leaves those controls independent.

**Spiral** draws one expanding variable-width line. Keep the oval for
portraits or switch it off for an inscribed circle. The app pauses local
masks while using Spiral and restores them on leaving it. The CLI rejects
masks in this mode. The SVG contains one closed outline of the entire
ribbon. A pen plotter will trace its two edges.

```bash
python copperplate_engraving.py portrait.jpg spiral.svg --technique spiral --line-period 6 --bg-density 0.065
```

**Isolate subject** uses GrabCut for opaque photographs. It can pick up
parts of a complex background. Turn it off to keep the scene or supply a
transparent PNG to use its alpha channel as an exact mask. In Python use
`load_photo` for cutouts. The older `load_bgr` helper flattens them on white.

**Working size** controls how many lines fit in the portrait. **2× Print**
keeps that composition, sampling the line geometry at twice the resolution
on both axes. The default 1600 px design produces a 3200 px print. The web
app supports up to 4800 px on the long edge. Large exports need more memory.
The extra pixels sharpen the strokes without inventing photographic detail.

## How it works

The shared engine estimates exposure and illumination from the selected
subject. It limits contrast recovery on nearly flat inputs. The relief,
curvature and seeded wobble shape the screens. Thin lines and gaps use
subpixel coverage at the final output resolution.

MELLAN shares ink between the primary lines and two shadow screens,
accounting for the area covered by their intersections. Fine creases
and highlights keep features clear. No outline is drawn around the
figure: its tones and the change of line direction against the
background ruling carry the edge. The oval follows the subject horizontally within a
45–55% range to preserve the margins.

See [the algorithm guide](docs/ENGRAVING_ALGORITHMS.md) for the math and
background.

## Web app (installable PWA)

`web/` holds an installable, offline-capable web app for MELLAN. It runs **this
repository's own `copperplate_engraving.py`** in the browser via
[Pyodide](https://pyodide.org) (CPython, NumPy and OpenCV compiled to
WebAssembly), inside a Web Worker. The CLI and browser use the same
renderer. OpenCV versions can differ slightly in decoding and segmentation.

- Choose, take, drop, paste or share a photo. The worker reuses the prepared
  photo as you tune the print. Global settings persist between visits.
- Drag a slider for a half-size preview. Release it for the selected
  print size. Use **Hold original** for a quick look at the photo.
- Download a grayscale PNG or vector SVG. PNG compression runs only
  when you download or share a PNG.
- Photos never leave the device. After the first visit (a one-time download
  of about 28 MB), the app works fully offline.
- Slider defaults are read from the Python dataclass, so the web app and
  the CLI cannot drift apart.

Build and run it locally:

```bash
python web/build.py                 # assembles _site/ (downloads pinned Pyodide once into .cache/)
python -m http.server -d _site 8000 # open http://localhost:8000
```

Pull requests targeting `main` run the Python tests, build the web app and
exercise the studio in Chromium, including an offline reload and export.
Pushes to `main` also publish the build to GitHub Pages. Enable it once under
Settings → Pages → Source: **GitHub Actions**. The app is then served at
`https://hamorjoshua.github.io/MELLAN/`.

| File | Role |
| :--- | :--- |
| `web/config.js` | App name, Python entry points and slider ranges (includes preset values) |
| `web/app.js` | UI: input, controls, preview, export, install and update prompts |
| `web/preview.js` | Reduces interference patterns when fine lines approach the display resolution |
| `web/worker.js` and `web/engine.py` | Load Pyodide, cache prepared photos and handle export requests |
| `web/regions.js` | Reads local grayscale masks and builds their controls |
| `engraving_svg.py` | Traces ink boundaries into closed SVG paths |
| `web/sw.js` | Service worker: offline caches, update hand-off, share target |
| `web/build.py` | Assembles `_site/` and bundles Pyodide (wheels verified against its lock file) |
| `web/make_icons.py` | Regenerates the icons by running the pipeline on a lit sphere |

### Shared code

WARD is the source for the common engine, SVG exporter, algorithm guide,
web template, worker, controls and shared tests. The app-specific renderer,
configuration, manifest and artwork stay in each repository. MELLAN
includes a snapshot with a WARD commit and per-file SHA-256 hashes.
Its build and test suite check the snapshot without contacting GitHub.

Make common edits in WARD. From a MELLAN checkout, run
`python sync_shared.py --update` to pull the shared files from WARD main,
or `python sync_shared.py --from-repo ../WARD` to use a local commit.
Review the diff and run the tests before merging. A change in WARD
alone cannot silently change an existing MELLAN release.

The [historical print benchmark](https://github.com/hamorjoshua/WARD/tree/main/benchmarks)
in WARD compares both engines with nine open-access Cleveland Museum of
Art scans. Its downloads are separate from the PWA.

## Tests

```bash
python -m unittest discover -s tests
```

After building, run the optional browser check with Python Playwright and
Chromium installed (`python tests/browser.py`). It checks SVG fidelity, region boundaries,
slider previews, both print scales, photo replacement, maximum size and
offline reload on a narrow viewport. It starts a temporary loopback server.

## Getting the best results

Use a plain, contrasting backdrop and sculptural side-key lighting. A mid
or high resolution source of 800 px or more helps too. See §6 of the
design doc for details.
