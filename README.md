# MELLAN
Copperplate/Intaglio Portrait Engraving

`copperplate_engraving.py` turns a portrait photograph into a continuous,
relief-warped intaglio / banknote engraving: black ink lines on white paper,
diamond cross-hatching in the shadows, straight diagonal ruling behind the
figure and an oval vignette. It is named after the 17th-century engraver
Claude Mellan.

It does not use AI or neural networks. Its output is fully deterministic,
and it depends only on `numpy` and `opencv-python`. The sister project
[WARD](https://github.com/hamorjoshua/WARD) renders the inverse style: a
white-line woodcut / scratchboard print.

## Quick start

```bash
pip install -r requirements.txt
python copperplate_engraving.py portrait.jpg engraving.png
```

For a sharper print with the same line pattern, keep the working size fixed
and choose **2× Print** in the app, or use

```bash
python copperplate_engraving.py portrait.jpg print.png --print-scale 2
```

Keep `engraving_core.py` beside `copperplate_engraving.py`. Both files are bundled
into the offline app.

## Options

| Flag | Default | What it does |
| :--- | :--- | :--- |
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
| `--no-auto-exposure` | off | Leave the input exposure alone before local tone mapping |
| `--full-image` | off | Process the whole photo without masking the backdrop |
| `--print-scale` | `1` | Render lines at 1× or 2× the working dimensions |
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

**Classic** uses an oval and light diagonal ruling. **Banknote** adds
fine lines and earlier cross-hatching. **Etching** uses heavier lines
on a plain rectangular sheet. Turn off *Oval vignette* to keep the corners
of a tightly cropped portrait. Set *Background ink* to zero for blank paper.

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
accounting for the area covered by their intersections. Fine creases,
highlights and a narrow silhouette line keep features clear against the
background ruling.

See [the algorithm guide](docs/ENGRAVING_ALGORITHMS.md) for the math and
background.

## Web app (installable PWA)

`web/` holds an installable, offline-capable web app for MELLAN. It runs **this
repository's own `copperplate_engraving.py`** in the browser via
[Pyodide](https://pyodide.org) (CPython, NumPy and OpenCV compiled to
WebAssembly), inside a Web Worker. The CLI and browser use the same
renderer. OpenCV versions can differ slightly in decoding and segmentation.

- Choose, take, drop, paste or share a photo. The worker reuses the prepared
  photo as you tune the print. Settings persist between visits.
- Hold to compare, inspect at 100%, then download or share the same lossless
  grayscale PNG used for the preview.
- Photos never leave the device. After the first visit (a one-time download
  of about 28 MB), the app works fully offline.
- Slider defaults are read from the Python dataclass, so the web app and
  the CLI cannot drift apart.

Build and run it locally:

```bash
python web/build.py                 # assembles _site/ (downloads pinned Pyodide once into .cache/)
python -m http.server -d _site 8000 # open http://localhost:8000
```

**Deploy:** `.github/workflows/pages.yml` runs the tests, builds `_site/` and
publishes it to GitHub Pages on every push to `main`. Enable it once under
Settings → Pages → Source: **GitHub Actions**. The app is then served at
`https://hamorjoshua.github.io/MELLAN/`.

| File | Role |
| :--- | :--- |
| `web/config.js` | App name, Python entry points and slider ranges (includes preset values) |
| `web/app.js` | UI: input, controls, preview, export, install and update prompts |
| `web/preview.js` | Reduces interference patterns when fine lines approach the display resolution |
| `web/worker.js` | Loads Pyodide and bridges to the Python pipeline |
| `web/sw.js` | Service worker: offline caches, update hand-off, share target |
| `web/build.py` | Assembles `_site/` and bundles Pyodide (wheels verified against its lock file) |
| `web/make_icons.py` | Regenerates the icons by running the pipeline on a lit sphere |

Keep `engraving_core.py`, `tests/browser.py` and the shared web files
(`app.js`, `preview.js`, `worker.js`, `sw.js`, `build.py`, `make_icons.py` and `styles.css`)
in sync between MELLAN and WARD.

## Tests

```bash
python -m unittest discover -s tests
```

After building, run the optional browser check with Python Playwright and
Chromium installed (`python tests/browser.py`). It checks both print scales,
switching photos mid-render, maximum size, and offline reload on a narrow
viewport. It starts a temporary loopback server.

## Getting the best results

Use a plain, contrasting backdrop and sculptural side-key lighting. A mid
or high resolution source of 800 px or more helps too. See §6 of the
design doc for details.
