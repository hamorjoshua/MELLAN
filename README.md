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

A 1600 px render takes about 3 seconds on a laptop CPU.

## Options

| Flag | Default | What it does |
| :--- | :--- | :--- |
| `--work-dim` | `1600` | Longest edge of the working canvas (and output) in px |
| `--line-period` | `7.0` | Primary line spacing in px. Higher means bolder, lower means finer |
| `--warp-strength` | `18.0` | How strongly the lines bend over the facial relief (px) |
| `--shadow-lift` | `0.45` | Retinex blend that opens up dark cheeks and clothing |
| `--crosshatch-threshold` | `0.56` | Darkness where the +54° cross-hatch screen starts |
| `--deep-shadow-threshold` | `0.76` | Darkness where the −62° third screen starts |
| `--primary-angle` | `-7` | Angle of the main tonal screen (degrees) |
| `--bg-angle` | `-34` | Angle of the straight background ruling (degrees) |
| `--burin-noise` | `1.2` | Hand-cut wobble amplitude (px) |
| `--no-vignette` | off | Keep the full rectangle instead of the oval |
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

## How it works

Each tonal layer is a continuous *phase-modulated threshold screen*,
after Ostromoukhov's *Digital Facial Engraving* (SIGGRAPH 1999). It is not a
set of traced streamlines, so lines never break, fork or crowd together.

1. **Masking:** GrabCut on a 500 px proxy separates the figure from the
   background.
2. **Tone:** bilateral smoothing, then retinex shadow recovery, unsharp
   micro-contrast and a DoG crease map.
3. **Relief warp:** blurred luminance acts as a heightmap. A gentle
   parabolic arch and low-frequency burin noise are added to it.
4. **Screens:** three warped triangle-wave screens (−7°, +54°, −62°) are
   thresholded against darkness, a fourth unwarped screen rules the
   background, and an oval vignette clips the result.

For the full write-up, see
[`docs/ENGRAVING_ALGORITHMS.md`](docs/ENGRAVING_ALGORITHMS.md).

### Implementation notes (where the code refines the design doc)

- **GrabCut seeding:** the box is the documented `(0.05w, 0.03h, 0.90w, 0.96h)`,
  but it is passed as a mask. The top strip and the side strips beside the
  head (top 55 %) are hard background, so the backdrop colour model only
  learns the backdrop. Below shoulder height, an edge pixel is seeded as
  probable background only if its Lab colour is close to that backdrop;
  everything else starts as probable foreground. A dark suit cropped by the
  frame (as in the Obama reference) therefore stays in the figure, while a
  backdrop that brightens toward the bottom is
  still masked out. Interior holes are filled, and specks smaller than 2 %
  of the frame are dropped. If GrabCut fails, a centred ellipse is used.
- **Determinism:** OpenCV's global RNG, which GrabCut's k-means uses, is
  seeded before every call. Repeated renders in one process are therefore
  byte-identical.
- **Hairline fade:** a screen's coverage fades to zero as its width
  approaches zero. Gated layers therefore never leave grey seams at line
  centres.

## Tests

```bash
python -m unittest discover -s tests
```

## Getting the best results

Use a plain, contrasting backdrop and sculptural side-key lighting. A mid
or high resolution source of 800 px or more helps too. See §6 of the
design doc for details.
