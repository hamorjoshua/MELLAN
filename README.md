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
  but it is passed as a mask. Only the top rows and the *upper* side strips
  are hard background. The lower side strips and the bottom rows are
  "probable background". Portraits are usually cropped through the torso, so
  a plain rectangle teaches GrabCut that a dark coat touching the frame edge
  is background colour.
- **Mask cleanup:** after the 7×7 closing, interior holes are filled and
  specks smaller than 2 % of the frame are dropped. If GrabCut fails, a
  centred ellipse is used instead.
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
