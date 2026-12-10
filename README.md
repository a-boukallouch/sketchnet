# SketchNet — recognising hand-drawn sketches

A small convolutional neural network, written in PyTorch, that recognises sketches from
Google's [Quick, Draw!](https://quickdraw.withgoogle.com/data) dataset in 12 categories
(airplane, bicycle, car, cat, dog, fish, flower, house, star, sun, tree, umbrella).
The trained network is then rewritten in plain JavaScript and runs in a single HTML page,
with no server and no library: open `web/index.html` and draw.

![demo page](docs/site.png)

## Results

Measured once, at the end, on a held-out test set of 3,600 sketches (300 per category) that
was never used for training or for choosing the model.

| Model | Validation | Test | Top-3 |
|---|---|---|---|
| **Trained from scratch (kept)** | **90.6 %** | **90.7 %** | **97.4 %** |
| With transfer learning | 87.8 % | 89.1 % | 96.8 % |

2,000 sketches per category, split 70 / 15 / 15, seed 0, 25 epochs, about 2 minutes on a CPU.
With roughly 3,600 test sketches the uncertainty is about ±0.5 point.

**Transfer learning only helps when data is scarce.** Pre-training the network on the 333
other Quick, Draw! categories (100 sketches each, our 12 categories excluded) and fine-tuning
it gives:

| Sketches per category | From scratch | With transfer |
|---|---|---|
| 100 | 83.9 % | 88.3 % (+4.4) |
| 2,000 | 90.7 % | 89.1 % (−1.6) |

With 2,000 sketches per category the network has enough data on its own, so the model trained
from scratch was kept. The choice was made on the validation set, not on the test set.

**Where it fails.** The weakest classes are cat and dog (78 % each), and most of their errors
are each other. Many misclassified sketches are hard to recognise for a human too.

| Learning curves | Confusion matrix |
|---|---|
| ![curves](docs/courbes.jpg) | ![confusion](docs/confusion.jpg) |

![errors](docs/erreurs.jpg)

## Reproduce

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python scripts/download_data.py --source full --per-class 2000   # 12 categories, ~19 MB
python -m sketchnet.train                                        # writes outputs/sketchnet.pt
python -m sketchnet.evaluate                                     # test metrics and figures
python -m sketchnet.export_web                                   # builds web/index.html
```

`download_data.py` only requests the first bytes of each Google file (HTTP range request), so it
does not download the full 100 MB files. A trained model is already included in `outputs/`, so
`evaluate` and `export_web` also work without training.

Transfer learning experiment (note that it overwrites `outputs/sketchnet.pt`):

```bash
python scripts/download_data.py --pretraining    # 345 categories, 100 sketches each (14 MB)
python -m sketchnet.pretrain                     # writes outputs/pretrained.pt, without the last layer
python -m sketchnet.train --preentraine
```

Other options: `python -m sketchnet.train --help` (epochs, batch size, learning rate, seed,
`--sans-augmentation` to turn data augmentation off).

## How it works

**Preprocessing** (NumPy, no loops). Each 28×28 sketch is cropped to its bounding box, rescaled,
centred, and its stroke is thickened (dilation with `np.maximum` on shifted slices).

**Data split.** Stratified train / validation / test split with a fixed seed. No sketch appears
in two sets. The test set is only opened at the very end.

**Model** (`SketchCNN`, 98,700 parameters).

```
input 1×28×28
conv 3×3, 16 → ReLU → max-pool 2      16×14×14
conv 3×3, 32 → ReLU → max-pool 2      32×7×7
conv 3×3, 64 → ReLU → max-pool 2      64×3×3 = 576
fully connected 576 → 128 → ReLU → dropout 0.3
fully connected 128 → 12              logits
```

**Training.** AdamW, one-cycle learning-rate schedule, cross-entropy with label smoothing 0.05,
batch size 64. The best model on the validation set is kept (not the last one). Fixed seeds and
deterministic algorithms make runs reproducible.

**Data augmentation** (training set only). Every sketch in a batch gets its own random rotation
(±15°), scale (0.85–1.15), shear and translation, combined into one affine transform
(`affine_grid` + `grid_sample`, a single interpolation), and one sketch in three has its stroke
thickened.

**Evaluation.** Accuracy, top-3 accuracy, per-class accuracy, confusion matrix, and a look at the
misclassified sketches.

**Transfer learning.** The convolutional body is pre-trained on 333 other categories, then
reloaded with `load_state_dict(strict=False)` with a new last layer. The body learns ten times
more slowly than the new layer, so it does not forget what it learned.

**Running in the browser.** The weights are stored in the page as base64 (`float32`, little-endian).
`web/reseau.js` rewrites the convolutions, pooling and dense layers by hand. To prove the
rewrite is exact, the page recomputes six test sketches on load and compares them with the
probabilities computed by PyTorch: the maximum difference is about 2·10⁻⁷. The page also has a
photo mode: a photo's edges are turned into a sketch by a JavaScript port of
[Pinceau](https://github.com/a-boukallouch/pinceau) and sent to the same network. It often fails
on photos, which is expected: the network has only ever seen quick hand-made sketches
(distribution shift).

## Code layout

| Path | Content |
|---|---|
| `src/sketchnet/preprocess.py` | Normalisation of a sketch |
| `src/sketchnet/data.py` | Loading, train / val / test split, augmentation, pre-training data |
| `src/sketchnet/model.py` | `SketchCNN` (and a first multilayer perceptron) |
| `src/sketchnet/train.py` | Training loop |
| `src/sketchnet/evaluate.py` | Test metrics and figures |
| `src/sketchnet/pretrain.py` | Pre-training for transfer learning |
| `src/sketchnet/export_web.py` | Builds the single-file web page |
| `web/reseau.js` | The network in JavaScript |
| `scripts/download_data.py` | Downloads the data |
| `outputs/` | Trained models, metrics, learning history |

Code comments are in French.

## Data

Quick, Draw! dataset by Google Creative Lab, licensed under CC BY 4.0. The data is not stored in
this repository; `scripts/download_data.py` downloads it.

Author: Amine Boukallouch.
