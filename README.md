# Yorkie patch: a targeted adversarial patch for ImageNet classifiers

Trains a universal, circular adversarial patch that pushes pretrained ImageNet
classifiers toward class 187 ("Yorkshire terrier") when it is pasted onto a
photo. It follows the approach of Brown et al., *Adversarial Patch* (2017):
the patch is optimized under Expectation over Transformation (random position,
scale, rotation, brightness and noise) so it works wherever it lands.

This is a small digital-domain experiment on image classifiers, for learning
and research. Nothing here has been tested as a physical (printed) patch.

![best placements](preview_v2.png)

*Cherry-picked: the best of several placements per photo, scored on the two
models the patch was trained against (`best_preview_v2.py`).*

![random placements](eval_preview_v2.png)

*Random placements on held-out photos, all four models, failures included
(`eval_patch.py`). Note vgg16 and efficientnet_b0 mostly ignore the patch.*

The preview images contain sample photos from ImageNet, which has its own
terms of use; swap them out if you plan to reuse the repo commercially.

## Results (v2 patch, `yorkie_v2.png`)

Trained against **resnet50 + densenet121 only**, on ~900 photos, 15 short
epochs. Evaluated on 98 held-out photos, 5 random placements each, rotation
+/-30 degrees. Numbers are top-1 rate for "Yorkshire terrier" (clean baseline
is 0% for every model).

| patch width / image width | resnet50 | densenet121 | vgg16 (not trained on) | efficientnet_b0 (not trained on) |
|---|---|---|---|---|
| 0.2 | 0.0% | 0.0% | 0.0% | 0.0% |
| 0.3 | 70.4% | 76.1% | 11.2% | 0.0% |
| 0.4 | 99.8% | 96.5% | 29.2% | 2.2% |
| 0.5 | 97.1% | 93.9% | 33.3% | 8.8% |

Takeaways: it is very effective on the models it was trained against at 40%+
width, it does nothing at 20% width, and it transfers only weakly to models
that were not in the training ensemble. Training against more architectures
(the default `--models` list has four) is the main lever for transfer.
Full output: `eval_results_v2.txt`, `train_v2.log`.

## Setup

```
pip install -r requirements.txt   # use a CUDA build of torch for a GPU
```

Pretrained weights for the ensemble download automatically via torchvision on
first run (about 1 GB for four models).

## Training data

The training photos are not included. Use any folder of ordinary photos
(a few hundred to a few thousand is plenty; avoid images that already contain
Yorkshire terriers), for example a subset of ImageNet validation images or
Imagenette. Put them in `photos/` (searched recursively).

## Usage

Train (the settings used for v2):

```
python yorkie_patch.py --data photos --models resnet50,densenet121 --amp \
  --epochs 15 --iters 60 --bs 16 --latent-px 96 --patch-px 160 --img-size 320 \
  --out yorkie_v2.png
```

Useful options: `--models` (ensemble), `--latent-px` (optimize at a lower
resolution then upsample, for smoother patches), `--img-size` (train on larger
photos so finer detail matters), `--amp` (mixed precision), `--resume`
(continue from `<out>.pt`).

Evaluate on the held-out split (use the same `--seed` and `--img-size` as
training):

```
python eval_patch.py --patch yorkie_v2.png --data photos --models resnet50,densenet121 \
  --scales 0.3,0.4,0.5 --img-size 320
```

Export a 512px upscaled copy (`yorkie_v2_512.png`) and `preview.png`:
`python export_v2.py`. Cherry-picked grid (`best_preview_v2.png`):
`python best_preview_v2.py`.

## Files

- `yorkie_patch.py`: training script
- `eval_patch.py`: held-out evaluation and preview
- `export_v2.py`, `best_preview_v2.py`: 512px export and preview grids
- `preview_v2.png`, `eval_preview_v2.png`, `eval_results_v2.txt`,
  `train_v2.log`: results from the v2 run
- `yorkie_v2.png`, `yorkie_v2.png.pt`, `yorkie_v2_512.png`: the trained patch
  (the `.pt` is the raw optimized tensor for `--resume`)

## Limitations

White-box attack on specific models; weak transfer to unseen architectures;
digital only; the 0.2-width patch fails entirely; small training set and short
schedule. Patches are optimized for the classifier, not for human eyes, so
expect fur-and-face-like textures rather than a literal dog.
