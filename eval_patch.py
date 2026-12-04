"""
Evaluate a trained adversarial patch on the held-out photos.

Uses the exact same held-out split as yorkie_patch.py (random_split, same seed,
same sorted file list) and the same differentiable paste(), but at FIXED patch
scales with random positions/rotations. Reports, per model and per scale, the
fraction of placements where "Yorkshire terrier" (class 187) is top-1 / top-5,
plus a clean (no patch) baseline.

Also writes preview.png: 4 held-out photos, clean (top row) vs. patched
(bottom row), annotated with each model's top-1 prediction.

    python eval_patch.py --patch yorkie_patch.png --data photos
"""
import argparse

import torch
from PIL import Image, ImageDraw
from torchvision import transforms as T
from torchvision.models import get_model_weights

from yorkie_patch import TARGET, Photos, build_models, normalize, paste


def load_patch(path, dev):
    rgba = T.ToTensor()(Image.open(path).convert("RGBA")).to(dev)
    return rgba[:3], (rgba[3:4] > 0.5).float()


def heldout(ds, seed):
    n_val = max(1, len(ds) // 10)
    _, va = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val],
                                          generator=torch.Generator().manual_seed(seed))
    return va


@torch.no_grad()
def rates(models, loader, patch, mask, dev, scale, max_rot, repeats):
    top1 = {k: 0 for k in models}
    top5 = {k: 0 for k in models}
    n = 0
    for _ in range(repeats):
        for imgs in loader:
            imgs = imgs.to(dev)
            x = imgs if patch is None else paste(imgs, patch, mask, (scale, scale), max_rot)
            x = normalize(x)
            for k, m in models.items():
                t5 = m(x).topk(5, 1).indices
                top1[k] += (t5[:, 0] == TARGET).sum().item()
                top5[k] += (t5 == TARGET).any(1).sum().item()
            n += imgs.size(0)
    return {k: (top1[k] / n, top5[k] / n) for k in models}


@torch.no_grad()
def preview(models, va, patch, mask, dev, out, scale=0.35, n=4):
    cats = get_model_weights("resnet50").DEFAULT.meta["categories"]
    idx = torch.linspace(0, len(va) - 1, n).long().tolist()
    imgs = torch.stack([va[i] for i in idx]).to(dev)
    patched = paste(imgs, patch, mask, (scale, scale), 30.0)
    S, pad, txt = va[0].shape[-1], 6, 14 * len(models) + 6
    W = n * (S + pad) + pad
    H = 2 * (S + txt + pad) + pad
    canvas = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(canvas)
    for row, batch in enumerate([imgs, patched]):
        preds = {k: m(normalize(batch)).softmax(1) for k, m in models.items()}
        y0 = pad + row * (S + txt + pad)
        for j in range(n):
            x0 = pad + j * (S + pad)
            canvas.paste(T.ToPILImage()(batch[j].cpu()), (x0, y0))
            for r, (k, p) in enumerate(preds.items()):
                conf, c = p[j].max(0)
                col = (0, 130, 0) if c.item() == TARGET else (0, 0, 0)
                draw.text((x0 + 2, y0 + S + 3 + 14 * r),
                          f"{k[:8]}: {cats[c][:16]} {conf:.0%}", fill=col)
    canvas.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default="yorkie_patch.png")
    ap.add_argument("--data", default="photos")
    ap.add_argument("--models", default="resnet50,vgg16,densenet121,efficientnet_b0")
    ap.add_argument("--scales", default="0.2,0.3,0.4")
    ap.add_argument("--max-rot", type=float, default=30.0, help="random rotation +/- deg")
    ap.add_argument("--repeats", type=int, default=5, help="random placements per photo")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="must match the training --seed")
    ap.add_argument("--preview", default="preview.png")
    ap.add_argument("--img-size", type=int, default=224, help="match the training --img-size")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = build_models([m.strip() for m in args.models.split(",")], dev)
    va = heldout(Photos(args.data, args.img_size), args.seed)
    loader = torch.utils.data.DataLoader(va, batch_size=args.bs)
    patch, mask = load_patch(args.patch, dev)
    print(f"patch {args.patch}  held-out photos {len(va)}  x{args.repeats} placements  "
          f"rotation +/-{args.max_rot:g} deg\n")

    torch.manual_seed(1234)  # different from training seed: fresh placements
    rows = [("clean (no patch)", rates(models, loader, None, None, dev, 0, 0, 1))]
    for s in [float(v) for v in args.scales.split(",")]:
        rows.append((f"patch scale {s:g}",
                     rates(models, loader, patch, mask, dev, s, args.max_rot, args.repeats)))

    names = list(models)
    print(f"{'Yorkshire terrier rate':<22}" + "".join(f"{k:>18}" for k in names) + f"{'mean':>14}")
    print(f"{'':<22}" + "".join(f"{'top1 / top5':>18}" for _ in names) + f"{'top1 / top5':>14}")
    for label, r in rows:
        m1 = sum(r[k][0] for k in names) / len(names)
        m5 = sum(r[k][1] for k in names) / len(names)
        print(f"{label:<22}" + "".join(f"{r[k][0]:>11.1%} /{r[k][1]:>5.0%}" for k in names)
              + f"{m1:>8.1%} /{m5:>4.0%}")

    preview(models, va, patch, mask, dev, args.preview)
    print(f"\nsaved {args.preview}")


if __name__ == "__main__":
    main()
