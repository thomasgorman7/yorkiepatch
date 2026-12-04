"""Grid of the strongest held-out results for the v2 patch (cherry-picked by design).

Tries several random placements per held-out photo, scores each by the mean
"Yorkshire terrier" probability over the models, keeps the best placement per
photo, and shows the top N photos with clean vs. patched predictions.
"""
import torch, torchvision
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms as T

from yorkie_patch import TARGET, Photos, build_models, normalize, paste
from eval_patch import heldout, load_patch

MODELS, IMG, N, TRIES, SCALE = ["resnet50", "densenet121"], 320, 8, 6, (0.35, 0.4)

dev = "cuda" if torch.cuda.is_available() else "cpu"
models = build_models(MODELS, dev)
cats = torchvision.models.ResNet50_Weights.DEFAULT.meta["categories"]
va = heldout(Photos("photos", IMG), 0)
patch, mask = load_patch("yorkie_v2.png", dev)
torch.manual_seed(7)


@torch.no_grad()
def probs(x):
    return {k: m(normalize(x)).softmax(1) for k, m in models.items()}


best = []  # (score, photo_idx, patched_img, patched_probs, clean_probs)
loader = torch.utils.data.DataLoader(range(len(va)), batch_size=16)
for ids in loader:
    imgs = torch.stack([va[i] for i in ids]).to(dev)
    clean = probs(imgs)
    top = [(-1.0, None, None)] * len(ids)
    for _ in range(TRIES):
        x = paste(imgs, patch, mask, SCALE, 30.0)
        p = probs(x)
        score = sum(p[k][:, TARGET] for k in MODELS) / len(MODELS)
        for j in range(len(ids)):
            if score[j] > top[j][0]:
                top[j] = (score[j].item(), x[j].cpu(), {k: p[k][j].cpu() for k in MODELS})
    for j, i in enumerate(ids.tolist()):
        s, x, p = top[j]
        best.append((s, i, x, p, {k: clean[k][j].cpu() for k in MODELS}))

best.sort(key=lambda t: -t[0])
best = best[:N]

COLS, PAD, TXT = 4, 6, 92
rows = (N + COLS - 1) // COLS
canvas = Image.new("RGB", (COLS * (IMG + PAD) + PAD, rows * (IMG + TXT + PAD) + PAD), "white")
draw = ImageDraw.Draw(canvas)
try:
    font, bold = ImageFont.truetype("arial.ttf", 13), ImageFont.truetype("arialbd.ttf", 13)
except OSError:
    font = bold = ImageFont.load_default()
for n, (s, i, x, p, c) in enumerate(best):
    x0 = PAD + (n % COLS) * (IMG + PAD)
    y0 = PAD + (n // COLS) * (IMG + TXT + PAD)
    canvas.paste(T.ToPILImage()(x), (x0, y0))
    y = y0 + IMG + 3
    for k in MODELS:
        conf, cls = p[k].max(0)
        cc, ccls = c[k].max(0)
        draw.text((x0 + 2, y), f"{k}:", font=bold, fill="black"); y += 15
        draw.text((x0 + 10, y), f"patched: {cats[cls][:22]} {conf:.0%}", font=font,
                  fill=(0, 140, 0) if cls.item() == TARGET else (200, 0, 0)); y += 15
        draw.text((x0 + 10, y), f"clean:   {cats[ccls][:22]} {cc:.0%}", font=font,
                  fill=(90, 90, 90)); y += 15
canvas.save("best_preview_v2.png")
for s, i, *_ in best:
    print(f"{s:.0%}  {va.dataset.files[va.indices[i]]}")
print("saved best_preview_v2.png")
