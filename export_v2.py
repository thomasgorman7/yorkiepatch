import os, sys, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms as T
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from yorkie_patch import Photos, circle_mask, paste, build_models, normalize, TARGET

os.chdir(HERE)
MODELS = ["resnet50", "densenet121"]

lat = torch.load("yorkie_v2.png.pt", map_location="cpu")
big = F.interpolate(lat[None], size=(512, 512), mode="bicubic", align_corners=False)[0].clamp(0, 1)
T.ToPILImage()(torch.cat([big, circle_mask(512)], 0)).save("yorkie_v2_512.png")

patch = F.interpolate(lat[None], size=(160, 160), mode="bilinear", align_corners=False)[0].clamp(0, 1)
ds = Photos("photos", 320)
torch.manual_seed(1)
idx = torch.randperm(len(ds))[:4].tolist()
imgs = torch.stack([ds[i] for i in idx])
out = paste(imgs, patch, circle_mask(160), (0.375, 0.375), max_rot_deg=15)

# classify clean and patched images
import torchvision
dev = "cuda" if torch.cuda.is_available() else "cpu"
models = build_models(MODELS, dev)
cats = torchvision.models.ResNet50_Weights.DEFAULT.meta["categories"]


@torch.no_grad()
def predict(x):
    res = {}
    for k, m in models.items():
        p = m(normalize(x.to(dev))).softmax(1).cpu()
        conf, cls = p.max(1)
        res[k] = [(cats[c], cf.item(), p[i, TARGET].item()) for i, (c, cf) in enumerate(zip(cls, conf))]
    return res


clean, patched = predict(imgs), predict(out)

# compose: images on top, text panel below each
W, H, PAD = 320, 320, 128
canvas = Image.new("RGB", (W * len(idx), H + PAD), "white")
canvas.paste(T.ToPILImage()(torch.cat(list(out), 2)), (0, 0))
draw = ImageDraw.Draw(canvas)
try:
    font = ImageFont.truetype("arial.ttf", 13)
    bold = ImageFont.truetype("arialbd.ttf", 13)
except OSError:
    font = bold = ImageFont.load_default()
for j in range(len(idx)):
    x, y = j * W + 6, H + 4
    for k in MODELS:
        name, cf, yk = patched[k][j]
        hit = name == cats[TARGET]
        draw.text((x, y), f"{k}:", font=bold, fill="black"); y += 15
        draw.text((x + 8, y), f"patched: {name} {cf:.0%}", font=font,
                  fill=(0, 140, 0) if hit else (200, 0, 0)); y += 15
        cn, ccf, _ = clean[k][j]
        draw.text((x + 8, y), f"clean:   {cn} {ccf:.0%}", font=font, fill=(90, 90, 90)); y += 19

if os.path.exists("preview.png") and not os.path.exists("preview_v1.png"):
    os.rename("preview.png", "preview_v1.png")
canvas.save("preview.png")

for j, i in enumerate(idx):
    print(os.path.basename(ds.files[i]))
    for k in MODELS:
        print(f"  {k:12s} clean: {clean[k][j][0]} {clean[k][j][1]:.0%}  |  patched: "
              f"{patched[k][j][0]} {patched[k][j][1]:.0%} (yorkie {patched[k][j][2]:.0%})")
