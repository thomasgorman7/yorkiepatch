"""
Targeted adversarial patch -> ImageNet class 187 (Yorkshire terrier).

Universal circular patch trained with Expectation over Transformation
(random scale, rotation, position, brightness, noise) against an ENSEMBLE of
pretrained ImageNet classifiers, as in Brown et al. 2017 ("Adversarial Patch").
Ensembling is what makes the patch look like object-ish features instead of
noise and lets it transfer between models.

Example (GPU strongly recommended):
    pip install torch torchvision timm pillow
    python yorkie_patch.py --data photos --epochs 40 --models resnet50,vgg16,densenet121,efficientnet_b0

Resume / continue:   add --resume
Smoother, blobbier patch: --latent-px 48   (optimize a 48px grid, upsample to --patch-px)
"""
import argparse, glob, math, os, random

import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision import transforms as T

TARGET = 187  # ImageNet-1k: "Yorkshire terrier"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Photos(torch.utils.data.Dataset):
    def __init__(self, root, size=224):
        exts = (".jpg", ".jpeg", ".png", ".webp")
        self.files = sorted(
            p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
            if p.lower().endswith(exts)
        )
        if not self.files:
            raise SystemExit(f"No images found under {root}")
        self.tf = T.Compose([T.Resize(int(size * 256 / 224)), T.CenterCrop(size), T.ToTensor()])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.tf(Image.open(self.files[i]).convert("RGB"))


def circle_mask(p):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, p), torch.linspace(-1, 1, p), indexing="ij")
    return ((xs ** 2 + ys ** 2) <= 1.0).float().unsqueeze(0)  # (1,P,P)


def paste(imgs, patch, mask, scale, max_rot_deg=30.0):
    """Differentiably paste `patch` onto each image with a random transform.
    scale: (lo, hi) patch width as a fraction of image width."""
    B, dev = imgs.size(0), imgs.device
    s = torch.empty(B, device=dev).uniform_(*scale)
    a = torch.empty(B, device=dev).uniform_(-1, 1) * math.radians(max_rot_deg)
    lim = (1 - s).clamp(min=0)  # keep the patch fully inside the image
    tx = (torch.rand(B, device=dev) * 2 - 1) * lim
    ty = (torch.rand(B, device=dev) * 2 - 1) * lim
    c, sn = torch.cos(a), torch.sin(a)
    A = torch.stack([torch.stack([c, -sn], 1), torch.stack([sn, c], 1)], 1) / s.view(B, 1, 1)
    t = torch.stack([tx, ty], 1).unsqueeze(2)
    b = -torch.bmm(A, t)
    theta = torch.cat([A, b], 2)
    src = torch.cat([patch, mask], 0).unsqueeze(0).expand(B, -1, -1, -1)
    grid = F.affine_grid(theta, imgs.shape, align_corners=False)
    warped = F.grid_sample(src, grid, align_corners=False, padding_mode="zeros")
    m = warped[:, 3:4]
    return imgs * (1 - m) + warped[:, :3] * m


def tv_loss(x):
    return (x[:, :, 1:] - x[:, :, :-1]).abs().mean() + (x[:, 1:] - x[:, :-1]).abs().mean()


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def build_models(names, dev, resnet_weights=None, pretrained=True):
    models = {}
    for n in names:
        if n == "resnet50" and resnet_weights:  # local timm state dict
            import timm
            m = timm.create_model("resnet50", pretrained=False)
            m.load_state_dict(torch.load(resnet_weights, map_location="cpu"))
        else:
            ctor = getattr(torchvision.models, n)
            m = ctor(weights="DEFAULT" if pretrained else None)
        m = m.eval().to(dev)
        for p in m.parameters():
            p.requires_grad_(False)
        models[n] = m
    return models


@torch.no_grad()
def evaluate(models, loader, make_patch, mask, dev, scale):
    hits = {k: 0 for k in models}
    n = 0
    for imgs in loader:
        imgs = imgs.to(dev)
        x = normalize(paste(imgs, make_patch().clamp(0, 1), mask, scale))
        for k, m in models.items():
            hits[k] += (m(x).argmax(1) == TARGET).sum().item()
        n += imgs.size(0)
    return {k: v / n for k, v in hits.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--models", default="resnet50,vgg16,densenet121,efficientnet_b0",
                    help="comma list of torchvision classifiers to attack jointly")
    ap.add_argument("--weights", default=None, help="local timm resnet50 state dict (used for 'resnet50')")
    ap.add_argument("--no-pretrained", action="store_true", help="random weights (smoke test only)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--patch-px", type=int, default=128)
    ap.add_argument("--latent-px", type=int, default=0,
                    help="optimize at this lower resolution then upsample (0 = same as patch-px)")
    ap.add_argument("--min-scale", type=float, default=0.3, help="patch width / image width")
    ap.add_argument("--max-scale", type=float, default=0.45)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--tv", type=float, default=0.01, help="smoothness weight")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--iters", type=int, default=0, help="cap batches per epoch (0 = full)")
    ap.add_argument("--resume", action="store_true", help="continue from <out>.pt")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--img-size", type=int, default=224,
                    help="train photos at this size; larger = patch covers more pixels = finer detail")
    ap.add_argument("--amp", action="store_true", help="mixed precision (faster on GPU)")
    ap.add_argument("--out", default="yorkie_patch.png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    scale = (args.min_scale, args.max_scale)

    names = [n.strip() for n in args.models.split(",") if n.strip()]
    models = build_models(names, dev, args.weights, pretrained=not args.no_pretrained)

    torch.backends.cudnn.benchmark = True
    ds = Photos(args.data, args.img_size)
    n_val = max(1, len(ds) // 10)
    tr, va = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val],
                                           generator=torch.Generator().manual_seed(args.seed))
    tl = torch.utils.data.DataLoader(tr, batch_size=args.bs, shuffle=True,
                                     num_workers=args.workers, drop_last=True)
    vl = torch.utils.data.DataLoader(va, batch_size=args.bs, num_workers=args.workers)

    lp = args.latent_px or args.patch_px
    latent = torch.rand(3, lp, lp, device=dev, requires_grad=True)
    pt = args.out + ".pt"
    if args.resume and os.path.exists(pt):
        old = torch.load(pt, map_location=dev)
        if old.shape != latent.shape:
            old = F.interpolate(old[None], size=(lp, lp), mode="bilinear", align_corners=False)[0]
        latent.data.copy_(old)
        print("resumed from", pt)

    def make_patch():
        if lp == args.patch_px:
            return latent
        return F.interpolate(latent[None], size=(args.patch_px, args.patch_px),
                             mode="bilinear", align_corners=False)[0]

    mask = circle_mask(args.patch_px).to(dev)
    opt = torch.optim.Adam([latent], lr=args.lr)
    use_amp = args.amp and dev == "cuda"
    # native bf16 only: on pre-Ampere GPUs (e.g. GTX 10xx) bf16 is emulated and ~3x slower than fp16
    amp_dtype = (torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported(including_emulation=False)
                 else torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    target = torch.full((args.bs,), TARGET, device=dev)

    for ep in range(args.epochs):
        for i, imgs in enumerate(tl):
            if args.iters and i >= args.iters:
                break
            imgs = imgs.to(dev)
            patch = make_patch().clamp(0, 1)
            x = paste(imgs, patch, mask, scale)
            # EOT: lighting + sensor noise
            x = x * torch.empty(x.size(0), 1, 1, 1, device=dev).uniform_(0.8, 1.2)
            x = (x + 0.03 * torch.randn_like(x)).clamp(0, 1)
            xn = normalize(x)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                ce = sum(F.cross_entropy(m(xn).float(), target) for m in models.values()) / len(models)
            loss = ce + args.tv * tv_loss(patch)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            with torch.no_grad():
                latent.clamp_(0, 1)
            if i % 20 == 0:
                print(f"ep {ep} it {i} loss {loss.item():.3f}", flush=True)
        torch.save(latent.detach().cpu(), pt)
        rgba = torch.cat([make_patch().detach().clamp(0, 1), mask], 0).cpu()
        T.ToPILImage()(rgba).save(args.out)
        if not args.no_eval:
            res = evaluate(models, vl, lambda: make_patch().detach(), mask, dev, scale)
            print(f"== epoch {ep} held-out top-1 'Yorkshire terrier': " +
                  ", ".join(f"{k} {v:.0%}" for k, v in res.items()), flush=True)

    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
