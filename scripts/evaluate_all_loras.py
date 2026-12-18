"""
evaluate_all_loras.py
----------------------
Computes MSE noise-prediction loss at each saved LoRA checkpoint for
photorealism, hands, and CelebA domains, then generates individual
loss curves and a combined 4-panel figure (including faces).

Run: python evaluate_all_loras.py
"""

import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms
from transformers import CLIPTextModel, CLIPTokenizer

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_ID     = "sd-legacy/stable-diffusion-v1-5"
EVAL_SAMPLES = 64
RESOLUTION   = 512
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
SEED         = 42

DOMAINS = {
    "photorealism": {
        "lora_dir":  Path("outputs/photorealism_lora"),
        "data_dir":  Path("data/photorealism"),
        "glob":      "*.jpg",
        "caption":   "photorealistic image with high detail",
        "title":     "Photorealism LoRA",
        "color":     "#4e79a7",
        "rank":      8,
    },
    "hands": {
        "lora_dir":  Path("outputs/hands_lora"),
        "data_dir":  Path("data/hands"),
        "glob":      "hand_*.jpg",
        "caption":   "photorealistic human hand, detailed fingers, natural lighting",
        "title":     "Hands LoRA",
        "color":     "#59a14f",
        "rank":      4,
    },
    "celeba": {
        "lora_dir":  Path("outputs/celeba_lora"),
        "data_dir":  Path("data/celeba"),
        "glob":      "celeb_*.jpg",
        "caption":   "photorealistic celebrity portrait, sharp facial features, professional lighting",
        "title":     "CelebA LoRA",
        "color":     "#9467bd",
        "rank":      16,
    },
}

# ── Helpers ───────────────────────────────────────────────────────────────────

transform = transforms.Compose([
    transforms.Resize(RESOLUTION, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(RESOLUTION),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


def load_base_models():
    print("Loading base models …")
    tokenizer = CLIPTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        MODEL_ID, subfolder="text_encoder", torch_dtype=torch.float16
    ).to(DEVICE)
    text_encoder.requires_grad_(False)

    vae = AutoencoderKL.from_pretrained(
        MODEL_ID, subfolder="vae", torch_dtype=torch.float16
    ).to(DEVICE)
    vae.requires_grad_(False)

    scheduler = DDPMScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
    return tokenizer, text_encoder, vae, scheduler


def detect_rank(ckpt_path: Path) -> int:
    ckpt = load_file(str(ckpt_path))
    for k, v in ckpt.items():
        if "lora_A" in k:
            return v.shape[0]
    return 16


def make_unet_with_lora(ckpt_path: Path, rank: int) -> UNet2DConditionModel:
    unet = UNet2DConditionModel.from_pretrained(
        MODEL_ID, subfolder="unet", torch_dtype=torch.float16
    ).to(DEVICE)
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_config)

    ckpt = load_file(str(ckpt_path))
    model_params = dict(unet.named_parameters())
    loaded = 0
    for k, v in ckpt.items():
        if k in model_params:
            model_params[k].data.copy_(
                v.to(device=model_params[k].device, dtype=model_params[k].dtype)
            )
            loaded += 1
    print(f"  Loaded {loaded}/{len(ckpt)} LoRA params from {ckpt_path.name}")
    unet.eval()
    return unet


def build_eval_batch(image_paths, tokenizer, default_caption):
    pixels, ids = [], []
    for p in image_paths:
        try:
            img = Image.open(p).convert("RGB")
            pixels.append(transform(img))
            txt_path = p.with_suffix(".txt")
            caption = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else default_caption
            tok = tokenizer(caption, truncation=True, padding="max_length",
                            max_length=tokenizer.model_max_length, return_tensors="pt")
            ids.append(tok.input_ids[0])
        except Exception:
            continue
    if not pixels:
        return None, None
    return torch.stack(pixels), torch.stack(ids)


@torch.no_grad()
def eval_loss(unet, vae, text_encoder, tokenizer, scheduler,
              image_paths, default_caption, batch_size=8) -> float:
    total_loss = 0.0
    count = 0

    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        pixel_values, input_ids = build_eval_batch(batch_paths, tokenizer, default_caption)
        if pixel_values is None:
            continue

        pixel_values = pixel_values.to(DEVICE, dtype=torch.float16)
        input_ids    = input_ids.to(DEVICE)

        with torch.autocast(DEVICE, dtype=torch.float16):
            latents = vae.encode(pixel_values).latent_dist.sample()
            latents = latents * vae.config.scaling_factor

            noise     = torch.randn_like(latents)
            timesteps = torch.randint(
                0, scheduler.config.num_train_timesteps,
                (latents.shape[0],), device=DEVICE
            ).long()
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)

            enc_hidden = text_encoder(input_ids).last_hidden_state
            model_pred = unet(noisy_latents, timesteps, enc_hidden).sample

            if scheduler.config.prediction_type == "epsilon":
                target = noise
            else:
                target = scheduler.get_velocity(latents, noise, timesteps)

            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

        batch_loss = loss.item()
        if not (batch_loss != batch_loss):  # skip NaN
            total_loss += batch_loss * len(batch_paths)
            count      += len(batch_paths)

        del pixel_values, input_ids, latents, noise, noisy_latents, enc_hidden, model_pred, target
        torch.cuda.empty_cache()

    return total_loss / count if count > 0 else float("nan")


def evaluate_domain(domain_name, cfg, tokenizer, text_encoder, vae, scheduler):
    checkpoints = sorted(cfg["lora_dir"].glob("lora_step_*.safetensors"))
    if not checkpoints:
        print(f"  No checkpoints found in {cfg['lora_dir']} — skipping.\n")
        return []

    all_images = sorted(cfg["data_dir"].glob(cfg["glob"]))
    if not all_images:
        print(f"  No images found in {cfg['data_dir']} — skipping.\n")
        return []

    eval_images = random.sample(all_images, min(EVAL_SAMPLES, len(all_images)))
    print(f"\n{'='*60}")
    print(f"  Domain : {domain_name}")
    print(f"  Checkpoints : {len(checkpoints)}   |   Eval images : {len(eval_images)}")
    print(f"{'='*60}")

    results = []
    for ckpt in checkpoints:
        step = int(ckpt.stem.split("_")[-1])
        print(f"  [step {step:>5}]  {ckpt.name}")
        rank = detect_rank(ckpt)
        unet = make_unet_with_lora(ckpt, rank)
        loss = eval_loss(unet, vae, text_encoder, tokenizer, scheduler,
                         eval_images, cfg["caption"])
        print(f"             loss = {loss:.4f}")
        results.append({"step": step, "loss": loss})
        del unet
        torch.cuda.empty_cache()

    out_json = cfg["lora_dir"] / "loss_curve.json"
    cfg["lora_dir"].mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Saved: {out_json}")

    return results


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_individual(results, cfg, domain_name):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        steps  = [r["step"] for r in results]
        losses = [r["loss"] for r in results]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(steps, losses, "o-", color=cfg["color"], linewidth=2,
                markersize=7, markerfacecolor="white", markeredgewidth=2)

        if len(steps) >= 3:
            z  = np.polyfit(steps, losses, 2)
            p  = np.poly1d(z)
            xs = np.linspace(min(steps), max(steps), 200)
            ax.plot(xs, p(xs), "--", color="#aaaaaa", linewidth=1, label="trend")

        ax.set_xlabel("Training Step", fontsize=13)
        ax.set_ylabel("MSE Noise-Prediction Loss", fontsize=13)
        ax.set_title(f"{cfg['title']} — Training Loss\n"
                     f"(SD 1.5, rank={cfg['rank']}, {len(results)} checkpoints × {EVAL_SAMPLES} images)",
                     fontsize=13)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        out_png = cfg["lora_dir"] / "loss_curve.png"
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        print(f"  Saved: {out_png}")
    except ImportError:
        print("  matplotlib not installed — skipping plot.")


def plot_combined(all_results):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        # faces data from existing JSON
        faces_json = Path("outputs/faces_lora/loss_curve.json")
        faces_cfg  = {
            "title": "Faces LoRA (FFHQ)",
            "color": "#e07b39",
        }

        panels = []
        if faces_json.exists():
            with open(faces_json) as f:
                panels.append((faces_cfg, json.load(f)))

        domain_order = ["photorealism", "hands", "celeba"]
        for d in domain_order:
            if d in all_results and all_results[d]:
                panels.append((DOMAINS[d], all_results[d]))

        n = len(panels)
        if n == 0:
            return

        cols = 2
        rows = (n + 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(14, 5 * rows))
        axes = axes.flatten() if n > 1 else [axes]

        for ax, (cfg, results) in zip(axes, panels):
            steps  = [r["step"] for r in results]
            losses = [r["loss"] for r in results]
            ax.plot(steps, losses, "o-", color=cfg["color"], linewidth=2,
                    markersize=6, markerfacecolor="white", markeredgewidth=2)
            if len(steps) >= 3:
                z  = np.polyfit(steps, losses, 2)
                p  = np.poly1d(z)
                xs = np.linspace(min(steps), max(steps), 200)
                ax.plot(xs, p(xs), "--", color="#aaaaaa", linewidth=1)
            ax.set_title(cfg["title"], fontsize=12, fontweight="bold")
            ax.set_xlabel("Training Step", fontsize=10)
            ax.set_ylabel("MSE Loss", fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(bottom=0)

        # hide unused axes
        for ax in axes[n:]:
            ax.set_visible(False)

        fig.suptitle("LoRA Training Loss Curves — All Domains\n"
                     f"(SD 1.5, rank={LORA_RANK}, {EVAL_SAMPLES} eval images per checkpoint)",
                     fontsize=14, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])

        out_png = Path("outputs/loss_curves_combined.png")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=150)
        plt.close(fig)
        print(f"\nSaved combined plot: {out_png}")
    except ImportError:
        print("matplotlib not installed — skipping combined plot.")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    tokenizer, text_encoder, vae, scheduler = load_base_models()

    for domain_name, cfg in DOMAINS.items():
        results = evaluate_domain(domain_name, cfg, tokenizer, text_encoder, vae, scheduler)
        if results:
            plot_individual(results, cfg, domain_name)

    print("\nDone.")


if __name__ == "__main__":
    main()
