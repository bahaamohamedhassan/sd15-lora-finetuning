"""
evaluate_checkpoints.py
------------------------
Computes the MSE noise-prediction loss at each saved LoRA checkpoint
using a sample of the training data. Produces loss_curve.json and
a PNG loss curve plot.

Run: python evaluate_checkpoints.py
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
MODEL_ID      = "sd-legacy/stable-diffusion-v1-5"
LORA_DIR      = Path("outputs/faces_lora")
DATA_DIR      = Path("data/faces")
OUT_JSON      = Path("outputs/faces_lora/loss_curve.json")
OUT_PNG       = Path("outputs/faces_lora/loss_curve.png")
LORA_RANK     = 16
EVAL_SAMPLES  = 64      # images per checkpoint (more = more accurate, slower)
RESOLUTION    = 512
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
SEED          = 42

# ── Helpers ───────────────────────────────────────────────────────────────────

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


def make_unet_with_lora(ckpt_path: Path) -> UNet2DConditionModel:
    unet = UNet2DConditionModel.from_pretrained(
        MODEL_ID, subfolder="unet", torch_dtype=torch.float16
    ).to(DEVICE)
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_RANK,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_config)

    # Load checkpoint weights into LoRA params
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


transform = transforms.Compose([
    transforms.Resize(RESOLUTION, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(RESOLUTION),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])


def build_eval_batch(image_paths, tokenizer, default_caption):
    """Returns (pixel_values, input_ids) tensors for a list of image paths."""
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
              image_paths, batch_size=8) -> float:
    """Average noise-prediction MSE loss over all eval images."""
    default_caption = "photorealistic portrait of a person"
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

        total_loss += loss.item() * len(batch_paths)
        count      += len(batch_paths)

        del pixel_values, input_ids, latents, noise, noisy_latents, enc_hidden, model_pred, target
        torch.cuda.empty_cache()

    return total_loss / count if count > 0 else float("nan")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    random.seed(SEED)
    torch.manual_seed(SEED)

    checkpoints = sorted(LORA_DIR.glob("lora_step_*.safetensors"))
    if not checkpoints:
        print(f"No checkpoints found in {LORA_DIR}")
        return

    all_images = sorted(DATA_DIR.glob("*.jpg"))
    if not all_images:
        print(f"No images found in {DATA_DIR}")
        return

    eval_images = random.sample(all_images, min(EVAL_SAMPLES, len(all_images)))
    print(f"Evaluating {len(checkpoints)} checkpoints on {len(eval_images)} images …\n")

    tokenizer, text_encoder, vae, scheduler = load_base_models()

    results = []
    for ckpt in checkpoints:
        step = int(ckpt.stem.split("_")[-1])
        print(f"[step {step:>5}]  {ckpt.name}")
        unet = make_unet_with_lora(ckpt)
        loss = eval_loss(unet, vae, text_encoder, tokenizer, scheduler, eval_images)
        print(f"           loss = {loss:.4f}")
        results.append({"step": step, "loss": loss})
        del unet
        torch.cuda.empty_cache()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT_JSON}")

    _plot(results)


def _plot(results):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        steps  = [r["step"] for r in results]
        losses = [r["loss"] for r in results]

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(steps, losses, "o-", color="#e07b39", linewidth=2,
                markersize=7, markerfacecolor="white", markeredgewidth=2)

        # Trend line
        z    = np.polyfit(steps, losses, 2)
        p    = np.poly1d(z)
        xs   = np.linspace(min(steps), max(steps), 200)
        ax.plot(xs, p(xs), "--", color="#aaaaaa", linewidth=1, label="trend")

        ax.set_xlabel("Training Step", fontsize=13)
        ax.set_ylabel("MSE Noise-Prediction Loss", fontsize=13)
        ax.set_title("Face LoRA Training Loss — FFHQ Dataset\n"
                     f"(SD 1.5, rank={LORA_RANK}, lr=1e-4, {len(results)} checkpoints × {EVAL_SAMPLES} images)",
                     fontsize=13)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT_PNG, dpi=150)
        plt.close(fig)
        print(f"Saved: {OUT_PNG}")
    except ImportError:
        print("matplotlib not installed — skipping plot. Run: pip install matplotlib")


if __name__ == "__main__":
    main()
