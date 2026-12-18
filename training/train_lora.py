"""
training/train_lora.py
-----------------------
LoRA fine-tuning for Stable Diffusion 1.5 U-Net.

What it does
------------
- Loads SD 1.5 (VAE + text encoder frozen, U-Net gets LoRA adapters)
- Reads images + captions from a local folder
- Trains with a simple MSE noise-prediction loss (standard DDPM objective)
- Saves a .safetensors LoRA checkpoint every N steps and at the end
- Optionally generates a sample image after each checkpoint to track progress

Usage
-----
  python training/train_lora.py \
      --data_dir   data/my_dataset \
      --output_dir outputs/lora_run1 \
      --prompt     "a photo of sks dog" \
      --steps      1000 \
      --rank       4

Dataset layout
--------------
  data/my_dataset/
      img001.jpg          (or .png / .webp)
      img001.txt          (caption — same stem, optional)
      img002.png
      img002.txt
      ...
  If no .txt caption exists, the --prompt value is used for all images.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionPipeline, UNet2DConditionModel
from PIL import Image
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import CLIPTextModel, CLIPTokenizer

# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class ImageCaptionDataset(Dataset):
    """
    Loads images from a directory.  Caption is read from a sibling .txt file
    with the same stem; falls back to *default_caption* if not found.
    """

    def __init__(
        self,
        data_dir: Path,
        tokenizer: CLIPTokenizer,
        default_caption: str,
        resolution: int = 512,
        center_crop: bool = True,
        flip_prob: float = 0.5,
    ):
        self.data_dir        = Path(data_dir)
        self.tokenizer       = tokenizer
        self.default_caption = default_caption
        self.resolution      = resolution

        self.image_paths = sorted(
            p for p in self.data_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.image_paths:
            raise ValueError(f"No images found in {data_dir}")

        self.transform = transforms.Compose(
            [
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(resolution) if center_crop else transforms.RandomCrop(resolution),
                transforms.RandomHorizontalFlip(p=flip_prob),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),   # → [-1, 1]
            ]
        )

    def _load_caption(self, image_path: Path) -> str:
        txt_path = image_path.with_suffix(".txt")
        if txt_path.is_file():
            caption = txt_path.read_text(encoding="utf-8").strip()
            return caption if caption else self.default_caption
        return self.default_caption

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        img_path = self.image_paths[idx]
        image    = Image.open(img_path).convert("RGB")
        pixel    = self.transform(image)

        caption = self._load_caption(img_path)
        tokens  = self.tokenizer(
            caption,
            truncation=True,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        )
        return {
            "pixel_values": pixel,
            "input_ids":    tokens.input_ids[0],
        }


# ─────────────────────────────────────────────────────────────────────────────
# LoRA setup
# ─────────────────────────────────────────────────────────────────────────────

def add_lora_to_unet(unet: UNet2DConditionModel, rank: int = 4, alpha: float = 1.0):
    from peft import LoraConfig, get_peft_model

    unet.requires_grad_(False)
    lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()
    return unet


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint save / sample generate
# ─────────────────────────────────────────────────────────────────────────────

def save_lora_checkpoint(
    unet: UNet2DConditionModel,
    output_dir: Path,
    step: int,
    rank: int,
) -> Path:
    """Extract LoRA weights and save as .safetensors."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"lora_step_{step:05d}.safetensors"

    lora_state = {}
    for name, module in unet.named_modules():
        if hasattr(module, "to_q_lora"):
            for sub in ("to_q_lora", "to_k_lora", "to_v_lora", "to_out_lora"):
                sub_mod = getattr(module, sub, None)
                if sub_mod is None:
                    continue
                prefix = f"{name}.{sub}"
                if hasattr(sub_mod, "down"):
                    lora_state[f"{prefix}.down.weight"] = sub_mod.down.weight.detach().cpu()
                if hasattr(sub_mod, "up"):
                    lora_state[f"{prefix}.up.weight"]   = sub_mod.up.weight.detach().cpu()

    if lora_state:
        save_file(lora_state, str(ckpt_path))
        print(f"[train_lora] Saved checkpoint: {ckpt_path.name}  ({len(lora_state)} tensors)")
    else:
        # Fallback: save entire attn processor state dict
        state = {k: v.detach().cpu() for k, v in unet.attn_processors.items()
                 if isinstance(v, torch.Tensor)}
        if not state:
            # Save the full attn processor module parameters
            state = {}
            for n, p in unet.named_parameters():
                if "lora" in n.lower() or "attn_proc" in n.lower():
                    state[n] = p.detach().cpu()
        save_file(state, str(ckpt_path))
        print(f"[train_lora] Saved checkpoint (fallback): {ckpt_path.name}")

    return ckpt_path


def generate_sample(
    unet: UNet2DConditionModel,
    text_encoder: CLIPTextModel,
    vae: AutoencoderKL,
    tokenizer: CLIPTokenizer,
    scheduler,
    prompt: str,
    output_path: Path,
    device: str,
    steps: int = 20,
    guidance_scale: float = 7.5,
) -> None:
    """Quick inference with current LoRA weights to track training progress."""
    try:
        pipe = StableDiffusionPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        ).to(device)
        pipe.set_progress_bar_config(disable=True)

        with torch.inference_mode():
            img = pipe(prompt, num_inference_steps=steps, guidance_scale=guidance_scale).images[0]
        img.save(output_path)
        print(f"[train_lora] Sample saved: {output_path.name}")
    except Exception as exc:
        print(f"[train_lora] Sample generation failed: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    device     = "cuda" if torch.cuda.is_available() else "cpu"
    model_id   = args.model_id
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = output_dir / "samples"
    samples_dir.mkdir(exist_ok=True)

    print(f"[train_lora] Device: {device}  |  Model: {model_id}")
    print(f"[train_lora] Dataset: {args.data_dir}  |  Steps: {args.steps}")
    print(f"[train_lora] LoRA rank: {args.rank}  |  LR: {args.lr}")

    # ── Load frozen components ────────────────────────────────────────────────
    print("[train_lora] Loading tokenizer + text encoder …")
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")
    text_encoder = text_encoder.to(device, dtype=torch.float16)
    text_encoder.requires_grad_(False)

    print("[train_lora] Loading VAE …")
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae")
    vae = vae.to(device, dtype=torch.float16)
    vae.requires_grad_(False)

    print("[train_lora] Loading U-Net …")
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")
    unet = unet.to(device, dtype=torch.float16)
    unet.requires_grad_(False)

    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    # ── Inject LoRA ───────────────────────────────────────────────────────────
    print(f"[train_lora] Injecting LoRA (rank={args.rank}) …")
    unet = add_lora_to_unet(unet, rank=args.rank, alpha=float(args.rank))
    scaler = torch.cuda.amp.GradScaler()

    if args.resume_from:
        from safetensors.torch import load_file as load_safetensors
        ckpt = load_safetensors(args.resume_from)
        model_params = dict(unet.named_parameters())
        loaded = sum(
            1 for k, v in ckpt.items()
            if k in model_params
            and not model_params[k].data.copy_(v.to(device=model_params[k].device, dtype=model_params[k].dtype)).isnan().all()
        )
        print(f"[train_lora] Resumed {loaded}/{len(ckpt)} LoRA params from {args.resume_from}")

    # ── Dataset & DataLoader ──────────────────────────────────────────────────
    dataset = ImageCaptionDataset(
        data_dir=Path(args.data_dir),
        tokenizer=tokenizer,
        default_caption=args.prompt,
        resolution=args.resolution,
        center_crop=not args.no_center_crop,
        flip_prob=args.flip_prob,
    )
    print(f"[train_lora] Dataset: {len(dataset)} images")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        persistent_workers=False,
        prefetch_factor=None,
        pin_memory=(device == "cuda"),
        drop_last=(len(dataset) >= args.batch_size),
    )
    def infinite_loader(dl):
        while True:
            yield from dl

    loader_iter = infinite_loader(loader)

    # ── Optimizer ─────────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, unet.parameters()),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=1e-2,
        eps=1e-8,
    )

    # LR scheduler: linear warmup then constant
    warmup_steps = min(100, args.steps // 10)
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return 1.0

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ── Training loop ─────────────────────────────────────────────────────────
    unet.train()
    running_loss = 0.0
    log_interval = 40

    print(f"[train_lora] Starting training for {args.steps} steps …")
    t_start = time.time()

    for step in range(1, args.steps + 1):
        batch = next(loader_iter)
        pixel_values = batch["pixel_values"].to(device, dtype=torch.float16)
        input_ids    = batch["input_ids"].to(device)

        with torch.autocast("cuda", dtype=torch.float16):
            # VAE encode → latents
            latents = vae.encode(pixel_values).latent_dist.sample().detach()
            latents = latents * vae.config.scaling_factor

            # Sample noise & timesteps
            noise     = torch.randn_like(latents)
            timesteps = torch.randint(
                0, noise_scheduler.config.num_train_timesteps,
                (latents.shape[0],), device=device
            ).long()

            # Forward noising
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # Text conditioning
            encoder_hidden_states = text_encoder(input_ids).last_hidden_state.detach()

            # U-Net forward (LoRA layers are trainable)
            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

            # Loss: predict the noise (epsilon parameterisation, standard DDPM)
            if noise_scheduler.config.prediction_type == "epsilon":
                target = noise
            elif noise_scheduler.config.prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                raise ValueError(f"Unknown prediction_type: {noise_scheduler.config.prediction_type}")

            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        lr_scheduler.step()

        del latents, noise, noisy_latents, encoder_hidden_states, model_pred, target, pixel_values
        if step % 50 == 0:
            torch.cuda.empty_cache()

        running_loss += loss.item()

        # ── Logging ───────────────────────────────────────────────────────────
        if step % log_interval == 0 or step == 1:
            avg_loss = running_loss / log_interval if step > 1 else running_loss
            running_loss = 0.0
            elapsed = time.time() - t_start
            steps_per_sec = step / elapsed
            eta = (args.steps - step) / steps_per_sec if steps_per_sec > 0 else 0
            print(
                f"  step {step:>5}/{args.steps}  "
                f"loss={avg_loss:.4f}  "
                f"lr={lr_scheduler.get_last_lr()[0]:.2e}  "
                f"elapsed={elapsed:.0f}s  eta={eta:.0f}s"
            )

        # ── Checkpoint ────────────────────────────────────────────────────────
        if step % args.save_steps == 0 or step == args.steps:
            ckpt = save_lora_checkpoint(unet, output_dir, step, args.rank)

            if args.sample_prompt:
                sample_path = samples_dir / f"sample_step_{step:05d}.png"
                # Temporarily put model in eval mode for sampling
                unet.eval()
                generate_sample(
                    unet, text_encoder, vae, tokenizer,
                    noise_scheduler,
                    args.sample_prompt,
                    sample_path,
                    device,
                    steps=20,
                    guidance_scale=7.5,
                )
                unet.train()

    # ── Final save ────────────────────────────────────────────────────────────
    final_ckpt = output_dir / "lora_final.safetensors"
    save_lora_checkpoint(unet, output_dir, args.steps, args.rank)
    total_time = time.time() - t_start
    print(f"[train_lora] Training complete in {total_time:.0f}s")
    print(f"[train_lora] Output directory: {output_dir.resolve()}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA fine-tuning for SD 1.5")
    p.add_argument("--model_id",     default="sd-legacy/stable-diffusion-v1-5",
                   help="HuggingFace model ID or local path")
    p.add_argument("--data_dir",     required=True,
                   help="Directory with training images (and optional .txt captions)")
    p.add_argument("--output_dir",   default="outputs/lora_training",
                   help="Where to save checkpoints and samples")
    p.add_argument("--prompt",       default="a photo",
                   help="Default caption (used when no .txt file exists)")
    p.add_argument("--sample_prompt", default="",
                   help="Prompt for progress samples (leave empty to skip sampling)")
    p.add_argument("--steps",        type=int,   default=1000,
                   help="Total training steps")
    p.add_argument("--save_steps",   type=int,   default=200,
                   help="Save checkpoint every N steps")
    p.add_argument("--rank",         type=int,   default=4,
                   help="LoRA rank (4=small/fast, 8=balanced, 16=expressive)")
    p.add_argument("--lr",           type=float, default=1e-4,
                   help="Learning rate")
    p.add_argument("--batch_size",   type=int,   default=1,
                   help="Training batch size (1-2 recommended on 8GB GPU)")
    p.add_argument("--resolution",   type=int,   default=512,
                   help="Training image resolution")
    p.add_argument("--no_center_crop", action="store_true",
                   help="Use random crop instead of center crop")
    p.add_argument("--flip_prob",    type=float, default=0.5,
                   help="Horizontal flip probability (0 to disable)")
    p.add_argument("--resume_from",  default="",
                   help="Path to an existing .safetensors LoRA checkpoint to resume from")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
