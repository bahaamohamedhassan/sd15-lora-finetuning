# LoRA Fine-Tuning of Stable Diffusion 1.5 on a 6 GB Laptop GPU

Bachelor thesis project (German University in Cairo, 2026), **graded A+ (0.7, the highest grade on the German scale)**: parameter-efficient fine-tuning of Stable Diffusion 1.5 with **LoRA**, trained end to end on a consumer **NVIDIA RTX 3060 Laptop GPU (6 GB VRAM)**, plus an app that stacks several adapters at inference time.

A rank-16 adapter trains **3,188,736 parameters**, about **0.37% of the 860M-parameter U-Net**. It is saved as a **6–13 MB** file, compared with ~1.7 GB for a full fine-tuned U-Net.

![Baseline SD 1.5 vs LoRA adapters](docs/images/hero.png)

## What's in the project

- **A LoRA training script written from scratch** (`training/train_lora.py`) on top of Diffusers and PEFT. Nothing in it is a wrapper around a ready-made trainer.
- **Six adapters** trained in five visual domains: photorealism, faces (FFHQ and CelebA), flags, hands and anime.
- **Checkpoint evaluation:** each saved checkpoint is scored by noise-prediction loss on 64 images, with loss curves plotted.
- **A Streamlit app for stacking adapters:** combine several adapters with a weight slider for each, and generate images on the same 6 GB GPU.
- **Documented failures** (the FFHQ data corruption and the hands adapter collapsing), not just the successes.

## Training on 6 GB of VRAM

| Technique | Where | Why |
|---|---|---|
| Frozen U-Net, VAE and text encoder in **fp16** | training | halves the memory for the 1B+ frozen parameters |
| LoRA only on attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`) | training | trains ~0.37% of the U-Net |
| Mixed precision (`autocast` + `GradScaler`) | training | fp16 activations with stable gradients |
| Batch size 1 at 512×512, with gradient clipping at 1.0 | training | fits the activations in memory |
| Freeing intermediate tensors and clearing the CUDA cache every 50 steps | training | prevents memory from creeping up over long runs |
| Model CPU offload + attention slicing + VAE slicing | inference | each component moves to the GPU only while it computes |

**Bug fix worth noting:** the first data loader used `itertools.cycle(loader)`. `cycle` keeps a copy of every batch it yields, and with `pin_memory=True` those copies sat in page-locked memory. After about 1,700 steps that came to ~5 GB and crashed training with a CUDA out-of-memory error. Replacing it with a generator (`while True: yield from loader`) fixed the leak.

Optimiser settings: AdamW (lr 1e-4, weight decay 0.01), 100 warm-up steps then a constant learning rate. The loss is the standard MSE on predicted noise (ε-prediction), with random horizontal flips as augmentation.

## Adapters

| Adapter | Data | Rank | Steps | Result |
|---|---|---|---|---|
| Photorealism | LAION-Aesthetics subset | 16 | 3,000 | included (evaluation pending, see below) |
| Faces | FFHQ | 16 | 7,000 | ⚠️ trains, but some downloaded images were corrupted; included |
| Faces | CelebA | 16 | 5,000 | ✅ included |
| Flags | flag images | 8 | 1,500 | ✅ included |
| Hands | hand images | 4 | 2,000 | ❌ loss spiked at the last checkpoint (see below) |
| Anime | streaming anime dataset | 16 | 2,000 | trained; checkpoint not included |

The final checkpoints of the included adapters are in `outputs/` as `.safetensors` files, ready to load.

## Results

Each pair was generated from the same prompt, with base Stable Diffusion 1.5 on the left and the adapter on the right (from the thesis's qualitative comparison).

**Photorealism:** sharper detail, natural skin texture and studio-style lighting.
![Photorealism comparison](docs/images/compare_photorealism.png)

**Anime:** clean line art, flat cel shading and consistent character style.
![Anime comparison](docs/images/compare_anime.png)

**Faces:** more realistic facial structure, eyes and skin.
![Faces comparison](docs/images/compare_faces.png)

**Hands (failure case):** neither the base model nor the adapter reliably gets finger count and joints right. Hand anatomy is a known weakness of SD 1.5, and this adapter didn't fix it.
![Hands comparison](docs/images/compare_hands.png)

**Samples saved during training,** early checkpoint vs final:
![Face samples during training](docs/images/samples_faces.png)
![Flag and hand samples](docs/images/samples_flags_hands.png)

## Evaluation

`scripts/evaluate_all_loras.py` reloads every saved checkpoint and measures the noise-prediction loss on 64 images from its domain, with a fixed seed.

| FFHQ faces | CelebA | Hands |
|---|---|---|
| ![](docs/images/loss_faces.png) | ![](docs/images/loss_celeba.png) | ![](docs/images/loss_hands.png) |

What the curves show:
- **The loss doesn't fall steadily.** Diffusion loss depends heavily on the random noise level sampled at each step, so checkpoint losses (about 0.10–0.20) bounce around. Image quality improved more clearly than the loss did, so checkpoints were chosen by looking at the sample images.
- **FFHQ** never settled into a clear downward trend. Some images had been corrupted by network timeouts during download, so training switched to CelebA.
- **Hands** stayed around 0.11–0.17 until step 1,600, then jumped to 0.98 at step 2,000, which means training diverged. Hand anatomy is a known weakness of SD 1.5 at 512×512, and a rank-4 adapter didn't fix it.
- **Photorealism** evaluation returned `NaN` for every checkpoint, most likely an fp16 overflow in the evaluation script. This still needs fixing.

## Run it

```bash
pip install -r requirements.txt

# stack adapters in the browser (needs a CUDA GPU; ~2 GB VRAM with CPU offload)
streamlit run app.py

# train your own adapter
python training/train_lora.py --data_dir data/my_dataset --output_dir outputs/my_lora \
    --prompt "a photo in my style" --steps 1000 --rank 16 --lr 1e-4

# or reproduce a domain (download scripts are in scripts/)
python scripts/train_flags.py
python scripts/evaluate_all_loras.py
```

Run the commands from the repository root. Training data goes in `data/<domain>/` as images with `.txt` caption files. It isn't included in the repo.

## Project structure

```
app.py                         Streamlit app: multi-LoRA stacking on SD 1.5
training/train_lora.py         LoRA training loop (PEFT + Diffusers, fp16, 6 GB-friendly)
scripts/train_*.py             per-domain training runs
scripts/download_*.py          dataset downloaders (LAION-Aesthetics, FFHQ, CelebA, anime, flags)
scripts/evaluate_*.py          checkpoint evaluation and loss curves
notebooks/                     walkthrough of SD 1.5's internal steps (encode → denoise → decode)
outputs/                       trained adapters (.safetensors)
docs/images/                   samples and loss curves
```

## Lessons learned

- **Check your data before training.** The corrupted FFHQ images cost a full training run before the problem showed up.
- **Memory leaks can hide in "harmless" Python.** `itertools.cycle` combined with pinned memory crashed long runs.
- **Low rank has limits.** The rank-4 hands adapter couldn't fix SD 1.5's hand anatomy.
- **Diffusion loss is a noisy signal.** Comparing sample images across checkpoints was more useful for choosing a checkpoint than the loss value.

## Tech

Python · PyTorch · Hugging Face Diffusers · PEFT (LoRA) · Transformers · Streamlit · safetensors
