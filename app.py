"""
Streamlit + Stable Diffusion 1.5 with multi-LoRA stacking.
Run: streamlit run app_sd_lora.py
"""

from __future__ import annotations
from pathlib import Path

import streamlit as st
import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

BASE_DIR = Path(__file__).parent
MODEL_ID = "sd-legacy/stable-diffusion-v1-5"

LORA_DIRS = {
    "Faces":         BASE_DIR / "outputs" / "faces_lora",
    "Photorealism":  BASE_DIR / "outputs" / "photorealism_lora",
    "Hands":         BASE_DIR / "outputs" / "hands_lora",
    "Flags":         BASE_DIR / "outputs" / "flags_lora",
    "Anime":         BASE_DIR / "outputs" / "anime_lora",
}


@st.cache_resource
def load_pipeline() -> StableDiffusionPipeline:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required.")
    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    # Offload each component (text encoder → UNet → VAE) to CPU between uses,
    # only moving to GPU when actively computing — peak VRAM ~1.7 GB vs ~4 GB all-at-once
    pipe.enable_model_cpu_offload()
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()
    return pipe


def collect_lora_selections() -> dict[str, dict]:
    selected = {}
    st.sidebar.header("LoRA Stack")
    for name, lora_dir in LORA_DIRS.items():
        if not lora_dir.is_dir():
            continue
        checkpoints = sorted(lora_dir.glob("*.safetensors"))
        if not checkpoints:
            continue
        if st.sidebar.checkbox(f"Enable {name}", value=False, key=f"chk_{name}"):
            ckpt = st.sidebar.selectbox(
                f"{name} checkpoint",
                checkpoints,
                format_func=lambda p: p.name,
                key=f"ckpt_{name}",
            )
            weight = st.sidebar.slider(f"{name} weight", 0.0, 2.0, 1.0, 0.05, key=f"w_{name}")
            selected[name] = {"path": ckpt, "weight": weight}
    return selected


def get_pipeline(loras_requested: bool) -> StableDiffusionPipeline:
    """Return a clean pipeline, evicting the cache when LoRAs were previously
    fused so the UNet weights are guaranteed fresh."""
    if st.session_state.get("loras_dirty") and loras_requested:
        # New LoRA combo requested — need a clean base before fusing
        load_pipeline.clear()
        st.session_state["loras_dirty"] = False
    elif st.session_state.get("loras_dirty") and not loras_requested:
        # Back to base model — reload to undo previously fused LoRAs
        load_pipeline.clear()
        st.session_state["loras_dirty"] = False
    return load_pipeline()


def apply_loras(pipe: StableDiffusionPipeline, selected: dict[str, dict]) -> None:
    if not selected:
        return
    for name, info in selected.items():
        pipe.load_lora_weights(str(info["path"]), adapter_name=name)
        pipe.fuse_lora(lora_scale=info["weight"])
        pipe.unload_lora_weights()
    st.session_state["loras_dirty"] = True


# ── Layout ────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="SD 1.5 · LoRA Stack", layout="wide")
st.title("Stable Diffusion 1.5 — LoRA Stacking")

if not torch.cuda.is_available():
    st.error("This app requires a CUDA GPU.")
    st.stop()

selected_loras = collect_lora_selections()

if selected_loras:
    st.info("Active: " + "  |  ".join(
        f"**{n}** ×{i['weight']}" for n, i in selected_loras.items()
    ))
else:
    st.info("No LoRA selected — running base SD 1.5.")

prompt     = st.text_area("Prompt", "photorealistic portrait of a person, sharp focus, detailed face, natural lighting")
neg_prompt = st.text_input("Negative prompt", "blurry, lowres, bad anatomy, watermark, text")
col1, col2 = st.columns(2)
steps    = col1.slider("Steps", 20, 80, 30)
guidance = col2.slider("Guidance scale", 1.0, 15.0, 7.5, 0.5)

if st.button("Generate", type="primary"):
    if not prompt.strip():
        st.warning("Enter a prompt.")
    else:
        try:
            with st.spinner("Loading pipeline…"):
                pipe = get_pipeline(loras_requested=bool(selected_loras))

            with st.spinner(f"Applying {len(selected_loras)} LoRA(s)…" if selected_loras else "Running base model…"):
                apply_loras(pipe, selected_loras)

            with st.spinner("Generating…"):
                torch.cuda.empty_cache()
                with torch.inference_mode():
                    out = pipe(
                        prompt.strip(),
                        negative_prompt=neg_prompt.strip() or None,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                    )
            st.image(out.images[0], use_container_width=True)

        except Exception as e:
            st.error(f"Generation failed: {e}")
