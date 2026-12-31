#!/usr/bin/env bash
# Download the Production-mode model files (pinned revisions, no login) into ComfyUI's model folders.
set -u
cd "$(dirname "$0")/../third_party/ComfyUI/models"
get(){ # repo revision file folder
  local out="$4/$(basename "$3")"; [ -s "$out" ] && { echo "have $out"; return; }
  mkdir -p "$4"; curl -sSfL --retry 12 --retry-delay 15 --retry-all-errors -C - -o "$out.part" "https://huggingface.co/$1/resolve/$2/$3" && mv "$out.part" "$out" && echo "ok $out" || echo "FAILED $out"; }
T="Comfy-Org/TRELLIS.2 430a9d09b2"; P="Comfy-Org/Pixal3D 18e1dedea2"; K="Comfy-Org/Flux-2-Klein-4B 5b3abca5c0"
get $T clip_vision/dino_v3_vit_l.safetensors clip_vision
get $T vae/trellis_2_shape_vae_bf16.safetensors vae
get $T vae/trellis_2_texture_vae_bf16.safetensors vae
get $T diffusion_models/trellis_2_int8_convrot.safetensors diffusion_models
get $K split_files/vae/flux2-vae.safetensors vae
get $K split_files/text_encoders/qwen_3_4b_fp4_flux2.safetensors text_encoders
get black-forest-labs/FLUX.2-klein-4b-fp8 5b4408e593 flux-2-klein-4b-fp8.safetensors diffusion_models
F="unsloth/flux-3-image-klein-FP8 affde32464"   # FLUX Kommunity License, docs/licenses
getF(){ get $F "$1" "$2"; }
getF flux-3-image-klein-INT8-ConvRot.safetensors diffusion_models
getF flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors text_encoders
get $P clip_vision/dino_v3_L_naf_fp32.safetensors clip_vision
get $P diffusion_models/pixal3d_int8_convrot.safetensors diffusion_models
get $P diffusion_models/pixal3d_multiview_int8_convrot.safetensors diffusion_models
echo "finished"
