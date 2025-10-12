"""Utility for capturing intermediate LLaVA token embeddings for later analysis."""

# Standard library imports
import requests
from pathlib import Path
from typing import Union

# Third-party imports
import numpy as np
from PIL import Image

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

# ---------------------------------------------------------------------------
# Configuration parameters and model initialisation
# ---------------------------------------------------------------------------

# Default prompt/output directory used when running the script directly.
PROMPT = "Describe the remotes to me"
OUTPUT_DIR = "experimenting/mlp_residual_output_remote"

SCRIPT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = str(SCRIPT_DIR / "llava-hf/llava-1.5-7b-hf")

# Load the model once at module import so subsequent calls reuse the weights.
# The weights are moved to GPU 0 (if available) and kept in float16 to reduce
# memory footprint.
model = LlavaForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True,
).to(0)


def make_mlp_hook(
    visual_token_indices: np.ndarray,
    text_token_indices: np.ndarray,
    special_token_indices: np.ndarray,
    output_path: Path,
):
    """Create a forward hook that stores token embeddings grouped by modality/category."""

    # Guard flag to ensure we only capture the first forward pass (prompt
    # tokens) and skip subsequent decoder steps.
    saved = False

    def hook(module, module_input, module_output):
        nonlocal saved
        if saved:
            return

        # The MLP residual stream is the pre-activation residual plus the MLP
        # output. We explicitly reconstruct the residual the same way the
        # residual connection does so we capture the exact representation that
        # feeds the next layer.
        residual_added = module_input[0] + module_output
        total_tokens = residual_added.shape[1]

        expected_tokens = (
            len(visual_token_indices)
            + len(text_token_indices)
            + len(special_token_indices)
        )

        if total_tokens != expected_tokens:
            # Skip decoding steps (usually length 1) or unexpected shapes.
            return

        # Convert to CPU float32 NumPy for easy downstream handling.
        residual_np = residual_added.detach().to(torch.float32).cpu().numpy()

        # Slice embeddings into modality-specific groups using precomputed
        # indices so that downstream tooling can compare text/visual splits.
        visual_tokens = residual_np[:, visual_token_indices, :]
        text_tokens = residual_np[:, text_token_indices, :]
        special_tokens = residual_np[:, special_token_indices, :]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_path,
            visual_tokens=visual_tokens,
            text_tokens=text_tokens,
            special_tokens=special_tokens,
            visual_indices=visual_token_indices,
            text_indices=text_token_indices,
            special_indices=special_token_indices,
        )

        saved = True

    return hook

# Hook for saving embeddings after attention (after add & norm, before MLP)
def make_post_attention_hook(
    visual_token_indices: np.ndarray,
    text_token_indices: np.ndarray,
    special_token_indices: np.ndarray,
    output_path: Path,
):
    """Create a forward hook that stores token embeddings after attention (after add & norm, before MLP)."""
    saved = False

    def hook(module, module_input, module_output):
        nonlocal saved
        if saved:
            return
        # module_output is the output of the attention layer
        # In LLaMA, the output is typically normalized before MLP
        # We save the normalized output
        # Post-attention representations are captured before the MLP to compare
        # how attention alone transforms tokens.
        normed_output = module_output.detach().to(torch.float32).cpu().numpy()
        total_tokens = normed_output.shape[1]
        expected_tokens = (
            len(visual_token_indices)
            + len(text_token_indices)
            + len(special_token_indices)
        )
        if total_tokens != expected_tokens:
            return
        visual_tokens = normed_output[:, visual_token_indices, :]
        text_tokens = normed_output[:, text_token_indices, :]
        special_tokens = normed_output[:, special_token_indices, :]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_path,
            visual_tokens=visual_tokens,
            text_tokens=text_tokens,
            special_tokens=special_tokens,
            visual_indices=visual_token_indices,
            text_indices=text_token_indices,
            special_indices=special_token_indices,
        )
        saved = True
    return hook


def make_final_norm_hook(
    visual_token_indices: np.ndarray,
    text_token_indices: np.ndarray,
    special_token_indices: np.ndarray,
    output_path: Path,
):
    """Hook to capture the final language-model RMSNorm output."""

    saved = False

    def hook(module, module_input, module_output):
        nonlocal saved
        if saved:
            return

        # The final RMSNorm sits just before the LM head; capturing it yields a
        # comparable representation to most LLaMA analyses.
        hidden = module_output.detach().to(torch.float32).cpu().numpy()
        total_tokens = hidden.shape[1]
        expected_tokens = (
            len(visual_token_indices)
            + len(text_token_indices)
            + len(special_token_indices)
        )

        if total_tokens != expected_tokens:
            return

        visual_tokens = hidden[:, visual_token_indices, :]
        text_tokens = hidden[:, text_token_indices, :]
        special_tokens = hidden[:, special_token_indices, :]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_path,
            visual_tokens=visual_tokens,
            text_tokens=text_tokens,
            special_tokens=special_tokens,
            visual_indices=visual_token_indices,
            text_indices=text_token_indices,
            special_indices=special_token_indices,
        )


        saved = True

    return hook


def make_rotary_hook(
    visual_token_indices: np.ndarray,
    text_token_indices: np.ndarray,
    special_token_indices: np.ndarray,
    output_path: Path,
):
    """Hook to capture cosine/sine caches emitted by rotary embeddings."""

    saved = False

    def hook(module, module_input, module_output):
        nonlocal saved
        if saved:
            return

        # Rotary embeddings expose cached cos/sin tables; we record them to
        # inspect whether attention alignment changes across prompts.
        if not isinstance(module_output, (tuple, list)) or len(module_output) < 2:
            return

        cos, sin = module_output[0], module_output[1]
        if cos is None or sin is None:
            return

        cos_np = cos.detach().to(torch.float32).cpu().numpy()
        sin_np = sin.detach().to(torch.float32).cpu().numpy()

        # Expect (batch, seq_len, dim) or (seq_len, dim)
        if cos_np.ndim == 2:
            cos_np = cos_np[None, ...]
            sin_np = sin_np[None, ...]

        if cos_np.ndim != 3:
            return

        total_tokens = cos_np.shape[1]
        expected_tokens = (
            len(visual_token_indices)
            + len(text_token_indices)
            + len(special_token_indices)
        )

        if total_tokens != expected_tokens:
            return

        visual_cos = cos_np[:, visual_token_indices, :]
        text_cos = cos_np[:, text_token_indices, :]
        special_cos = cos_np[:, special_token_indices, :]

        visual_sin = sin_np[:, visual_token_indices, :]
        text_sin = sin_np[:, text_token_indices, :]
        special_sin = sin_np[:, special_token_indices, :]

        output_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            output_path,
            visual_cos=visual_cos,
            text_cos=text_cos,
            special_cos=special_cos,
            visual_sin=visual_sin,
            text_sin=text_sin,
            special_sin=special_sin,
            visual_indices=visual_token_indices,
            text_indices=text_token_indices,
            special_indices=special_token_indices,
        )

        saved = True

    return hook


DEFAULT_IMAGE_URL = "http://images.cocodataset.org/val2017/000000039769.jpg"

# Processor handles both tokenization and image preprocessing.
processor = AutoProcessor.from_pretrained(MODEL_PATH)


def _load_image(image_source: Union[str, Path]) -> Image.Image:
    path_str = str(image_source)
    if path_str.startswith("http://") or path_str.startswith("https://"):
        return Image.open(requests.get(path_str, stream=True).raw)
    return Image.open(image_source)


def capture_token_embeddings(
    prompt: str,
    output_dir: Union[str, Path],
    image_source: Union[str, Path] = DEFAULT_IMAGE_URL,
    max_new_tokens: int = 1,
) -> str:
    """Capture token embeddings for a given prompt and save them to ``output_dir``."""

    # ------------------------------------------------------------------
    # Prepare prompt and inputs
    # ------------------------------------------------------------------
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image"},
            ],
        },
    ]

    formatted_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    raw_image = _load_image(image_source)

    device = model.device
    inputs = processor(images=raw_image, text=formatted_prompt, return_tensors="pt").to(device)
    inputs = inputs.to(device, dtype=torch.float16)

    tokenizer = processor.tokenizer

    # Inspect the tokenised prompt to pre-compute masks that assign each input
    # token to visual/text/special categories. This lets the hooks split the
    # tensors efficiently without re-tokenising.
    input_ids = inputs["input_ids"][0].detach().cpu().numpy()
    attention_mask = inputs["attention_mask"][0].detach().cpu().numpy()

    image_token_id = getattr(model.config, "image_token_index", None)

    visual_mask = input_ids == image_token_id

    special_token_ids = set(tokenizer.all_special_ids or [])

    def _add_token_id(container: set[int], value):
        if value is None:
            return
        if isinstance(value, (list, tuple)):
            for v in value:
                if v is not None:
                    container.add(int(v))
        else:
            container.add(int(value))

    for attr in ("pad_token_id", "bos_token_id", "eos_token_id"):
        _add_token_id(special_token_ids, getattr(tokenizer, attr, None))
        _add_token_id(special_token_ids, getattr(model.config, attr, None))

    if image_token_id in special_token_ids:
        special_token_ids.remove(image_token_id)

    pad_mask = attention_mask == 0
    core_special_mask = np.isin(input_ids, list(special_token_ids))
    special_mask = pad_mask | ((attention_mask == 1) & core_special_mask)

    text_mask = (attention_mask == 1) & ~(visual_mask | core_special_mask)

    visual_indices = np.nonzero(visual_mask)[0]
    text_indices = np.nonzero(text_mask)[0]
    special_indices = np.nonzero(special_mask)[0]

    print(
        "Token categorisation:",
        f"total={len(input_ids)}, visual={len(visual_indices)}, text={len(text_indices)}, special={len(special_indices)}",
    )

    hook_handles = []
    layers = model.model.language_model.layers
    for layer_idx in range(0, len(layers), 1):
        output_path = output_dir / f"layer_{layer_idx:02d}.npz"
        handle = layers[layer_idx].mlp.register_forward_hook(
            make_mlp_hook(visual_indices, text_indices, special_indices, output_path)
        )
        hook_handles.append(handle)

        output_path_attn = output_dir / f"layer_{layer_idx:02d}_postattn.npz"
        handle_attn = layers[layer_idx].post_attention_layernorm.register_forward_hook(
            make_post_attention_hook(visual_indices, text_indices, special_indices, output_path_attn)
        )
        hook_handles.append(handle_attn)

    # Also capture the final RMSNorm output to see the model's representation
    # just before decoding and the rotary caches shared by all layers.
    final_norm_path = output_dir / "final_norm.npz"
    handle_final_norm = model.model.language_model.norm.register_forward_hook(
        make_final_norm_hook(visual_indices, text_indices, special_indices, final_norm_path)
    )
    hook_handles.append(handle_final_norm)

    rotary_path = output_dir / "rotary_cache.npz"
    handle_rotary = model.model.language_model.rotary_emb.register_forward_hook(
        make_rotary_hook(visual_indices, text_indices, special_indices, rotary_path)
    )
    hook_handles.append(handle_rotary)

    output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    decoded = processor.decode(output[0][2:], skip_special_tokens=True)
    print(decoded)

    # Always remove hooks to avoid leaking references if the caller executes
    # multiple captures within the same process.
    for handle in hook_handles:
        handle.remove()

    return decoded


if __name__ == "__main__":
    capture_token_embeddings(
        prompt=PROMPT,
        output_dir=Path(OUTPUT_DIR),
    )
