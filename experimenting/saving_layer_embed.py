import requests
from pathlib import Path

import numpy as np
from PIL import Image

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

SCRIPT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = str(SCRIPT_DIR / "llava-hf/llava-1.5-7b-hf")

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

    saved = False

    def hook(module, module_input, module_output):
        nonlocal saved
        if saved:
            return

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

        residual_np = residual_added.detach().to(torch.float32).cpu().numpy()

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

        print(
            "Saved token embeddings:",
            f"visual={visual_tokens.shape}, text={text_tokens.shape}, special={special_tokens.shape}"
        )

        saved = True

    return hook


OUTPUT_DIR = Path("experimenting/mlp_residual_output_remote")

processor = AutoProcessor.from_pretrained(MODEL_PATH)

# Define a chat history and use `apply_chat_template` to get correctly formatted prompt
# Each value in "content" has to be a list of dicts with types ("text", "image") 
conversation = [
    {

      "role": "user",
      "content": [
          {"type": "text", "text": "Describe the remotes to me"},
          {"type": "image"},
        ],
    },
]
prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

image_file = "http://images.cocodataset.org/val2017/000000039769.jpg"
raw_image = Image.open(requests.get(image_file, stream=True).raw)
inputs = processor(images=raw_image, text=prompt, return_tensors='pt').to(0, torch.float16)

tokenizer = processor.tokenizer

input_ids = inputs['input_ids'][0].detach().cpu().numpy()
attention_mask = inputs['attention_mask'][0].detach().cpu().numpy()

image_token_id = getattr(model.config, "image_token_index", None)

visual_mask = (input_ids == image_token_id)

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

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

hook_handles = []
layers = model.model.language_model.layers
for layer_idx in range(7, len(layers), 8):
    output_path = OUTPUT_DIR / f"layer_{layer_idx:02d}.npz"
    handle = layers[layer_idx].mlp.register_forward_hook(
        make_mlp_hook(visual_indices, text_indices, special_indices, output_path)
    )
    hook_handles.append(handle)

output = model.generate(**inputs, max_new_tokens=200, do_sample=False)
print(processor.decode(output[0][2:], skip_special_tokens=True))

for handle in hook_handles:
    handle.remove()
