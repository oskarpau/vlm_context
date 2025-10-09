import requests
from PIL import Image
from pathlib import Path

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration

SCRIPT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = str(SCRIPT_DIR / "llava-hf/llava-1.5-7b-hf")

model = LlavaForConditionalGeneration.from_pretrained(
    MODEL_PATH, 
    torch_dtype=torch.float16, 
    low_cpu_mem_usage=True, 
).to(0)

print(model)

