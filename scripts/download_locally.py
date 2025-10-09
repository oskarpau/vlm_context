from huggingface_hub import snapshot_download
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent.parent
MODEL_SAVE_PATH = str(SCRIPT_DIR / "llava-hf/llava-1.5-7b-hf")

local_dir = snapshot_download(repo_id="llava-hf/llava-1.5-7b-hf", local_dir=MODEL_SAVE_PATH, resume_download=True)
print("Model saved to:", local_dir)
