from huggingface_hub import snapshot_download

local_dir = snapshot_download(repo_id="llava-hf/llava-1.5-7b-hf", local_dir="llava-hf/llava-1.5-7b-hf", resume_download=True)
print("Model saved to:", local_dir)
