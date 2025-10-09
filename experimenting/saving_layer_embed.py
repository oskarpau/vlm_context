import requests
from PIL import Image
import numpy as np

import torch
from transformers import AutoProcessor, LlavaForConditionalGeneration



# This function will be called after the forward pass of the MLP sub-layer
def save_mlp_residual_output(module, input, output):
    # input[0]: input to MLP (already includes residual from attention)
    # output: output of MLP before residual
    # The final output after residual is: input[0] + output
    
    residual_added = input[0] + output
    # For saving only the during the first iteration when the image is processed
    if residual_added.shape[1] > 1:
        # Save to file (e.g., numpy for easy inspection)
        np.save("experimenting/mlp_residual_output.npy", residual_added.cpu().detach().numpy())
        print("Saved MLP+residual output shape:", residual_added.shape)

model_id = "llava-hf/llava-1.5-7b-hf"
model = LlavaForConditionalGeneration.from_pretrained(
    model_id, 
    torch_dtype=torch.float16, 
    low_cpu_mem_usage=True, 
).to(0)

# Register the hook on a specific decoder layer (e.g., layer 0)
layer = model.model.language_model.layers[0]
handle = layer.mlp.register_forward_hook(save_mlp_residual_output)

processor = AutoProcessor.from_pretrained(model_id)

# Define a chat history and use `apply_chat_template` to get correctly formatted prompt
# Each value in "content" has to be a list of dicts with types ("text", "image") 
conversation = [
    {

      "role": "user",
      "content": [
          {"type": "text", "text": "What are these?"},
          {"type": "image"},
        ],
    },
]
prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)

image_file = "http://images.cocodataset.org/val2017/000000039769.jpg"
raw_image = Image.open(requests.get(image_file, stream=True).raw)
inputs = processor(images=raw_image, text=prompt, return_tensors='pt').to(0, torch.float16)

output = model.generate(**inputs, max_new_tokens=200, do_sample=False)
print(processor.decode(output[0][2:], skip_special_tokens=True))
