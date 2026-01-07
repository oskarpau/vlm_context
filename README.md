
# Visual contextual understanding of LLaVa v1.6 mistral 7B

## Requirements
- Miniconda or Anaconda

If using Miniconda and Windows, then install for `Just me` over `All users` is recommended so it could be added to the PATH.

## Install
### Creating the environment
```
conda create -n vlm_context python=3.10.18 -y
conda activate vlm_context
pip install -r requirements.txt

```
### Installing the model
Run `download_locally.py`


## Usage
### Saving images to the database
Run `image_questions_saving_qui.py` for saving images to the database. All formats should be supported, but when copying to the clipboard, the images are usually converted to `.png` anyway so don't be suprised if `jpg` is saved as `png`.

### For calculating mean embeddings similarities for each layer for the entire dataset
Run `run_model_and_calculate_mean_sim_for_dataset.py`

### For plotting mean embeddings similarities for each layer for the entire dataset
Run `run_model_and_calculate_mean_sim_for_dataset.py`

### For saving layer embeddings manually for specific prompt and image
Run `saving_layer_embed.py`

### For computing and plotting embedding similarities of two folders with embeddings
Run `compute_and_plot_embed_sim_two_folders.py`

## Citations
Towards Interpreting Visual Information Processing in Vision-Language Models




