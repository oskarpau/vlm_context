
# Visual contextual understanding of LLaVa v1.6 mistral 7B
TODO

# Development notes (CLEAR WHEN RELEASE!!!)
- When installing new packages, run this: `pip freeze > requirements.txt`
- If any packages were removed or changed in someone else's commit, run: `pip-sync requirements.txt`
- `MARKDOWN CHEAT SHEET:`https://images.ctfassets.net/wp1lcwdav1p1/4Kz1Ao27PejcyFuWZ93hDy/a1b82cf0db13252cd76763ac529a6285/Screenshot_2024-12-17_at_18.51.54.png


## Results
TODO

## Why LLaVa v1.6 mistral 7B
TODO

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

### For computing and plottinf embedding similarities of two folders with embeddings
Run `compute_and_plot_embed_sim_two_folders.py`

## Citations
Towards Interpreting Visual Information Processing in Vision-Language Models




