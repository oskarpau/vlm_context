"""Visualize saved token embeddings from multiple folders using shared t-SNE plots."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE


SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_PATHS: List[str] = [
	str(SCRIPT_DIR / "mlp_residual_output_cat"),
	str(SCRIPT_DIR / "mlp_residual_output_remote"),
]

BASE_COLORS: List[str] = [
	"tab:blue",
	"tab:orange",
	"tab:green",
	"tab:red",
	"tab:purple",
	"tab:brown",
	"tab:pink",
	"tab:gray",
	"tab:olive",
	"tab:cyan",
]


def _flatten_embeddings(tensor: np.ndarray) -> np.ndarray:
	"""Ensure embeddings are 2D (tokens, hidden)."""

	if tensor.ndim == 3:
		tensor = tensor.reshape(-1, tensor.shape[-1])
	if tensor.ndim != 2:
		raise ValueError(
			"Embeddings must be 2D after flattening. "
			f"Got array with shape {tensor.shape}."
		)
	return tensor.astype(np.float32, copy=False)


def load_embeddings(path: Path, include_special: bool) -> Dict[str, np.ndarray]:
	"""Load per-category embeddings from a .npz file."""

	data = np.load(path)

	required = {"visual_tokens", "text_tokens"}
	missing = required - set(data.files)
	if missing:
		raise KeyError(
			f"The embedding file is missing required arrays: {sorted(missing)}"
		)

	category_arrays: Dict[str, np.ndarray] = {
		"visual": _flatten_embeddings(data["visual_tokens"]),
		"text": _flatten_embeddings(data["text_tokens"]),
	}

	if include_special and "special_tokens" in data.files:
		special = _flatten_embeddings(data["special_tokens"])
		if special.size:
			category_arrays["special"] = special

	return {key: value for key, value in category_arrays.items() if value.size}


def project_to_2d(embeds: np.ndarray, seed: int = 42) -> np.ndarray:
	"""Run t-SNE to obtain a 2D projection of the embeddings."""

	n_samples = embeds.shape[0]
	if n_samples < 2:
		raise ValueError("Need at least two samples for t-SNE projection.")

	perplexity = min(30, max(5, (n_samples - 1) // 3))

	reducer = TSNE(
		n_components=2,
		perplexity=perplexity,
		metric="cosine",
		random_state=seed,
		init="pca",
		learning_rate="auto",
	)

	return reducer.fit_transform(embeds)


def plot_layer_grid(
	layer_points: Dict[str, np.ndarray],
	layer_labels: Dict[str, np.ndarray],
	color_map: Dict[str, str],
	title: str,
	output_path: Path | None = None,
) -> None:
	"""Plot a 2x2 grid (layers 07/15/23/31) with combined folder embeddings."""

	fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
	layer_order = ["layer_07", "layer_15", "layer_23", "layer_31"]

	for ax, layer_name in zip(axes.flat, layer_order):
		points = layer_points.get(layer_name)
		labels = layer_labels.get(layer_name)

		if points is None or labels is None:
			ax.set_visible(False)
			continue

		ordered_labels = [label for label in color_map if label in labels]
		for label in ordered_labels:
			mask = labels == label
			if not mask.any():
				continue
			ax.scatter(
				points[mask, 0],
				points[mask, 1],
				s=12,
				alpha=0.85,
				color=color_map[label],
				label=f"{label} ({mask.sum()})",
			)

		ax.set_title(f"Layer {layer_name.split('_')[-1]}")
		ax.set_xlabel("t-SNE-1")
		ax.set_ylabel("t-SNE-2")
		ax.grid(True, linestyle="--", alpha=0.4)
		ax.legend(loc="best", fontsize="small")

	fig.suptitle(title)

	if output_path:
		fig.savefig(output_path, dpi=200)
		print(f"Saved plot to {output_path}")
	else:
		plt.show()

	plt.close(fig)


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--folders",
		nargs="*",
		default=DEFAULT_PATHS,
		help="Directories containing layer_{xx}.npz embedding files.",
	)
	parser.add_argument(
		"--output",
		type=Path,
		default=None,
		help="Optional directory where plots should be written instead of shown.",
	)
	parser.add_argument(
		"--seed",
		type=int,
		default=42,
	help="Random seed for t-SNE to ensure reproducibility.",
	)
	parser.add_argument(
		"--include-special",
		action="store_true",
		help="Include special/padding tokens if stored alongside visual/text tokens.",
	)

	args = parser.parse_args()

	folders = [Path(folder) for folder in args.folders]
	if len(folders) < 2:
		raise ValueError("Provide at least two embedding folders to compare.")

	if args.output:
		args.output.mkdir(parents=True, exist_ok=True)

	layer_names = ["layer_07", "layer_15", "layer_23", "layer_31"]

	color_map: Dict[str, str] = {}
	used_folder_names: List[str] = []

	def assign_color(key: str) -> None:
		if key not in color_map:
			color_map[key] = BASE_COLORS[len(color_map) % len(BASE_COLORS)]

	layer_points: Dict[str, np.ndarray] = {}
	layer_labels: Dict[str, np.ndarray] = {}

	for layer_name in layer_names:
		combined_embeddings: List[np.ndarray] = []
		combined_labels: List[str] = []

		for folder in folders:
			if not folder.exists():
				print(f"Skipping missing folder: {folder}")
				continue

			layer_file = folder / f"{layer_name}.npz"
			if not layer_file.exists():
				print(f"Missing file {layer_file}, skipping.")
				continue

			try:
				category_arrays = load_embeddings(layer_file, include_special=args.include_special)
			except (KeyError, ValueError) as exc:
				print(f"Skipping {layer_file}: {exc}")
				continue

			if folder.name not in used_folder_names:
				used_folder_names.append(folder.name)

			for category, array in category_arrays.items():
				if array.shape[0] == 0:
					continue
				combined_embeddings.append(array)
				label = f"{folder.name}:{category}"
				assign_color(label)
				combined_labels.extend([label] * array.shape[0])

		if not combined_embeddings:
			print(f"No embeddings collected for layer {layer_name}, subplot will be hidden.")
			continue

		stacked = np.vstack(combined_embeddings)
		if stacked.shape[0] < 2:
			print(f"Not enough embeddings for layer {layer_name}, skipping.")
			continue

		embeds_2d = project_to_2d(stacked, seed=args.seed)
		layer_points[layer_name] = embeds_2d
		layer_labels[layer_name] = np.array(combined_labels)

	if not layer_points:
		raise RuntimeError("No valid embeddings found across the requested folders.")

	comparison_names = ", ".join(used_folder_names) if used_folder_names else "folders"
	title = f"Token embeddings comparison using t-SNE: {comparison_names}"

	output_file = None
	if args.output:
		output_file = args.output / "combined_layers.png"

	plot_layer_grid(
		layer_points=layer_points,
		layer_labels=layer_labels,
		color_map=color_map,
		title=title,
		output_path=output_file,
	)


if __name__ == "__main__":
	main()