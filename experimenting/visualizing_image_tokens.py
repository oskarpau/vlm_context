"""Visualize saved token embeddings in 2D using UMAP and matplotlib."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap

path_to_embeds = "experimenting/mlp_residual_output.npy"

def load_embeddings(path: Path) -> np.ndarray:
	"""Load an embedding tensor saved via ``numpy.save``.

	The saved array is expected to have shape ``(batch, seq_len, hidden)`` or
	``(seq_len, hidden)``. Batches are flattened automatically.
	"""

	embeds = np.load(path)

	if embeds.ndim == 3:
		# Collapse batch dimension while preserving token order.
		embeds = embeds.reshape(-1, embeds.shape[-1])
	elif embeds.ndim != 2:
		raise ValueError(
			"Embeddings must be a 2D or 3D array. "
			f"Received array with shape {embeds.shape}."
		)

	return embeds.astype(np.float32, copy=False)


def project_to_2d(embeds: np.ndarray, seed: int = 42) -> np.ndarray:
	"""Run UMAP to obtain a 2D projection of the embeddings."""

	reducer = umap.UMAP(
		n_components=2,
		metric="cosine",
		n_neighbors=min(15, embeds.shape[0] - 1) if embeds.shape[0] > 1 else 1,
		random_state=seed,
	)

	return reducer.fit_transform(embeds)


def plot_2d_projection(points_2d: np.ndarray, output_path: Path | None = None) -> None:
	"""Plot the 2D projection and optionally save the figure."""

	fig, ax = plt.subplots(figsize=(8, 6))

	# Color points by token position for a quick visual cue.
	colors = np.linspace(0, 1, len(points_2d)) if len(points_2d) > 0 else None
	scatter = ax.scatter(points_2d[:, 0], points_2d[:, 1], c=colors, cmap="viridis", s=12, alpha=0.8)

	ax.set_title("Token Embeddings projected with UMAP")
	ax.set_xlabel("UMAP-1")
	ax.set_ylabel("UMAP-2")
	ax.grid(True, linestyle="--", alpha=0.4)

	if colors is not None:
		fig.colorbar(scatter, ax=ax, label="Token index")

	fig.tight_layout()

	if output_path:
		fig.savefig(output_path, dpi=200)
		print(f"Saved plot to {output_path}")
	else:
		plt.show()

	plt.close(fig)


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--embeds",
		type=Path,
		default=Path(path_to_embeds),
		help="Path to the .npy file containing saved embeddings.",
	)
	parser.add_argument(
		"--output",
		type=Path,
		default=None,
		help="Optional path to save the generated plot instead of displaying it.",
	)
	parser.add_argument(
		"--seed",
		type=int,
		default=42,
		help="Random seed for UMAP to ensure reproducibility.",
	)

	args = parser.parse_args()

	embeds = load_embeddings(args.embeds)
	print(f"Loaded embeddings with shape {embeds.shape}")

	if embeds.shape[0] < 2:
		raise ValueError(
			"Need at least two token embeddings to project with UMAP. "
			f"Found {embeds.shape[0]} rows."
		)

	embeds_2d = project_to_2d(embeds, seed=args.seed)
	print("Computed 2D projection with UMAP.")

	plot_2d_projection(embeds_2d, args.output)


if __name__ == "__main__":
	main()