"""
Plot token embedding similarities across transformer layers.
USAGE:
1. Run saving_layer_embed.py with two different output dirs and prompts.
2. Run this script with correct paths.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_PATHS: List[str] = [
	str(SCRIPT_DIR / "mlp_residual_output_cat"),
	str(SCRIPT_DIR / "mlp_residual_output_remote"),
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
	files = set(data.files)

	token_keys = {"visual_tokens", "text_tokens"}
	rotary_cos_keys = {"visual_cos", "text_cos"}

	category_arrays: Dict[str, np.ndarray] = {}

	if token_keys <= files:
		category_arrays["visual"] = _flatten_embeddings(data["visual_tokens"])
		category_arrays["text"] = _flatten_embeddings(data["text_tokens"])
		if include_special and "special_tokens" in files:
			special = _flatten_embeddings(data["special_tokens"])
			if special.size:
				category_arrays["special"] = special
	elif rotary_cos_keys <= files:
		def _combine(prefix: str) -> np.ndarray:
			cos = data[f"{prefix}_cos"]
			sin = data[f"{prefix}_sin"]
			combined = np.concatenate([cos, sin], axis=-1)
			return _flatten_embeddings(combined)

		category_arrays["visual"] = _combine("visual")
		category_arrays["text"] = _combine("text")
		if include_special and "special_cos" in files and "special_sin" in files:
			special = _combine("special")
			if special.size:
				category_arrays["special"] = special
	else:
		raise KeyError("Unrecognized embedding file structure: missing expected arrays.")

	return {key: value for key, value in category_arrays.items() if value.size}


def _mean_cosine_similarity(
	a: np.ndarray,
	b: np.ndarray,
	*,
	debug_label: str | None = None,
) -> float:
	"""Compute the average cosine similarity between two embedding sets.

	When ``debug_label`` is provided, also print per-token mean similarities where
	each token embedding from ``a`` is compared to all token embeddings from ``b``.
	"""
	import numpy as np
	from numpy.linalg import norm
	print(a.shape)
	print(b.shape)

	cosine = np.sum(a * b, axis=1) / (norm(a, axis=1) * norm(b, axis=1))
	print("Cosine Similarity:", cosine)
	mean_cosine = cosine
	return mean_cosine
		# if a.size == 0 or b.size == 0:
		# 	return float("nan")

	# length = min(a.shape[0], b.shape[0])
	# if length == 0:
	# 	return float("nan")

	# a_slice = a[:length]
	# b_slice = b[:length]

	# a_norms = np.linalg.norm(a_slice, axis=1)
	# b_norms = np.linalg.norm(b_slice, axis=1)
	# valid = (a_norms > 0) & (b_norms > 0)
	# if not valid.any():
	# 	return float("nan")

	# a_valid = a_slice[valid]
	# b_valid = b_slice[valid]
	# denominator = a_norms[valid] * b_norms[valid]
	# cosines = np.sum(a_valid * b_valid, axis=1) / denominator
	# mean_cosine = float(cosines.mean())

	# if debug_label is not None:
	# 	# Compare every token from ``a`` against every token from ``b`` and
	# 	# print the per-token average similarities.
	# 	a_unit = a_valid / a_norms[valid][:, None]
	# 	b_unit = b_valid / b_norms[valid][:, None]
	# 	pairwise = a_unit @ b_unit.T
	# 	per_token = pairwise.mean(axis=1)

	# 	print(f"{debug_label} per-token mean cosine similarities ({per_token.size} tokens):")
	# 	for idx, value in enumerate(per_token, start=1):
	# 		print(f"  token_{idx:03d}: {value:.6f}")

	# return mean_cosine


def _gather_layer_variants(folder: Path) -> Dict[str, Dict[str, Path]]:
	variants: Dict[str, Dict[str, Path]] = defaultdict(dict)
	for path in sorted(folder.glob("layer_*.npz")):
		stem = path.stem
		if stem.endswith("_postattn"):
			base = stem[: -len("_postattn")]
			variants[base]["post_attention"] = path
		elif stem.endswith("_rotary"):
			base = stem[: -len("_rotary")]
			variants[base]["rotary"] = path
		else:
			variants[stem]["mlp"] = path

	final_norm = folder / "final_norm.npz"
	if final_norm.exists():
		variants["layer_final_norm"]["final_norm"] = final_norm

	return variants


def compute_layer_similarities(
	folder_a: Path,
	folder_b: Path,
	include_special: bool = False,
) -> Dict[str, Dict[str, Dict[str, float]]]:
	"""Return per-layer similarities keyed by component (MLP/post-attention/rotary/final norm)."""

	files_a = _gather_layer_variants(folder_a)
	files_b = _gather_layer_variants(folder_b)
	shared_layers = sorted(set(files_a) & set(files_b))

	similarities: Dict[str, Dict[str, Dict[str, float]]] = {}

	for layer_name in shared_layers:
		layer_variants: Dict[str, Dict[str, float]] = {}
		for variant in ("mlp", "post_attention", "rotary", "final_norm"):
			if variant not in files_a[layer_name] or variant not in files_b[layer_name]:
				continue
			try:
				arrays_a = load_embeddings(files_a[layer_name][variant], include_special)
				arrays_b = load_embeddings(files_b[layer_name][variant], include_special)
			except (KeyError, ValueError) as exc:
				print(f"Skipping {layer_name} ({variant}): {exc}")
				continue

			text_sim = float("nan")
			visual_sim = float("nan")

			if "text" in arrays_a and "text" in arrays_b:
				text_sim = _mean_cosine_similarity(arrays_a["text"], arrays_b["text"])
			if "visual" in arrays_a and "visual" in arrays_b:
				debug_label = f"{layer_name} [{variant}] visual"
				visual_sim = _mean_cosine_similarity(
					arrays_a["visual"],
					arrays_b["visual"],
					debug_label=debug_label,
				)

			layer_variants[variant] = {
				"text": text_sim,
				"visual": visual_sim,
			}

		if layer_variants:
			similarities[layer_name] = layer_variants
		break
	return similarities


def parse_layer_index(layer_name: str) -> int:
	"""Extract the numeric index from a layer filename like 'layer_07'."""

	try:
		return int(layer_name.split("_")[-1])
	except (ValueError, IndexError):
		raise ValueError(f"Unexpected layer name format: {layer_name}") from None


def plot_similarities(
	similarities: Dict[str, Dict[str, Dict[str, float]]],
	pair_label: str,
	output_path: Path | None = None,
) -> None:
	if not similarities:
		raise RuntimeError("No overlapping layers found across the provided folders.")

	variant_order = [
		variant
		for variant in ("mlp", "post_attention", "rotary", "final_norm")
		if any(variant in sims for sims in similarities.values())
	]
	if not variant_order:
		raise RuntimeError("No comparable component variants found (expected MLP or post-attention embeddings).")

	layer_names = sorted(
		similarities.keys(),
		key=lambda name: parse_layer_index(name) if name != "layer_final_norm" else float("inf"),
	)

	layer_indices: List[int] = []
	for name in layer_names:
		if name == "layer_final_norm":
			next_index = (layer_indices[-1] + 1) if layer_indices else 0
			layer_indices.append(next_index)
		else:
			layer_indices.append(parse_layer_index(name))

	fig, ax = plt.subplots(figsize=(10, 6))
	style_map = {
		"mlp": {"linestyle": "-", "marker": "o", "label_prefix": "MLP"},
		"post_attention": {"linestyle": "--", "marker": "s", "label_prefix": "Attention"},
		"rotary": {"linestyle": "-.", "marker": "^", "label_prefix": "Rotary"},
		"final_norm": {"linestyle": ":", "marker": "d", "label_prefix": "Final norm"},
	}

	for variant in variant_order:
		text_scores = [similarities[name][variant]["text"] if variant in similarities[name] else float("nan") for name in layer_names]
		visual_scores = [similarities[name][variant]["visual"] if variant in similarities[name] else float("nan") for name in layer_names]

		style = style_map.get(variant, {})
		label_prefix = style.get("label_prefix", variant.replace("_", " ").title())

		ax.plot(
			layer_indices,
			text_scores,
			linestyle=style.get("linestyle", "-"),
			marker=style.get("marker", "o"),
			label=f"{label_prefix} text",
		)
		ax.plot(
			layer_indices,
			visual_scores,
			linestyle=style.get("linestyle", "-"),
			marker=style.get("marker", "s"),
			label=f"{label_prefix} image",
		)

	ax.set_title(f"Embedding similarity by layer: {pair_label}")
	ax.set_xlabel("Layer index")
	ax.set_ylabel("Cosine similarity")
	ax.set_ylim(-1.05, 1.05)
	ax.grid(True, linestyle="--", alpha=0.4)
	ax.legend()

	tick_labels = [
		name.replace("layer_", "") if name != "layer_final_norm" else "final"
		for name in layer_names
	]
	ax.set_xticks(layer_indices)
	ax.set_xticklabels(tick_labels, rotation=45, ha="right")

	fig.tight_layout()

	if output_path:
		output_path.parent.mkdir(parents=True, exist_ok=True)
		fig.savefig(output_path, dpi=200, bbox_inches="tight")
		print(f"Saved similarity plot to {output_path}")
	else:
		plt.show()

	plt.close(fig)


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--folders",
		nargs="*",
		default=DEFAULT_PATHS,
		help="Two directories containing layer_{xx}.npz embedding files.",
	)
	parser.add_argument(
		"--include-special",
		action="store_true",
		help="Include special/padding tokens if stored alongside visual/text tokens.",
	)
	parser.add_argument(
		"--output",
		type=Path,
		default=None,
		help="Optional file to save the plot instead of displaying it.",
	)

	args = parser.parse_args()

	if len(args.folders) < 2:
		raise ValueError("Provide at least two embedding folders to compare.")

	folder_a = Path(args.folders[0])
	folder_b = Path(args.folders[1])

	if not folder_a.exists() or not folder_b.exists():
		raise FileNotFoundError("Both folders must exist to compute similarities.")

	similarities = compute_layer_similarities(
		folder_a, folder_b, include_special=args.include_special
	)

	pair_label = f"{folder_a.name} vs {folder_b.name}"

	plot_output = args.output
	if plot_output and plot_output.is_dir():
		plot_output = plot_output / "layer_similarity.png"

	plot_similarities(similarities, pair_label=pair_label, output_path=plot_output)

	variant_order = [
		variant
		for variant in ("mlp", "post_attention", "rotary", "final_norm")
		if any(variant in sims for sims in similarities.values())
	]
	for layer_name in sorted(similarities.keys(), key=parse_layer_index):
		for variant in variant_order:
			if variant not in similarities[layer_name]:
				continue
			scores = similarities[layer_name][variant]
			label_map = {
				"mlp": "mlp",
				"post_attention": "post_attn",
				"rotary": "rotary",
				"final_norm": "final_norm",
			}
			label = label_map.get(variant, variant)
			print(
				f"{layer_name} [{label}]: text={scores['text']:.4f} visual={scores['visual']:.4f}"
			)


if __name__ == "__main__":
	main()