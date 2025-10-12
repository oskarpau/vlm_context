"""Command-line helper for visualising per-layer cosine similarities.

Usage overview:
1. Generate two folders of embeddings using ``saving_layer_embed.py`` (same
	image, different prompts or vice versa).
2. Run this script pointing to those folders to produce a layer-by-layer chart.

The heavy lifting for reading arrays and computing cosine similarity lives in
``compute_layer_similarities``; this script focuses on presentation and CLI UX.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

from compute_layer_similarities import compute_layer_similarities

SCRIPT_DIR = Path(__file__).resolve().parent

# Provide a sensible default comparing two example capture folders so running
# the script without arguments still demonstrates the workflow.
DEFAULT_PATHS: List[str] = [
	str(SCRIPT_DIR / "mlp_residual_output_cat"),
	str(SCRIPT_DIR / "mlp_residual_output_remote"),
]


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
	"""Render cosine similarities for text/visual tokens across layers.

	Parameters
	----------
	similarities:
		Nested mapping produced by ``compute_layer_similarities`` where the first
		level is layer name (``layer_00``), second level is component variant
		(``mlp``/``post_attention``/``rotary``/``final_norm``) and the innermost
		mapping holds ``{"text": float, "visual": float}`` cosine scores.
	pair_label:
		Human-friendly label used for the plot title (e.g., ``"cat vs dog"``).
	output_path:
		Optional filesystem path; when provided the figure is saved instead of
		shown interactively.
	"""
	if not similarities:
		raise RuntimeError("No overlapping layers found across the provided folders.")

	# Filter the variants list down to only those present in the comparison; this
	# prevents empty legends and lines when, say, rotary caches weren't captured.
	variant_order = [
		variant
		for variant in ("mlp", "post_attention", "rotary", "final_norm")
		if any(variant in sims for sims in similarities.values())
	]
	if not variant_order:
		raise RuntimeError("No comparable component variants found (expected MLP or post-attention embeddings).")

	# Sort layer keys numerically, but ensure ``layer_final_norm`` appears at the
	# end so the final RMSNorm point is plotted to the right of decoder layers.
	layer_names = sorted(
		similarities.keys(),
		key=lambda name: parse_layer_index(name) if name != "layer_final_norm" else float("inf"),
	)

	# Build x-axis indices mirroring the sort above. ``layer_final_norm`` gets the
	# next integer after the last decoder layer so lines remain contiguous.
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
		# Each variant supplies one line for text tokens and one for visual tokens.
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
	"""Parse CLI arguments, compute similarities, plot, and print a summary."""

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

	# Guard against typos early; computing similarities loads dozens of files and
	# would otherwise fail deeper inside the stack.
	if not folder_a.exists() or not folder_b.exists():
		raise FileNotFoundError("Both folders must exist to compute similarities.")

	similarities = compute_layer_similarities(
		folder_a, folder_b, include_special=args.include_special
	)

	pair_label = f"{folder_a.name} vs {folder_b.name}"

	# If the caller passed a directory, synthesise a filename; otherwise respect
	# the explicit path.
	plot_output = args.output
	if plot_output and plot_output.is_dir():
		plot_output = plot_output / "layer_similarity.png"

	plot_similarities(similarities, pair_label=pair_label, output_path=plot_output)

	# Emit a textual summary to the console so callers can capture numeric values
	# (e.g., for spreadsheets) without parsing the image.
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