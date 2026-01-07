"""Visualize per-layer embedding similarities for each prompt type.

This script reads the running averages produced by
``calculating_mean_embed_sim_dataset.py`` and plots the evolution of cosine
similarities for each transformer layer. Multiple prompt types are shown as
stacked subplots within a single figure so that trends are easy to compare at a
glance.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Repository structure helpers and constants
# ---------------------------------------------------------------------------

# Resolve the repository root so the script can be executed from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Default location of the cumulative statistics produced by the dataset runner.
DEFAULT_JSON = PROJECT_ROOT / "dataset" / "running_averages.json"

# The dataset pipeline always iterates prompts in this order; mirroring it keeps
# plots predictable and aligns with JSON structure.
PROMPT_ORDER = ("describe", "polling", "qa")
# Variants correspond to different capture points in the transformer stack.
VARIANT_ORDER = ("mlp", "post_attention", "rotary", "final_norm")
# Metrics computed for each capture (currently cosine similarity for text/image).
METRICS = ("text", "visual")
# The LLaVA model has 32 transformer decoder blocks, so layer indices range
# 0-31. The ``final_norm`` capture is mapped to index 31 for plotting purposes.
LAYER_COUNT = 32

# Colours assigned to each variant so plots remain consistent across prompts.
VARIANT_COLORS: Dict[str, str] = {
	"mlp": "tab:blue",
	"post_attention": "tab:orange",
	"rotary": "tab:green",
	"final_norm": "tab:red",
}

# Plot styles to differentiate text vs. visual similarities within the same
# variant (solid circles for text, dashed squares for visual).
METRIC_STYLES: Dict[str, Dict[str, str]] = {
	"text": {"linestyle": "-", "marker": "o"},
	"visual": {"linestyle": "--", "marker": "s"},
}


@dataclass
class PromptPlotData:
	"""Container for the data required to render a single prompt subplot."""

	prompt: str
	variants: Dict[str, Dict[str, List[float]]]


def _load_stats(path: Path) -> Dict:
	"""Load the JSON statistics file and return the raw dict structure."""

	with path.open("r", encoding="utf-8") as fh:
		return json.load(fh)


def _parse_layer_index(layer_name: str) -> int | None:
	"""Convert keys like ``layer_07`` or ``layer_final_norm`` into indices.

	The dataset runner stores per-layer metrics under human-readable keys. This
	function translates them into numeric layer positions so that the plot can be
	built using simple lists indexed by layer number.
	"""

	if layer_name == "layer_final_norm":
		# Treat the final RMSNorm as layer 31 so that it appears at the far right.
		return LAYER_COUNT - 1
	if not layer_name.startswith("layer_"):
		return None
	parts = layer_name.split("_")
	if len(parts) < 2:
		return None
	try:
		return int(parts[1])
	except ValueError:
		return None


def _blank_series() -> Dict[str, List[float]]:
	"""Initialise a per-metric series filled with NaNs for all layers."""

	return {metric: [float("nan")] * LAYER_COUNT for metric in METRICS}


def _collect_prompt_series(stats: Dict) -> List[PromptPlotData]:
	"""Transform JSON stats into arrays convenient for plotting.

	The JSON structure is nested ``prompt -> variant -> layer -> metric``. This
	function converts that hierarchy into dense lists of length ``LAYER_COUNT``
	for every metric so that plotting routines can simply iterate and draw lines.
	"""

	layer_averages = stats.get("layer_averages", {})
	prompt_series: List[PromptPlotData] = []

	for prompt in PROMPT_ORDER:
		prompt_layers = layer_averages.get(prompt, {})
		variants: Dict[str, Dict[str, List[float]]] = {}
		for variant in VARIANT_ORDER:
			variant_layers = prompt_layers.get(variant, {})
			series = _blank_series()
			for layer_name, metrics_dict in variant_layers.items():
				layer_idx = _parse_layer_index(layer_name)
				if layer_idx is None or not (0 <= layer_idx < LAYER_COUNT):
					continue
				for metric in METRICS:
					metric_stats = metrics_dict.get(metric)
					if not metric_stats:
						continue
					mean = metric_stats.get("mean")
					if mean is None:
						continue
					try:
						mean_value = float(mean)
					except (TypeError, ValueError):
						# Defensive: ignore malformed data instead of crashing.
						continue
					if math.isnan(mean_value):
						continue
					series[metric][layer_idx] = mean_value

			# Only retain variants that contain at least one numeric value; this
			# prevents plotting empty lines for missing data.
			if any(
				not math.isnan(value)
				for metric_values in series.values()
				for value in metric_values
			):
				variants[variant] = series
		if variants:
			prompt_series.append(PromptPlotData(prompt=prompt, variants=variants))

	return prompt_series


def _plot_prompt(ax: plt.Axes, data: PromptPlotData) -> None:
	"""Render a single prompt's time series on the provided Matplotlib axis."""

	layer_indices = list(range(LAYER_COUNT))

	for variant in VARIANT_ORDER:
		if variant not in data.variants:
			continue
		variant_series = data.variants[variant]
		color = VARIANT_COLORS.get(variant, "tab:gray")
		for metric in METRICS:
			values = variant_series.get(metric)
			if not values or all(math.isnan(val) for val in values):
				continue
			style = METRIC_STYLES[metric]
			label = f"{variant.replace('_', ' ')} ({metric})"
			ax.plot(
				layer_indices,
				values,
				color=color,
				linestyle=style["linestyle"],
				marker=style["marker"],
				markersize=4,
				label=label,
			)

	ax.set_title(f"{data.prompt.title()} prompt per-layer similarities")
	ax.set_xlim(-0.5, LAYER_COUNT - 0.5)
	ax.set_ylim(-1.05, 1.05)
	ax.set_xticks(layer_indices)
	ax.grid(True, linestyle="--", alpha=0.3)


def _plot_all(prompt_series: List[PromptPlotData], output_path: Path | None) -> None:
	"""Create the full figure containing a subplot for each prompt type."""

	if not prompt_series:
		raise RuntimeError("No per-layer data available to plot.")

	# Heuristic: reserve ~4 vertical inches per subplot to keep lines legible.
	fig_height = max(6, 4 * len(prompt_series))
	fig, axes = plt.subplots(
		nrows=len(prompt_series),
		ncols=1,
		sharex=True,
		sharey=True,
		figsize=(14, fig_height),
	)

	# Normalise axes into a list for uniform iteration (single subplot case).
	if isinstance(axes, plt.Axes):
		axes_list = [axes]
	else:
		axes_list = list(axes)

	for ax, data in zip(axes_list, prompt_series):
		_plot_prompt(ax, data)

	# Only the bottom subplot needs an x-label; add y-label to all for clarity.
	axes_list[-1].set_xlabel("Layer index (0-31)")
	for ax in axes_list[:-1]:
		ax.set_xlabel("")
	for ax in axes_list:
		ax.set_ylabel("Cosine similarity")

	# Build a single legend from the first axis so colours/linestyles are keyed
	# once instead of repeating in every subplot (saves space).
	handles, labels = axes_list[0].get_legend_handles_labels()
	if handles:
		fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True)

	fig.tight_layout(rect=(0, 0, 1, 0.95))

	if output_path is not None:
		if output_path.suffix:
			save_path = output_path
		else:
			output_path.mkdir(parents=True, exist_ok=True)
			save_path = output_path / "running_averages_subplots.png"
		save_path.parent.mkdir(parents=True, exist_ok=True)
		fig.savefig(save_path, dpi=200, bbox_inches="tight")
		print(f"Saved figure to {save_path}")
	else:
		plt.show()

	plt.close(fig)


def main() -> None:
	"""CLI entry point: parse arguments, load data, and render the plots."""

	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"json_path",
		type=Path,
		nargs="?",
		default=DEFAULT_JSON,
		help="Path to running_averages.json (defaults to dataset/running_averages.json).",
	)
	parser.add_argument(
		"--output",
		type=Path,
		default="experimenting/",
		help=(
			"Optional path for saving plots. Provide a directory to write one PNG per prompt, "
			"or a filename stem (with extension) to suffix by prompt."
		),
	)
	args = parser.parse_args()

	if not args.json_path.exists():
		raise FileNotFoundError(f"JSON file not found: {args.json_path}")

	stats = _load_stats(args.json_path)
	prompt_series = _collect_prompt_series(stats)
	_plot_all(prompt_series, output_path=args.output)


if __name__ == "__main__":
	main()
