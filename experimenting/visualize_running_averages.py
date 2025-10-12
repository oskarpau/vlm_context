"""Visualize per-layer embedding similarities for each prompt type."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSON = PROJECT_ROOT / "dataset" / "running_averages.json"
PROMPT_ORDER = ("describe", "polling", "qa")
VARIANT_ORDER = ("mlp", "post_attention", "rotary", "final_norm")
METRICS = ("text", "visual")
LAYER_COUNT = 32

VARIANT_COLORS: Dict[str, str] = {
	"mlp": "tab:blue",
	"post_attention": "tab:orange",
	"rotary": "tab:green",
	"final_norm": "tab:red",
}

METRIC_STYLES: Dict[str, Dict[str, str]] = {
	"text": {"linestyle": "-", "marker": "o"},
	"visual": {"linestyle": "--", "marker": "s"},
}


@dataclass
class PromptPlotData:
	prompt: str
	variants: Dict[str, Dict[str, List[float]]]


def _load_stats(path: Path) -> Dict:
	with path.open("r", encoding="utf-8") as fh:
		return json.load(fh)


def _parse_layer_index(layer_name: str) -> int | None:
	if layer_name == "layer_final_norm":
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
	return {metric: [float("nan")] * LAYER_COUNT for metric in METRICS}


def _collect_prompt_series(stats: Dict) -> List[PromptPlotData]:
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
						continue
					if math.isnan(mean_value):
						continue
					series[metric][layer_idx] = mean_value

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
	if not prompt_series:
		raise RuntimeError("No per-layer data available to plot.")

	fig_height = max(6, 4 * len(prompt_series))
	fig, axes = plt.subplots(
		nrows=len(prompt_series),
		ncols=1,
		sharex=True,
		sharey=True,
		figsize=(14, fig_height),
	)

	if isinstance(axes, plt.Axes):
		axes_list = [axes]
	else:
		axes_list = list(axes)

	for ax, data in zip(axes_list, prompt_series):
		_plot_prompt(ax, data)

	axes_list[-1].set_xlabel("Layer index (0-31)")
	for ax in axes_list[:-1]:
		ax.set_xlabel("")
	for ax in axes_list:
		ax.set_ylabel("Cosine similarity")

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
		default=None,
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
