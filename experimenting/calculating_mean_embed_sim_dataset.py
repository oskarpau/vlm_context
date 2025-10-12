"""Compute running averages of embedding similarities across dataset entries."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Dict, List

import numpy as np

from calculating_embed_sim_two_folders import compute_layer_similarities
from saving_layer_embed import capture_token_embeddings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
IMAGES_DIR = DATASET_DIR / "images"
RUNNING_AVERAGES_PATH = DATASET_DIR / "running_averages.json"
QUESTIONS_PATH = DATASET_DIR / "images_questions.json"
TMP_DIR = PROJECT_ROOT / "tmp"

PROMPT_TYPES = ("describe", "polling", "qa")
VARIANTS = ("mlp", "post_attention", "rotary", "final_norm")
METRICS = ("text", "visual")


def _load_json(path: Path) -> Dict:
	if not path.exists():
		return {}
	try:
		with path.open("r", encoding="utf-8") as fh:
			return json.load(fh)
	except json.JSONDecodeError:
		return {}


def _write_json(path: Path, data: Dict) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", encoding="utf-8") as fh:
		json.dump(data, fh, indent=2)


def _default_running_averages() -> Dict:
	return {
		"last_image_index": -1,
		"averages": {prompt: {} for prompt in PROMPT_TYPES},
		"layer_averages": {prompt: {} for prompt in PROMPT_TYPES},
	}


def _ensure_metric(stats: Dict, prompt_type: str, variant: str, metric: str) -> Dict:
	prompt_stats = stats.setdefault("averages", {}).setdefault(prompt_type, {})
	variant_stats = prompt_stats.setdefault(variant, {})
	metric_stats = variant_stats.setdefault(metric, {"mean": 0.0, "count": 0})
	return metric_stats


def _ensure_layer_metric(
	stats: Dict,
	prompt_type: str,
	variant: str,
	layer_name: str,
	metric: str,
) -> Dict:
	layers_stats = stats.setdefault("layer_averages", {}).setdefault(prompt_type, {})
	variant_stats = layers_stats.setdefault(variant, {})
	layer_stats = variant_stats.setdefault(layer_name, {})
	metric_stats = layer_stats.setdefault(metric, {"mean": 0.0, "count": 0})
	return metric_stats


def _update_running_average(metric_stats: Dict[str, float], value: float) -> None:
	if value is None or math.isnan(value):
		return
	count = int(metric_stats.get("count", 0))
	mean = float(metric_stats.get("mean", 0.0))
	new_mean = (mean * count + value) / (count + 1)
	metric_stats["mean"] = new_mean
	metric_stats["count"] = count + 1


def _prompt_describe(obj: str) -> str:
	return f"Describe the {obj}"


def _prompt_polling(obj: str) -> str:
	return f"Is there a {obj} in the image?"


def _prompt_qa(obj_a: str, obj_b: str) -> str:
	return f"Is there a {obj_a} next to the {obj_b}?"


def _aggregate_similarities(similarities: Dict[str, Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
	aggregated: Dict[str, Dict[str, List[float]]] = {}
	for layer_data in similarities.values():
		for variant, metrics in layer_data.items():
			metric_lists = aggregated.setdefault(variant, {metric: [] for metric in METRICS})
			for metric_name, value in metrics.items():
				if metric_name not in METRICS:
					continue
				if value is None or math.isnan(value):
					continue
				metric_lists[metric_name].append(float(value))

	return {
		variant: {
			metric: (float(np.mean(values)) if values else float("nan"))
			for metric, values in metric_lists.items()
		}
		for variant, metric_lists in aggregated.items()
	}


def _format_image_index(index: int) -> str:
	return f"image_{index:04d}"


def _cleanup_tmp_dir(base_dir: Path) -> None:
	if base_dir.exists():
		shutil.rmtree(base_dir, ignore_errors=True)


def _capture_pair(
	prompt_type: str,
	base_dir: Path,
	image_path: Path,
	prompt_primary: str,
	prompt_secondary: str,
) -> tuple[Path, Path]:
	primary_dir = base_dir / prompt_type / "primary_object"
	secondary_dir = base_dir / prompt_type / "secondary_object"

	if prompt_primary:
		capture_token_embeddings(prompt=prompt_primary, output_dir=primary_dir, image_source=image_path)
	if prompt_secondary:
		capture_token_embeddings(prompt=prompt_secondary, output_dir=secondary_dir, image_source=image_path)

	return primary_dir, secondary_dir


def _compute_layer_similarities(primary_dir: Path, secondary_dir: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
	if not primary_dir.exists() or not secondary_dir.exists():
		return {}
	try:
		similarities = compute_layer_similarities(primary_dir, secondary_dir)
	except FileNotFoundError:
		return {}
	return similarities


def _process_entry(index: int, entry: Dict, stats: Dict) -> None:
	image_filename = entry.get("image_filename")
	primary_object = (entry.get("primary_object") or "").strip()
	secondary_object = (entry.get("secondary_object") or "").strip()

	if not image_filename:
		return

	image_path = IMAGES_DIR / image_filename
	if not image_path.exists():
		raise FileNotFoundError(f"Image file not found: {image_path}")

	base_dir = TMP_DIR / _format_image_index(index)

	prompts = {
		"describe": (
			_prompt_describe(primary_object) if primary_object else "",
			_prompt_describe(secondary_object) if secondary_object else "",
		),
		"polling": (
			_prompt_polling(primary_object) if primary_object else "",
			_prompt_polling(secondary_object) if secondary_object else "",
		),
		"qa": (
			_prompt_qa(primary_object, secondary_object) if primary_object and secondary_object else "",
			_prompt_qa(secondary_object, primary_object) if primary_object and secondary_object else "",
		),
	}

	for prompt_type in PROMPT_TYPES:
		prompt_primary, prompt_secondary = prompts[prompt_type]
		primary_dir, secondary_dir = _capture_pair(
			prompt_type=prompt_type,
			base_dir=base_dir,
			image_path=image_path,
			prompt_primary=prompt_primary,
			prompt_secondary=prompt_secondary,
		)

		similarities = _compute_layer_similarities(primary_dir, secondary_dir)
		if not similarities:
			continue

		aggregated = _aggregate_similarities(similarities)
		for variant, metrics in aggregated.items():
			for metric_name in METRICS:
				if metric_name not in metrics:
					continue
				metric_stats = _ensure_metric(stats, prompt_type, variant, metric_name)
				_update_running_average(metric_stats, metrics[metric_name])

		for layer_name, variants in similarities.items():
			for variant, metrics in variants.items():
				for metric_name in METRICS:
					if metric_name not in metrics:
						continue
					metric_stats = _ensure_layer_metric(
						stats,
						prompt_type=prompt_type,
						variant=variant,
						layer_name=layer_name,
						metric=metric_name,
					)
					_update_running_average(metric_stats, metrics[metric_name])

	stats["last_image_index"] = index


def main() -> None:
	running_stats = _load_json(RUNNING_AVERAGES_PATH)
	if "last_image_index" not in running_stats:
		running_stats = _default_running_averages()
	else:
		running_stats.setdefault("averages", {})
		for prompt in PROMPT_TYPES:
			running_stats["averages"].setdefault(prompt, {})
		running_stats.setdefault("layer_averages", {})
		for prompt in PROMPT_TYPES:
			running_stats["layer_averages"].setdefault(prompt, {})

	last_index = int(running_stats.get("last_image_index", -1))

	with QUESTIONS_PATH.open("r", encoding="utf-8") as fh:
		entries: List[Dict] = json.load(fh)

	for index, entry in enumerate(entries):
		if index <= last_index:
			continue
		print(f"Processing image {index}: {entry.get('image_filename', '<unknown>')}")
		_process_entry(index, entry, running_stats)
		_write_json(RUNNING_AVERAGES_PATH, running_stats)
		_cleanup_tmp_dir(TMP_DIR / _format_image_index(index))


if __name__ == "__main__":
	main()