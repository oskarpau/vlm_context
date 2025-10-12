"""Utility helpers for comparing transformer layer embeddings stored on disk.

This module focuses on the low-level mechanics of loading per-layer embeddings
from ``.npz`` files and computing cosine similarities between two captures.
Higher-level scripts (for example, dataset runners or visualisation utilities)
can import these functions to avoid duplicating file parsing logic.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict

import numpy as np


# ---------------------------------------------------------------------------
# Loading utilities
# ---------------------------------------------------------------------------


def _flatten_embeddings(tensor: np.ndarray) -> np.ndarray:
    """Ensure embeddings have shape ``(token_count, hidden_dim)`` in float32.

    Hook outputs may arrive as ``(batch, token, hidden)`` or simply ``(token,
    hidden)``. Cosine similarity expects a 2D matrix, so we reshape any batch
    dimension away and convert to a consistent dtype to simplify downstream math.
    """

    if tensor.ndim == 3:
        tensor = tensor.reshape(-1, tensor.shape[-1])
    if tensor.ndim != 2:
        raise ValueError(
            "Embeddings must be 2D after flattening. "
            f"Got array with shape {tensor.shape}."
        )
    return tensor.astype(np.float32, copy=False)


def load_embeddings(path: Path, include_special: bool) -> Dict[str, np.ndarray]:
    """Load per-category embeddings (visual/text[/special]) from an ``.npz`` file."""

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

    # Only return non-empty arrays; some categories might be absent for a given layer.
    return {key: value for key, value in category_arrays.items() if value.size}


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------


def _mean_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute the average cosine similarity between two embedding sets."""

    if a.size == 0 or b.size == 0:
        return float("nan")

    length = min(a.shape[0], b.shape[0])
    if length == 0:
        return float("nan")

    a_slice = a[:length]
    b_slice = b[:length]

    a_norms = np.linalg.norm(a_slice, axis=1)
    b_norms = np.linalg.norm(b_slice, axis=1)
    valid = (a_norms > 0) & (b_norms > 0)
    if not valid.any():
        return float("nan")

    a_valid = a_slice[valid]
    b_valid = b_slice[valid]
    denominator = a_norms[valid] * b_norms[valid]
    cosines = np.sum(a_valid * b_valid, axis=1) / denominator
    cosines = np.clip(cosines, -1.0, 1.0)
    return float(cosines.mean())


def _gather_layer_variants(folder: Path) -> Dict[str, Dict[str, Path]]:
    """Map layer names to component filenames within a capture folder."""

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


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_layer_similarities(
    folder_a: Path,
    folder_b: Path,
    include_special: bool = False,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Return per-layer cosine similarities for all shared components.

    Parameters
    ----------
    folder_a, folder_b:
        Directories produced by ``capture_token_embeddings`` containing
        ``layer_XX*.npz`` files.
    include_special:
        Whether to include special token embeddings (if recorded) when computing
        similarities.

    Returns
    -------
    dict
        Nested mapping ``layer -> variant -> metric_name -> similarity``. Only
        variants present in both folders are compared.
    """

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
                # If a file is malformed or missing expected arrays, skip it but
                # keep processing other layers/variants.
                print(f"Skipping {layer_name} ({variant}): {exc}")
                continue

            text_sim = float("nan")
            visual_sim = float("nan")

            if "text" in arrays_a and "text" in arrays_b:
                text_sim = _mean_cosine_similarity(arrays_a["text"], arrays_b["text"])
            if "visual" in arrays_a and "visual" in arrays_b:
                visual_sim = _mean_cosine_similarity(arrays_a["visual"], arrays_b["visual"])

            layer_variants[variant] = {
                "text": text_sim,
                "visual": visual_sim,
            }

        if layer_variants:
            similarities[layer_name] = layer_variants

    return similarities