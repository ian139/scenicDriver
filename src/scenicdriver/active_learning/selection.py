"""Deterministic active-learning selection and geographic split primitives.

The module deliberately keeps all candidate scoring in tabular columns.  A
candidate may contain only image identity and geography, or may additionally
contain model/heuristic scores, uncertainty, cluster IDs, and serialized
embedding/features.  Missing optional signals remain missing; in particular,
uncertainty is never inferred from a prediction score.
"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import (
    atomic_write_json,
    atomic_write_text,
    jsonable,
    sha256_bytes,
    sha256_file,
    stable_json_bytes,
    validate_run_name,
)
from .water import (
    MAX_SELECTABLE_WATER_FRACTION,
    UNUSABLE_REASON_EXCESSIVE_WATER,
    WATER_FILTER_STATUS_EXCESSIVE,
)

SCHEMA_VERSION = 1
GEOGRAPHIC_REGISTRY_SCHEMA = "scenic-geographic-split-registry/1"
GEOGRAPHIC_SPLIT_RULE = "sha256-physical-block-threshold/1"

MODEL_COLUMNS = (
    "model_score",
    "model_prediction",
    "predicted_score",
    "scenic_score_model",
    "scenic_score",
    "prediction",
)
HEURISTIC_COLUMNS = (
    "heuristic_score",
    "scenic_score_heuristic",
    "heuristic_prediction",
    "heuristic",
)
UNCERTAINTY_COLUMNS = (
    "uncertainty",
    "model_uncertainty",
    "predictive_uncertainty",
    "prediction_uncertainty",
    "entropy",
    "score_std",
)
CLUSTER_COLUMNS = ("embedding_cluster", "cluster_id", "cluster", "embedding_cluster_id")
ANNOTATED_COLUMNS = (
    "already_annotated",
    "prior_annotated",
    "annotation_complete",
    "labeled",
    "label_complete",
)

DEFAULT_WEIGHTS: dict[str, float] = {
    "disagreement": 0.22,
    "uncertainty": 0.18,
    "diversity": 0.18,
    "geographic": 0.18,
    "underrepresented": 0.12,
    "score_band": 0.08,
    "random_control": 0.04,
}
REASON_NAMES = {
    "disagreement": "disagreement",
    "uncertainty": "uncertainty",
    "diversity": "diversity",
    "geographic": "geographic_coverage",
    "underrepresented": "underrepresented_stratum",
    "score_band": "score_band",
    "random_control": "random_control",
}


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if bool(pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "nat"} else text


def _to_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if value is None:
        return False
    try:
        if bool(pd.isna(value)):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value)
    return str(value).strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "t",
        "on",
        "completed",
    }


def _first_column(frame: pd.DataFrame, names: Sequence[str]) -> pd.Series:
    for name in names:
        if name in frame.columns:
            return frame[name]
    return pd.Series([None] * len(frame), index=frame.index, dtype="object")


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _normalise(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    finite = numeric.replace([np.inf, -np.inf], np.nan)
    result = pd.Series(0.0, index=values.index, dtype="float64")
    valid = finite.notna()
    if not valid.any():
        return result
    low = float(finite.loc[valid].min())
    high = float(finite.loc[valid].max())
    if high <= low:
        result.loc[valid] = 0.5
    else:
        result.loc[valid] = ((finite.loc[valid] - low) / (high - low)).clip(0.0, 1.0)
    return result


def _normalise_nonnegative(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    numeric = numeric.where(np.isfinite(numeric))
    result = pd.Series(0.0, index=values.index, dtype="float64")
    valid = numeric.notna()
    if not valid.any():
        return result
    low = float(numeric.loc[valid].min())
    shifted = (numeric.loc[valid] - low).clip(lower=0.0)
    high = float(shifted.max())
    result.loc[valid] = 0.5 if high == 0.0 else (shifted / high).clip(0.0, 1.0)
    return result


def _stable_int(seed: int, key: str) -> int:
    payload = f"{int(seed)}\0{key}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False)


def _stable_key(value: str, seed: int = 0) -> str:
    return f"{_stable_int(seed, value):020d}:{value}"


def _parse_triplet(value: Any) -> tuple[int | None, int | None, int | None]:
    text = _clean_text(value)
    if not text:
        return None, None, None
    patterns = (
        r"(?:^|/)z(\d+)/x(\d+)/y(\d+)(?:$|/)",
        r"(?:^|[/_\-])z?(\d+)[/_\-](\d+)[_\-](\d+)(?:\D|$)",
        r"(?:^|[/_\-])z?(\d+)[/](?:[^/]+/)?(\d+)[_\-](\d+)(?:\D|$)",
        r"(?:^|[/_\-])z?(\d+)[/_\-](\d+)[/_\-](\d+)(?:\D|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return tuple(int(part) for part in match.groups())  # type: ignore[return-value]
    return None, None, None


def _tile_parts(row: pd.Series) -> tuple[int | None, int | None, int | None]:
    values: list[int | None] = []
    for name in ("z", "zoom"):
        if name in row.index:
            values.append(
                int(float(row[name])) if _finite_number(row[name]) is not None else None
            )
            break
    else:
        values.append(None)
    for names in (("x", "tile_x"), ("y", "tile_y")):
        for name in names:
            if name in row.index and _finite_number(row[name]) is not None:
                values.append(int(float(row[name])))
                break
        else:
            values.append(None)
    if all(value is not None for value in values):
        return values[0], values[1], values[2]  # type: ignore[return-value]
    for name in (
        "tile_identity",
        "tile_id",
        "image_id",
        "image_identity",
        "image_path",
        "satellite_path",
    ):
        if name in row.index:
            parsed = _parse_triplet(row[name])
            if all(value is not None for value in parsed):
                return parsed
    return None, None, None


def _parse_vector(value: Any) -> list[float] | None:
    if isinstance(value, np.ndarray):
        values = value.tolist()
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        text = _clean_text(value)
        if not text:
            return None
        try:
            values = json.loads(text)
        except (TypeError, ValueError, json.JSONDecodeError):
            try:
                values = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return None
    if not isinstance(values, (list, tuple)):
        return None
    result: list[float] = []
    for item in values:
        number = _finite_number(item)
        if number is None:
            return None
        result.append(number)
    return result or None


def _feature_vector(row: pd.Series) -> list[float] | None:
    for name in ("embedding", "embedding_vector", "features", "feature_vector"):
        if name in row.index:
            vector = _parse_vector(row[name])
            if vector is not None:
                return vector
    feature_names = [
        name
        for name in row.index
        if str(name).lower().startswith(("embedding_", "embed_", "feature_", "feat_"))
        and str(name).lower() not in {"embedding_cluster", "embedding_cluster_id"}
    ]
    values: list[float] = []
    for name in sorted(feature_names):
        number = _finite_number(row[name])
        if number is None:
            return None
        values.append(number)
    return values or None


def _haversine_km(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> float:
    radians = math.pi / 180.0
    d_lat = (lat_b - lat_a) * radians
    d_lon = (lon_b - lon_a) * radians
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(lat_a * radians)
        * math.cos(lat_b * radians)
        * math.sin(d_lon / 2) ** 2
    )
    return 6371.0088 * 2 * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _row_lat_lon(row: pd.Series) -> tuple[float | None, float | None]:
    lat = _finite_number(row.get("lat"))
    lon = _finite_number(row.get("lon"))
    return lat, lon


def _tile_key(z: int | None, x: int | None, y: int | None, identity: str) -> str:
    if z is not None and x is not None and y is not None:
        return f"z{z}/{x}/{y}"
    return f"image:{identity}"


def _canonicalise(
    frame: pd.DataFrame, *, seed: int = 0, deduplicate: bool = True
) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("candidate input must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("candidate input has no rows")
    out = frame.copy()

    identity_columns = [
        name
        for name in (
            "image_identity",
            "image_id",
            "tile_id",
            "image_path",
            "satellite_path",
        )
        if name in out.columns
    ]
    if not identity_columns:
        raise ValueError(
            "candidate rows require image_path, satellite_path, image_id, or tile_id"
        )
    identities = (
        pd.concat([out[name].map(_clean_text) for name in identity_columns], axis=1)
        .replace("", np.nan)
        .bfill(axis=1)
        .iloc[:, 0]
        .fillna("")
    )
    if identities.eq("").any():
        raise ValueError(
            "candidate rows require image_path, satellite_path, image_id, or tile_id"
        )

    image = (
        out["image_path"].map(_clean_text)
        if "image_path" in out
        else pd.Series("", index=out.index)
    )
    satellite = (
        out["satellite_path"].map(_clean_text)
        if "satellite_path" in out
        else pd.Series("", index=out.index)
    )
    terrain = (
        out["terrain_path"].map(_clean_text)
        if "terrain_path" in out
        else pd.Series("", index=out.index)
    )
    image = image.mask(image.eq(""), satellite).mask(
        lambda value: value.eq(""), identities
    )
    satellite = satellite.mask(satellite.eq(""), image)
    out["image_path"] = image
    out["satellite_path"] = satellite
    out["terrain_path"] = terrain
    out["region"] = (
        out["region"].map(_clean_text).replace("", "unknown")
        if "region" in out
        else "unknown"
    )
    out["class_id"] = (
        out["class_id"].map(_clean_text).replace("", "unknown")
        if "class_id" in out
        else "unknown"
    )

    coordinate_values: dict[str, pd.Series] = {}
    for name in ("z", "x", "y"):
        coordinate_values[name] = (
            pd.to_numeric(out[name], errors="coerce")
            if name in out
            else pd.Series(np.nan, index=out.index)
        )
    missing_coordinates = (
        coordinate_values["z"].isna()
        | coordinate_values["x"].isna()
        | coordinate_values["y"].isna()
    )
    if missing_coordinates.any():
        for index in out.index[missing_coordinates]:
            z, x, y = _tile_parts(out.loc[index])
            coordinate_values["z"].loc[index] = z
            coordinate_values["x"].loc[index] = x
            coordinate_values["y"].loc[index] = y
    for name in ("z", "x", "y"):
        out[name] = pd.array(coordinate_values[name], dtype="Int64")

    tile_keys = [
        _tile_key(
            None if pd.isna(z) else int(z),
            None if pd.isna(x) else int(x),
            None if pd.isna(y) else int(y),
            str(identity),
        )
        for z, x, y, identity in zip(
            out["z"], out["x"], out["y"], identities, strict=True
        )
    ]
    vector_columns = {
        "embedding",
        "embedding_vector",
        "features",
        "feature_vector",
    }.intersection(out.columns)
    vector_columns.update(
        column
        for column in out.columns
        if str(column).startswith(("embedding_", "feature_"))
    )
    vectors = (
        [_feature_vector(row) for _, row in out.iterrows()]
        if vector_columns
        else [None] * len(out)
    )
    out["_image_identity"] = identities.astype(str)
    out["_tile_key"] = tile_keys
    out["_feature_vector"] = vectors
    out["_stable_key"] = [_stable_key(value, seed) for value in tile_keys]
    out = out.sort_values(["_stable_key", "image_path"], kind="mergesort").reset_index(
        drop=True
    )
    if deduplicate:
        out = out.drop_duplicates(subset=["_tile_key"], keep="first").reset_index(
            drop=True
        )
    return out


def _prior_identity_set(prior_annotations: Any) -> set[str]:
    if prior_annotations is None:
        return set()
    if isinstance(prior_annotations, (str, Path)):
        path = Path(prior_annotations)
        if not path.exists():
            raise FileNotFoundError(f"prior annotations not found: {path}")
        prior = load_candidate_table(path)
    elif isinstance(prior_annotations, pd.DataFrame):
        prior = prior_annotations.copy()
    else:
        raise TypeError("prior_annotations must be a path or DataFrame")
    if prior.empty:
        return set()
    if "skip" in prior.columns:
        prior = prior.loc[~prior["skip"].map(_to_bool)]
    if "scenic_human" in prior.columns:
        prior = prior.loc[pd.to_numeric(prior["scenic_human"], errors="coerce").notna()]
    result: set[str] = set()
    for _, row in prior.iterrows():
        for name in (
            "image_path",
            "satellite_path",
            "image_identity",
            "image_id",
            "tile_id",
        ):
            if name in row.index:
                value = _clean_text(row[name])
                if value:
                    result.add(value)
                    break
    return result


def _column_numeric(frame: pd.DataFrame, names: Sequence[str]) -> pd.Series:
    return pd.to_numeric(_first_column(frame, names), errors="coerce")


def _prepare_for_selection(
    candidates: pd.DataFrame,
    *,
    seed: int,
    prior_annotations: Any = None,
) -> pd.DataFrame:
    out = _canonicalise(candidates, seed=seed, deduplicate=False)
    if "unusable_reason" in out.columns:
        out = out.loc[
            out["unusable_reason"].map(_clean_text).str.lower()
            != UNUSABLE_REASON_EXCESSIVE_WATER
        ].reset_index(drop=True)
    if "water_filter_status" in out.columns:
        out = out.loc[
            out["water_filter_status"].map(_clean_text).str.lower()
            != WATER_FILTER_STATUS_EXCESSIVE
        ].reset_index(drop=True)
    if "availability_state" in out.columns:
        out = out.loc[
            out["availability_state"].map(_clean_text).str.lower() != "unusable"
        ].reset_index(drop=True)
    effective = pd.Series(np.nan, index=out.index, dtype=float)
    if "effective_water_fraction" in out.columns:
        effective = pd.to_numeric(out["effective_water_fraction"], errors="coerce")
    satellite = pd.Series(np.nan, index=out.index, dtype=float)
    for column in ("satellite_water_fraction", "water_fraction"):
        if column in out.columns:
            satellite = satellite.fillna(pd.to_numeric(out[column], errors="coerce"))
    water_fraction = effective.fillna(satellite)
    water_mask = water_fraction >= MAX_SELECTABLE_WATER_FRACTION
    if water_mask.any():
        out = out.loc[~water_mask].reset_index(drop=True)
    if "satellite_present" in out.columns:
        available = out["satellite_present"].map(_to_bool)
        if "terrain_present" in out.columns:
            available &= out["terrain_present"].map(_to_bool)
        out = out.loc[available].reset_index(drop=True)
        if out.empty:
            raise ValueError("candidate input contains no available paired imagery")
    if "selector_eligible" in out.columns:
        out = out.loc[out["selector_eligible"].map(_to_bool)].reset_index(drop=True)
    if "score_status" in out.columns:
        out = out.loc[out["score_status"].map(_clean_text) == "scored"].reset_index(
            drop=True
        )
    if out.empty:
        raise ValueError("candidate input contains no eligible scored candidates")
    # Choose a physical-tile representative only among eligible rows, so an
    # unavailable or unscored alias cannot hide usable imagery for the tile.
    out = out.drop_duplicates(subset=["_tile_key"], keep="first").reset_index(drop=True)
    model = _column_numeric(out, MODEL_COLUMNS)
    heuristic = _column_numeric(out, HEURISTIC_COLUMNS)
    uncertainty = _column_numeric(out, UNCERTAINTY_COLUMNS)
    out["_model_raw"] = model
    out["_heuristic_raw"] = heuristic
    out["_uncertainty_raw"] = uncertainty
    model_norm = _normalise(model)
    heuristic_norm = _normalise(heuristic)
    out["score_disagreement"] = (
        (model_norm - heuristic_norm)
        .abs()
        .where(model.notna() & heuristic.notna(), 0.0)
    )
    out["score_uncertainty"] = _normalise_nonnegative(uncertainty).where(
        uncertainty.notna(), 0.0
    )
    out["uncertainty_available"] = bool(uncertainty.notna().any())
    out["model_score_available"] = model.notna()
    out["heuristic_score_available"] = heuristic.notna()
    if model.notna().any():
        model_rank = model.rank(method="first", pct=True)
        out["score_band"] = pd.cut(
            model_rank,
            bins=[-np.inf, 1 / 3, 2 / 3, np.inf],
            labels=["low", "middle", "high"],
            include_lowest=True,
        ).astype("object")
        out.loc[model.isna(), "score_band"] = "unknown"
    else:
        out["score_band"] = "unknown"
    band_counts = (
        out.loc[out["score_band"].ne("unknown"), "score_band"].value_counts().to_dict()
    )
    n_scored = sum(int(value) for value in band_counts.values())
    band_targets = {
        band: max(1.0, n_scored * fraction)
        for band, fraction in (("low", 0.25), ("middle", 0.50), ("high", 0.25))
    }
    out["score_band_score"] = (
        out["score_band"]
        .map(
            lambda value: max(
                0.0,
                (band_targets.get(str(value), 0.0) - band_counts.get(str(value), 0))
                / max(1.0, band_targets.get(str(value), 1.0)),
            )
        )
        .astype(float)
    )
    cluster = _first_column(out, CLUSTER_COLUMNS).map(_clean_text)
    out["_cluster"] = cluster
    cluster_counts = cluster.where(cluster.ne(""), "unknown").value_counts().to_dict()
    max_cluster = max(cluster_counts.values(), default=1)
    out["score_diversity"] = (
        cluster.where(cluster.ne(""), "unknown")
        .map(
            lambda value: (
                1.0
                - (cluster_counts.get(value or "unknown", 1) - 1) / max(1, max_cluster)
            )
        )
        .clip(0.0, 1.0)
        .astype(float)
    )
    strata = out["region"].astype(str) + "\0" + out["class_id"].astype(str)
    strata_counts = strata.value_counts().to_dict()
    max_stratum = max(strata_counts.values(), default=1)
    out["score_underrepresented"] = (
        strata.map(
            lambda value: 1.0 - (strata_counts.get(value, 1) - 1) / max(1, max_stratum)
        )
        .clip(0.0, 1.0)
        .astype(float)
    )
    out["_stratum"] = strata
    out["_random_key"] = [
        _stable_int(seed, f"random-control\0{tile_key}") / float(2**64 - 1)
        for tile_key in out["_tile_key"]
    ]
    prior_ids = _prior_identity_set(prior_annotations)
    annotated_markers = pd.Series(False, index=out.index)
    for name in ANNOTATED_COLUMNS:
        if name in out.columns:
            annotated_markers |= out[name].map(_to_bool)
    annotated_markers |= out["_image_identity"].isin(prior_ids)
    annotated_markers |= out["image_path"].isin(prior_ids)
    annotated_markers |= out["_tile_key"].isin(prior_ids)
    out["_prior_annotated"] = annotated_markers
    out["_prior_identity"] = (
        out["_image_identity"].isin(prior_ids)
        | out["image_path"].isin(prior_ids)
        | out["_tile_key"].isin(prior_ids)
    )
    return out


def _vector_distance(
    a: Sequence[float] | None, b: Sequence[float] | None
) -> float | None:
    if a is None or b is None or len(a) != len(b) or not a:
        return None
    return float(math.sqrt(sum((left - right) ** 2 for left, right in zip(a, b))))


def _blocked(
    row: pd.Series,
    selected: Iterable[pd.Series],
    *,
    adjacency_radius: int,
    min_separation_km: float,
) -> bool:
    z, x, y = row.get("z"), row.get("x"), row.get("y")
    z = int(z) if _finite_number(z) is not None else None
    x = int(x) if _finite_number(x) is not None else None
    y = int(y) if _finite_number(y) is not None else None
    lat, lon = _row_lat_lon(row)
    for previous in selected:
        if row.get("_tile_key") == previous.get("_tile_key"):
            return True
        pz, px, py = previous.get("z"), previous.get("x"), previous.get("y")
        pz = int(pz) if _finite_number(pz) is not None else None
        px = int(px) if _finite_number(px) is not None else None
        py = int(py) if _finite_number(py) is not None else None
        if (
            z is not None
            and x is not None
            and y is not None
            and pz is not None
            and px is not None
            and py is not None
            and z == pz
        ):
            if max(abs(x - px), abs(y - py)) <= max(0, int(adjacency_radius)):
                return True
        if min_separation_km > 0.0 and lat is not None and lon is not None:
            p_lat, p_lon = _row_lat_lon(previous)
            if (
                p_lat is not None
                and p_lon is not None
                and _haversine_km(lat, lon, p_lat, p_lon) < min_separation_km
            ):
                return True
    return False


def _dynamic_components(
    row: pd.Series,
    selected: list[pd.Series],
    selected_regions: set[str],
    selected_clusters: set[str],
    target_bands: Mapping[str, float],
) -> dict[str, float]:
    components = {
        "disagreement": float(row.get("score_disagreement", 0.0) or 0.0),
        "uncertainty": float(row.get("score_uncertainty", 0.0) or 0.0),
        "underrepresented": float(row.get("score_underrepresented", 0.0) or 0.0),
        "score_band": float(row.get("score_band_score", 0.0) or 0.0),
        "diversity": float(row.get("score_diversity", 0.0) or 0.0),
        "geographic": 0.0,
        "random_control": 0.0,
    }
    cluster = _clean_text(row.get("_cluster")) or "unknown"
    if cluster not in selected_clusters:
        components["diversity"] = max(components["diversity"], 1.0)
    elif selected:
        components["diversity"] = min(components["diversity"], 0.25)
    vector = row.get("_feature_vector")
    if selected and vector is not None:
        raw_distances = [
            _vector_distance(vector, previous.get("_feature_vector"))
            for previous in selected
        ]
        distances = [distance for distance in raw_distances if distance is not None]
        if distances:
            # A scale of one is intentionally conservative: feature vectors are
            # often already normalized, while raw distances remain auditable.
            components["diversity"] = max(
                components["diversity"], min(1.0, min(distances))
            )
    region = _clean_text(row.get("region")) or "unknown"
    geographic = 1.0 if region not in selected_regions else 0.0
    lat, lon = _row_lat_lon(row)
    if selected and lat is not None and lon is not None:
        distances: list[float] = []
        for previous in selected:
            p_lat, p_lon = _row_lat_lon(previous)
            if p_lat is not None and p_lon is not None:
                distances.append(_haversine_km(lat, lon, p_lat, p_lon))
        if distances:
            geographic = 0.6 * geographic + 0.4 * min(1.0, min(distances) / 25.0)
    components["geographic"] = geographic
    band = _clean_text(row.get("score_band"))
    if band in target_bands:
        components["score_band"] = max(
            components["score_band"],
            max(
                0.0,
                target_bands[band]
                - sum(
                    1
                    for item in selected
                    if _clean_text(item.get("score_band")) == band
                ),
            )
            / max(1.0, target_bands[band]),
        )
    return {
        name: float(max(0.0, min(1.0, value))) for name, value in components.items()
    }


def _weighted_score(
    components: Mapping[str, float], weights: Mapping[str, float]
) -> float:
    return float(
        sum(
            float(weights.get(name, 0.0)) * float(value)
            for name, value in components.items()
        )
    )


def _reason(components: Mapping[str, float]) -> str:
    order = (
        "disagreement",
        "uncertainty",
        "diversity",
        "geographic",
        "underrepresented",
        "score_band",
        "random_control",
    )
    best = max(
        order, key=lambda name: (float(components.get(name, 0.0)), -order.index(name))
    )
    return REASON_NAMES[best]


def _normalise_weights(weights: Mapping[str, float] | None) -> dict[str, float]:
    result = dict(DEFAULT_WEIGHTS)
    if weights:
        aliases = {
            "geographic_coverage": "geographic",
            "underrepresented_strata": "underrepresented",
            "band": "score_band",
            "random": "random_control",
        }
        for key, value in weights.items():
            canonical = aliases.get(str(key), str(key))
            if canonical not in result:
                raise ValueError(f"unknown selection weight: {key}")
            number = _finite_number(value)
            if number is None or number < 0:
                raise ValueError(
                    f"selection weight must be finite and non-negative: {key}"
                )
            result[canonical] = float(number)
    if sum(result.values()) <= 0:
        raise ValueError("at least one selection weight must be positive")
    return result


@dataclass(frozen=True)
class SelectionConfig:
    batch_size: int = 100
    seed: int = 0
    run_name: str = "active_learning"
    adjacency_radius: int = 1
    min_separation_km: float = 0.0
    qa_overlap_count: int = 0
    qa_overlap_fraction: float = 0.0
    random_control_count: int = 0
    random_control_fraction: float = 0.0
    weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_name", validate_run_name(self.run_name))


@dataclass
class SelectionArtifacts:
    selected: pd.DataFrame
    normalized_candidates: pd.DataFrame
    diagnostics: dict[str, Any]
    batch_manifest: dict[str, Any]
    geographic_splits: pd.DataFrame
    leakage_audit: dict[str, Any]


def select_batch(
    candidates: pd.DataFrame,
    *,
    config: SelectionConfig | None = None,
    prior_annotations: Any = None,
    split_registry: Mapping[str, Any] | None = None,
) -> SelectionArtifacts:
    """Select a bounded batch, drawing controls before score shortlisting.

    QA overlap never exceeds its requested quota, even if fresh candidates
    cannot fill the regular capacity. Spatial exclusions can underfill either
    quota.
    """

    config = config or SelectionConfig()
    if int(config.batch_size) < 0:
        raise ValueError("batch_size must be non-negative")
    if int(config.adjacency_radius) < 0:
        raise ValueError("adjacency_radius must be non-negative")
    if float(config.min_separation_km) < 0:
        raise ValueError("min_separation_km must be non-negative")
    weights = _normalise_weights(config.weights)
    prepared = _prepare_for_selection(
        candidates, seed=int(config.seed), prior_annotations=prior_annotations
    )
    split_source = prepared.drop(
        columns=[column for column in prepared.columns if column.startswith("_")],
        errors="ignore",
    )
    splits = build_geographic_splits(
        split_source,
        seed=int(config.seed),
        adjacency_radius=int(config.adjacency_radius),
        registry=split_registry,
    )
    split_paths = set(splits["image_path"].astype(str))
    prepared = prepared.loc[prepared["image_path"].astype(str).isin(split_paths)].copy()
    eligible = prepared.loc[~prepared["_prior_annotated"]].copy()
    overlap_pool = prepared.loc[prepared["_prior_annotated"]].copy()
    scored_count = int(prepared["model_score_available"].sum())
    uncertainty_count = int(prepared["_uncertainty_raw"].notna().sum())
    batch_size = min(int(config.batch_size), len(prepared))
    requested_overlap = int(config.qa_overlap_count)
    if requested_overlap <= 0 and float(config.qa_overlap_fraction) > 0:
        requested_overlap = int(round(batch_size * float(config.qa_overlap_fraction)))
    requested_overlap = max(0, min(batch_size, requested_overlap))
    requested_controls = int(config.random_control_count)
    if requested_controls <= 0 and float(config.random_control_fraction) > 0:
        requested_controls = int(
            round(batch_size * float(config.random_control_fraction))
        )
    requested_controls = max(0, min(batch_size - requested_overlap, requested_controls))
    regular_capacity = max(0, batch_size - requested_overlap)
    eligible_pool_count = len(eligible)
    selected_indices: list[int] = []
    records: dict[int, dict[str, Any]] = {}
    selected_rows: list[pd.Series] = []
    selected_regions: set[str] = set()
    selected_clusters: set[str] = set()
    band_targets = {
        "low": max(1.0, regular_capacity * 0.25),
        "middle": max(1.0, regular_capacity * 0.50),
        "high": max(1.0, regular_capacity * 0.25),
    }

    def add(
        index: int,
        components: Mapping[str, float],
        *,
        reason: str,
        control: bool = False,
        overlap: bool = False,
    ) -> None:
        row = prepared.loc[index]
        selected_indices.append(index)
        selected_rows.append(row)
        selected_regions.add(_clean_text(row.get("region")) or "unknown")
        selected_clusters.add(_clean_text(row.get("_cluster")) or "unknown")
        payload = dict(components)
        payload["random_control"] = (
            float(row.get("_random_key", 0.0)) if control else 0.0
        )
        records[index] = {
            "components": payload,
            "selection_score": _weighted_score(payload, weights),
            "selection_reason": reason,
            "is_random_control": bool(control),
            "is_qa_overlap": bool(overlap),
        }

    # Controls are deterministic random draws, but remain subject to spatial
    # exclusion so the control cannot itself create a duplicate-heavy batch.
    if requested_controls:
        control_order = sorted(
            eligible.index.tolist(),
            key=lambda index: (
                float(prepared.loc[index, "_random_key"]),
                prepared.loc[index, "_stable_key"],
            ),
        )
        for index in control_order:
            if len(
                [
                    item
                    for item in selected_indices
                    if not records[item]["is_qa_overlap"]
                ]
            ) >= min(regular_capacity, requested_controls):
                break
            row = prepared.loc[index]
            if _blocked(
                row,
                selected_rows,
                adjacency_radius=int(config.adjacency_radius),
                min_separation_km=float(config.min_separation_km),
            ):
                continue
            components = _dynamic_components(
                row, selected_rows, selected_regions, selected_clusters, band_targets
            )
            add(index, components, reason="random_control", control=True)

    shortlist_limit = max(5_000, regular_capacity * 50)
    if len(eligible) > shortlist_limit:
        eligible = eligible.copy()
        eligible["_static_selection_score"] = (
            eligible["score_disagreement"] * weights["disagreement"]
            + eligible["score_uncertainty"] * weights["uncertainty"]
            + eligible["score_diversity"] * weights["diversity"]
            + eligible["score_underrepresented"] * weights["underrepresented"]
            + eligible["score_band_score"] * weights["score_band"]
        )
        representative_indices = (
            eligible.sort_values(
                ["_static_selection_score", "_stable_key"],
                ascending=[False, True],
                kind="mergesort",
            )
            .groupby(["region", "class_id"], sort=True)
            .head(1)
            .index.tolist()
        )
        ranked_indices = (
            eligible.sort_values(
                ["_static_selection_score", "_stable_key"],
                ascending=[False, True],
                kind="mergesort",
            )
            .head(max(1, shortlist_limit * 3 // 4))
            .index.tolist()
        )
        exploratory_indices = (
            eligible.sort_values(["_random_key", "_stable_key"], kind="mergesort")
            .head(shortlist_limit - len(ranked_indices))
            .index.tolist()
        )
        shortlist = list(
            dict.fromkeys(representative_indices + ranked_indices + exploratory_indices)
        )
        eligible = eligible.loc[shortlist[:shortlist_limit]].copy()

    while (
        len([item for item in selected_indices if not records[item]["is_qa_overlap"]])
        < regular_capacity
    ):
        available = [index for index in eligible.index.tolist() if index not in records]
        ranked: list[tuple[float, str, int, dict[str, float]]] = []
        for index in available:
            row = prepared.loc[index]
            if _blocked(
                row,
                selected_rows,
                adjacency_radius=int(config.adjacency_radius),
                min_separation_km=float(config.min_separation_km),
            ):
                continue
            components = _dynamic_components(
                row, selected_rows, selected_regions, selected_clusters, band_targets
            )
            ranked.append(
                (
                    _weighted_score(components, weights),
                    str(row["_stable_key"]),
                    index,
                    components,
                )
            )
        if not ranked:
            break
        ranked.sort(key=lambda item: (-item[0], item[1]))
        _, _, index, components = ranked[0]
        add(index, components, reason=_reason(components))

    # Repeat/overlap rows are intentionally exempt from the completed-label
    # filter, but are still kept spatially separate from one another and from
    # newly selected rows.
    if requested_overlap:
        overlap_order = sorted(
            overlap_pool.index.tolist(),
            key=lambda index: (
                prepared.loc[index, "_stable_key"],
                prepared.loc[index, "_image_identity"],
            ),
        )
        selected_overlap_count = 0
        for index in overlap_order:
            if selected_overlap_count >= requested_overlap:
                break
            row = prepared.loc[index]
            if _blocked(
                row,
                selected_rows,
                adjacency_radius=int(config.adjacency_radius),
                min_separation_km=float(config.min_separation_km),
            ):
                continue
            components = _dynamic_components(
                row, selected_rows, selected_regions, selected_clusters, band_targets
            )
            add(index, components, reason="qa_overlap", overlap=True)
            selected_overlap_count += 1

    output = (
        prepared.loc[selected_indices].copy()
        if selected_indices
        else prepared.iloc[0:0].copy()
    )
    output = output.reset_index(drop=True)
    output_columns_to_drop = [
        column for column in output.columns if column.startswith("_")
    ]
    if output_columns_to_drop:
        output = output.drop(columns=output_columns_to_drop)
    for column in (
        "selection_reason",
        "selection_score",
        "selection_rank",
        "rank",
        "batch_id",
        "run_id",
        "is_random_control",
        "is_qa_overlap",
        "uncertainty_observed",
        "disagreement_score",
        "uncertainty_score",
        "diversity_score",
        "geographic_score",
        "underrepresented_score",
        "score_band_component",
        "random_control_score",
    ):
        if column in output.columns:
            output = output.drop(columns=[column])
    batch_contract = {
        "run_name": str(config.run_name),
        "seed": int(config.seed),
        "batch_size": int(config.batch_size),
        "adjacency_radius": int(config.adjacency_radius),
        "minimum_separation_km": float(config.min_separation_km),
        "qa_overlap_count": int(config.qa_overlap_count),
        "qa_overlap_fraction": float(config.qa_overlap_fraction),
        "random_control_count": int(config.random_control_count),
        "random_control_fraction": float(config.random_control_fraction),
        "weights": {key: float(value) for key, value in weights.items()},
        "geographic_split_registry_sha256": sha256_bytes(
            stable_json_bytes(splits.attrs["geographic_split_registry"])
        ),
        "selected_identities": [
            str(prepared.loc[index, "image_path"]) for index in selected_indices
        ],
    }
    contract_digest = sha256_bytes(
        json.dumps(batch_contract, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    )
    batch_id = "batch-" + contract_digest[:16]
    output["selection_reason"] = [
        records[index]["selection_reason"] for index in selected_indices
    ]
    output["selection_score"] = [
        round(float(records[index]["selection_score"]), 12)
        for index in selected_indices
    ]
    output["selection_rank"] = list(range(1, len(output) + 1))
    output["rank"] = output["selection_rank"]
    output["batch_id"] = batch_id
    output["run_id"] = str(config.run_name)
    output["is_random_control"] = [
        records[index]["is_random_control"] for index in selected_indices
    ]
    output["is_qa_overlap"] = [
        records[index]["is_qa_overlap"] for index in selected_indices
    ]
    output["uncertainty_observed"] = [
        bool(
            prepared.loc[index, "_uncertainty_raw"]
            == prepared.loc[index, "_uncertainty_raw"]
        )
        for index in selected_indices
    ]
    component_columns = {
        "disagreement": "disagreement_score",
        "uncertainty": "uncertainty_score",
        "diversity": "diversity_score",
        "geographic": "geographic_score",
        "underrepresented": "underrepresented_score",
        "score_band": "score_band_component",
        "random_control": "random_control_score",
    }
    for component, column in component_columns.items():
        output[column] = [
            round(float(records[index]["components"].get(component, 0.0)), 12)
            for index in selected_indices
        ]
        output[f"component_{component}"] = output[column]
    # Keep the output easy for the web annotator to consume while retaining the
    # original candidate columns as auxiliary metadata.
    preferred = [
        "image_path",
        "satellite_path",
        "terrain_path",
        "image_id",
        "tile_id",
        "region",
        "class_id",
        "z",
        "x",
        "y",
        "lat",
        "lon",
        "score_band",
        "selection_reason",
        "selection_score",
        "selection_rank",
        "rank",
        "batch_id",
        "run_id",
        "disagreement_score",
        "uncertainty_score",
        "diversity_score",
        "geographic_score",
        "underrepresented_score",
        "score_band_component",
        "random_control_score",
        "component_disagreement",
        "component_uncertainty",
        "component_diversity",
        "component_geographic",
        "component_underrepresented",
        "component_score_band",
        "component_random_control",
        "uncertainty_observed",
        "is_random_control",
        "is_qa_overlap",
    ]
    ordered = [column for column in preferred if column in output.columns]
    ordered.extend(column for column in output.columns if column not in ordered)
    output = output[ordered]
    output.attrs["batch_id"] = batch_id
    output.attrs["run_id"] = str(config.run_name)

    audit = audit_geographic_leakage(
        splits, adjacency_radius=int(config.adjacency_radius)
    )
    reason_counts = (
        output["selection_reason"].value_counts().sort_index().to_dict()
        if not output.empty
        else {}
    )
    diagnostics: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_name": str(config.run_name),
        "batch_id": batch_id,
        "seed": int(config.seed),
        "candidate_rows": int(len(prepared)),
        "eligible_rows": int(eligible_pool_count),
        "shortlist_rows": int(len(eligible)),
        "selected_rows": int(len(output)),
        "scored_model_rows": scored_count,
        "uncertainty_rows_observed": uncertainty_count,
        "uncertainty_available": bool(uncertainty_count > 0),
        "prior_annotated_rows": int(prepared["_prior_annotated"].sum()),
        "requested_overlap_rows": requested_overlap,
        "selected_overlap_rows": int(output["is_qa_overlap"].sum())
        if not output.empty
        else 0,
        "requested_random_controls": requested_controls,
        "selected_random_controls": int(output["is_random_control"].sum())
        if not output.empty
        else 0,
        "adjacency_radius": int(config.adjacency_radius),
        "minimum_separation_km": float(config.min_separation_km),
        "weights": {key: float(value) for key, value in weights.items()},
        "stable_ordering": "selection_rank ascending; score ties use deterministic SHA-256 identity key",
        "component_availability": {
            "disagreement": bool(
                prepared["model_score_available"].any()
                and prepared["heuristic_score_available"].any()
            ),
            "uncertainty": bool(uncertainty_count > 0),
            "embedding_features": bool(prepared["_feature_vector"].notna().any()),
            "embedding_clusters": bool(prepared["_cluster"].ne("").any()),
            "geography": bool(
                prepared["region"].ne("unknown").any()
                or prepared[["lat", "lon"]].notna().all(axis=1).any()
            ),
        },
        "reason_distribution": {
            str(key): int(value) for key, value in reason_counts.items()
        },
        "score_band_distribution": {
            str(key): int(value)
            for key, value in (
                output["score_band"].value_counts().sort_index().to_dict().items()
                if not output.empty and "score_band" in output.columns
                else []
            )
        },
        "region_distribution": {
            str(key): int(value)
            for key, value in (
                output["region"].value_counts().sort_index().to_dict().items()
                if not output.empty
                else []
            )
        },
        "cluster_distribution": {
            str(key): int(value)
            for key, value in (
                output.get(
                    "embedding_cluster",
                    output.get("cluster_id", pd.Series(dtype=object)),
                )
                .value_counts()
                .sort_index()
                .to_dict()
                .items()
                if not output.empty
                else []
            )
        },
        "geographic_coverage": {
            "unique_regions": sorted(
                str(value) for value in output["region"].dropna().unique()
            )
            if not output.empty and "region" in output.columns
            else [],
            "lat_min": _finite_number(output["lat"].min())
            if not output.empty
            and "lat" in output.columns
            and output["lat"].notna().any()
            else None,
            "lat_max": _finite_number(output["lat"].max())
            if not output.empty
            and "lat" in output.columns
            and output["lat"].notna().any()
            else None,
            "lon_min": _finite_number(output["lon"].min())
            if not output.empty
            and "lon" in output.columns
            and output["lon"].notna().any()
            else None,
            "lon_max": _finite_number(output["lon"].max())
            if not output.empty
            and "lon" in output.columns
            and output["lon"].notna().any()
            else None,
        },
        "geographic_split_counts": {
            str(key): int(value)
            for key, value in splits["split"]
            .value_counts()
            .sort_index()
            .to_dict()
            .items()
        },
        "leakage_audit_valid": bool(audit["valid"]),
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": str(config.run_name),
        "run_name": str(config.run_name),
        "batch_id": batch_id,
        "mode": "active_learning_selection",
        "seed": int(config.seed),
        "row_count": int(len(output)),
        "ordering": "selection_rank ascending; canonical SHA-256 identity tie-break",
        "input_columns": [str(column) for column in candidates.columns],
        "output_columns": [str(column) for column in output.columns],
        "selection_config": {
            "batch_size": int(config.batch_size),
            "adjacency_radius": int(config.adjacency_radius),
            "minimum_separation_km": float(config.min_separation_km),
            "qa_overlap_count": int(config.qa_overlap_count),
            "qa_overlap_fraction": float(config.qa_overlap_fraction),
            "random_control_count": int(config.random_control_count),
            "random_control_fraction": float(config.random_control_fraction),
            "weights": {key: float(value) for key, value in weights.items()},
        },
        "selection_contract": batch_contract,
        "selection_contract_sha256": contract_digest,
        "geographic_split_registry": {
            "schema": GEOGRAPHIC_REGISTRY_SCHEMA,
            "rule": splits.attrs["geographic_split_registry"]["rule"],
            "sha256": batch_contract["geographic_split_registry_sha256"],
        },
        "uncertainty_definition": "normalized provided uncertainty column only; absent values remain unavailable",
    }
    return SelectionArtifacts(
        selected=output,
        normalized_candidates=split_source,
        diagnostics=jsonable(diagnostics),
        batch_manifest=jsonable(manifest),
        geographic_splits=splits,
        leakage_audit=jsonable(audit),
    )


def select_candidates(
    candidates: pd.DataFrame,
    *,
    batch_size: int = 100,
    seed: int = 0,
    run_name: str = "active_learning",
    prior_annotations: Any = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """Convenience API returning only the selected rows.

    Diagnostics and the manifest are available through ``DataFrame.attrs`` and
    through :func:`select_batch` when callers need the complete artifact set.
    """
    run_name = validate_run_name(run_name)

    config = SelectionConfig(
        batch_size=batch_size, seed=seed, run_name=run_name, **kwargs
    )
    artifacts = select_batch(
        candidates, config=config, prior_annotations=prior_annotations
    )
    artifacts.selected.attrs["diagnostics"] = artifacts.diagnostics
    artifacts.selected.attrs["batch_manifest"] = artifacts.batch_manifest
    artifacts.selected.attrs["geographic_splits"] = artifacts.geographic_splits
    artifacts.selected.attrs["leakage_audit"] = artifacts.leakage_audit
    return artifacts.selected


def _tile_block(row: pd.Series, block_size: int, block_degrees: float) -> str:
    # Physical blocks ignore region aliases, just like stage-two physical tiles.
    z = _finite_number(row.get("z"))
    x = _finite_number(row.get("x"))
    y = _finite_number(row.get("y"))
    if z is not None and x is not None and y is not None:
        return f"z{int(z)}|b{int(math.floor(x / block_size))}|{int(math.floor(y / block_size))}"
    lat, lon = _row_lat_lon(row)
    if lat is not None and lon is not None:
        return f"g{int(math.floor(lat / block_degrees))}|{int(math.floor(lon / block_degrees))}"
    return f"identity|{_clean_text(row.get('_tile_key')) or _clean_text(row.get('image_path'))}"


def _registry_assignment(block: str, rule: Mapping[str, Any]) -> str:
    draw = _stable_int(int(rule["seed"]), f"split-block\0{block}") / 2**64
    if draw < float(rule["test_fraction"]):
        return "test"
    if draw < float(rule["test_fraction"]) + float(rule["val_fraction"]):
        return "val"
    return "train"


def _geographic_registry(
    registry: Mapping[str, Any] | None, rule: dict[str, Any]
) -> dict[str, Any]:
    """Validate a frozen registry; regions retain even currently absent blocks.

    To audit historical leakage, join each run's geographic_splits.csv
    ``geographic_block``/``region`` against its digest-bound registry snapshot,
    then compare historical train blocks with subsequent val/test blocks.
    Snapshots and the append-only mapping preserve memberships across rounds.
    """
    if registry is None:
        return {"schema": GEOGRAPHIC_REGISTRY_SCHEMA, "rule": rule, "regions": {}}
    payload = json.loads(json.dumps(registry))
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != GEOGRAPHIC_REGISTRY_SCHEMA
    ):
        raise ValueError("unsupported geographic split registry schema")
    recorded_rule = payload.get("rule")
    # Selection randomness may change across rounds. Split randomness is frozen
    # at registry creation, independently of the current selection seed.
    if not isinstance(recorded_rule, dict) or {
        key: value for key, value in recorded_rule.items() if key != "seed"
    } != {key: value for key, value in rule.items() if key != "seed"}:
        raise ValueError(
            "geographic split registry rule changed; use a new run name and registry"
        )
    if not isinstance(recorded_rule.get("seed"), int):
        raise ValueError("geographic split registry requires an integer seed")
    regions = payload.get("regions")
    if not isinstance(regions, dict):
        raise ValueError("geographic split registry requires region mappings")
    for region, assignments in regions.items():
        if not isinstance(region, str) or not isinstance(assignments, dict):
            raise ValueError("geographic split registry has invalid region mapping")
        for block, split in assignments.items():
            if not isinstance(block, str) or split != _registry_assignment(
                block, recorded_rule
            ):
                raise ValueError("geographic split registry assignment changed")
    return payload


def build_geographic_splits(
    frame: pd.DataFrame,
    *,
    seed: int = 0,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    block_size: int = 32,
    block_degrees: float = 0.25,
    adjacency_radius: int = 1,
    adjacency_distance_km: float = 0.0,
    registry: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """Reuse frozen physical-block assignments and exclude leaking boundaries.

    New blocks use a seeded hash threshold, never current pool sizes. Fractions
    are long-run probabilities, not a promise of nonempty small holdout pools.
    """
    if (
        not 0 <= val_fraction < 1
        or not 0 <= test_fraction < 1
        or val_fraction + test_fraction >= 1
    ):
        raise ValueError(
            "val_fraction and test_fraction must be non-negative and sum to less than one"
        )
    if block_size <= 0 or block_degrees <= 0:
        raise ValueError("block_size and block_degrees must be positive")
    split_registry = _geographic_registry(
        registry,
        {
            "name": GEOGRAPHIC_SPLIT_RULE,
            "seed": int(seed),
            "val_fraction": float(val_fraction),
            "test_fraction": float(test_fraction),
            "block_size": int(block_size),
            "block_degrees": float(block_degrees),
            "adjacency_radius": int(adjacency_radius),
            "adjacency_distance_km": float(adjacency_distance_km),
        },
    )
    prepared = (
        _canonicalise(frame, seed=seed)
        if not {"_tile_key", "_stable_key"}.issubset(frame.columns)
        else frame.copy()
    ).reset_index(drop=True)
    if prepared.empty:
        output = prepared.copy()
        output["geographic_block"] = pd.Series(dtype="object")
        output["split"] = pd.Series(dtype="object")
        output.attrs["geographic_split_registry"] = split_registry
        return output

    if prepared[["z", "x", "y"]].notna().all(axis=None):
        prepared["geographic_block"] = (
            "z"
            + prepared["z"].astype("Int64").astype(str)
            + "|b"
            + (prepared["x"].astype("Int64") // block_size).astype(str)
            + "|"
            + (prepared["y"].astype("Int64") // block_size).astype(str)
        )
    else:
        prepared["geographic_block"] = [
            _tile_block(row, block_size=block_size, block_degrees=block_degrees)
            for _, row in prepared.iterrows()
        ]
    regions = split_registry["regions"]
    rule = split_registry["rule"]
    for region, blocks in prepared.groupby("region", sort=True)["geographic_block"]:
        assignments = regions.setdefault(str(region), {})
        for block in sorted(set(blocks)):
            assignments.setdefault(str(block), _registry_assignment(str(block), rule))
    block_split = {
        block: regions[str(region)][block]
        for region, block in zip(
            prepared["region"], prepared["geographic_block"], strict=True
        )
    }
    prepared["split"] = prepared["geographic_block"].map(block_split)
    prepared["split_seed"] = int(rule["seed"])

    initial_audit = audit_geographic_leakage(
        prepared,
        adjacency_radius=adjacency_radius,
        adjacency_distance_km=adjacency_distance_km,
    )
    boundary_rows = {
        int(index)
        for violation in initial_audit["violations"]
        if str(violation.get("kind", "")).startswith("adjacent")
        for index in violation.get("rows", [])
    }
    if boundary_rows:
        prepared = prepared.drop(index=sorted(boundary_rows)).reset_index(drop=True)

    prepared = prepared.sort_values(
        ["split", "geographic_block", "_stable_key"], kind="mergesort"
    ).reset_index(drop=True)
    drop_private = [column for column in prepared.columns if column.startswith("_")]
    if drop_private:
        prepared = prepared.drop(columns=drop_private)
    preferred = [
        "image_path",
        "satellite_path",
        "terrain_path",
        "image_id",
        "tile_id",
        "region",
        "class_id",
        "z",
        "x",
        "y",
        "lat",
        "lon",
        "geographic_block",
        "split",
        "split_seed",
    ]
    ordered = [column for column in preferred if column in prepared.columns]
    ordered.extend(column for column in prepared.columns if column not in ordered)
    output = prepared[ordered]
    output.attrs["excluded_boundary_rows"] = len(boundary_rows)
    output.attrs["geographic_split_registry"] = split_registry
    return output


def audit_geographic_leakage(
    frame: pd.DataFrame,
    *,
    adjacency_radius: int = 1,
    adjacency_distance_km: float = 0.0,
) -> dict[str, Any]:
    """Find duplicate or adjacent tiles assigned to different splits."""

    if "split" not in frame.columns:
        return {
            "schema_version": SCHEMA_VERSION,
            "valid": False,
            "checked_rows": int(len(frame)),
            "duplicate_cross_split": False,
            "adjacent_cross_split": False,
            "violations": [{"kind": "schema", "message": "split column is required"}],
            "split_counts": {},
        }
    prepared = (
        _canonicalise(frame, seed=0, deduplicate=False)
        if not {"_tile_key"}.issubset(frame.columns)
        else frame.reset_index(drop=True).copy()
    )
    # Canonicalisation may discard split if it was not carried as an original
    # column; restore it from the source frame by positional order.
    if "split" not in prepared.columns:
        prepared["split"] = frame.reset_index(drop=True)["split"].astype(str).tolist()
    violations: list[dict[str, Any]] = []
    duplicate_cross = False
    adjacent_cross = False
    identity_splits: dict[str, set[str]] = defaultdict(set)
    identity_rows: dict[str, list[int]] = defaultdict(list)
    for index, row in prepared.iterrows():
        key = _clean_text(row.get("_tile_key")) or _clean_text(row.get("image_path"))
        split = _clean_text(row.get("split"))
        if key:
            identity_splits[key].add(split)
            identity_rows[key].append(int(index))
    for key in sorted(identity_splits):
        splits = sorted(value for value in identity_splits[key] if value)
        if len(splits) > 1:
            duplicate_cross = True
            violations.append(
                {
                    "kind": "duplicate",
                    "tile_key": key,
                    "splits": splits,
                    "rows": identity_rows[key],
                }
            )

    tile_lookup: dict[tuple[int, int, int], int] = {}
    for index, row in prepared.iterrows():
        z, x, y = row.get("z"), row.get("x"), row.get("y")
        if None in (z, x, y) or not all(
            _finite_number(value) is not None for value in (z, x, y)
        ):
            continue
        tile_lookup[(int(z), int(x), int(y))] = int(index)
    seen_pairs: set[tuple[int, int]] = set()
    radius = max(0, int(adjacency_radius))
    for (z, x, y), index in sorted(tile_lookup.items()):
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                other = tile_lookup.get((z, x + dx, y + dy))
                if other is None or other == index:
                    continue
                pair = (min(index, other), max(index, other))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                split_a, split_b = (
                    _clean_text(prepared.loc[index, "split"]),
                    _clean_text(prepared.loc[other, "split"]),
                )
                if split_a and split_b and split_a != split_b:
                    adjacent_cross = True
                    violations.append(
                        {
                            "kind": "adjacent",
                            "tile_keys": [
                                f"z{z}/{x}/{y}",
                                f"z{z}/{int(prepared.loc[other, 'x'])}/{int(prepared.loc[other, 'y'])}",
                            ],
                            "splits": sorted((split_a, split_b)),
                            "rows": [index, other],
                        }
                    )
    if adjacency_distance_km > 0.0:
        geo_rows = [
            (int(index), *_row_lat_lon(row), _clean_text(row.get("split")))
            for index, row in prepared.iterrows()
        ]
        for left_position, left in enumerate(geo_rows):
            left_index, left_lat, left_lon, left_split = left
            if left_lat is None or left_lon is None or not left_split:
                continue
            for right in geo_rows[left_position + 1 :]:
                right_index, right_lat, right_lon, right_split = right
                if (
                    right_lat is None
                    or right_lon is None
                    or not right_split
                    or left_split == right_split
                ):
                    continue
                if (
                    _haversine_km(left_lat, left_lon, right_lat, right_lon)
                    < adjacency_distance_km
                ):
                    adjacent_cross = True
                    violations.append(
                        {
                            "kind": "adjacent_geographic",
                            "distance_km": _haversine_km(
                                left_lat, left_lon, right_lat, right_lon
                            ),
                            "splits": sorted((left_split, right_split)),
                            "rows": [left_index, right_index],
                        }
                    )
    violations.sort(
        key=lambda item: (str(item.get("kind")), json.dumps(item, sort_keys=True))
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "valid": not violations,
        "checked_rows": int(len(prepared)),
        "duplicate_cross_split": duplicate_cross,
        "adjacent_cross_split": adjacent_cross,
        "violation_count": int(len(violations)),
        "violations": violations,
        "split_counts": {
            str(key): int(value)
            for key, value in frame["split"]
            .astype(str)
            .value_counts()
            .sort_index()
            .to_dict()
            .items()
        },
    }


def load_candidate_table(path: str | Path) -> pd.DataFrame:
    """Read CSV or Parquet candidate data with an explicit extension check."""

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"candidate input not found: {source}")
    suffix = source.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(source)
    if suffix in {".csv", ".tsv", ".txt"}:
        return pd.read_csv(
            source, sep="\t" if suffix == ".tsv" else ",", low_memory=False
        )
    raise ValueError(f"candidate input must be CSV or Parquet: {source}")


def _existing_selection_matches(
    paths: Mapping[str, Path], artifacts: SelectionArtifacts
) -> bool:
    """Admit only a complete, unchanged selection contract for an existing run."""
    if not any(path.exists() for path in paths.values()):
        return False
    error = "existing selection contract is incomplete or changed; use a new run name"
    if not all(path.is_file() for path in paths.values()):
        raise ValueError(error)
    try:
        manifest = json.loads(paths["batch_manifest_json"].read_text(encoding="utf-8"))
        diagnostics = json.loads(
            paths["selection_diagnostics_json"].read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ValueError(error) from exc
    if not isinstance(manifest, dict) or "run_identity" not in manifest:
        raise ValueError(error)
    if manifest["run_identity"] != artifacts.batch_manifest["run_identity"]:
        raise ValueError("selection run identity changed; use a new run name")
    if manifest != artifacts.batch_manifest or diagnostics != artifacts.diagnostics:
        raise ValueError(error)
    for key in (
        "annotation_batch_csv",
        "geographic_splits_csv",
        "leakage_audit_json",
        "geographic_split_registry_json",
    ):
        record = manifest["outputs"][key]
        path = paths[key]
        if (
            path.stat().st_size != record["bytes"]
            or sha256_file(path) != record["sha256"]
        ):
            raise ValueError(error)
    return True


def run_selection(
    candidate_input: str | Path,
    *,
    output_dir: str | Path = "data/processed/active_learning",
    run_name: str = "active_learning",
    config: SelectionConfig | None = None,
    prior_annotations: Any = None,
) -> SelectionArtifacts:
    """Persist a fixed selection contract, refusing changed or incomplete reruns."""
    run_name = validate_run_name(run_name)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    # Serialize registry extensions so concurrent rounds cannot lose history.
    with (root / ".geographic_split_registry.lock").open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            return _run_selection(
                candidate_input,
                output_dir=root,
                run_name=run_name,
                config=config,
                prior_annotations=prior_annotations,
            )
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _run_selection(
    candidate_input: str | Path,
    *,
    output_dir: Path,
    run_name: str,
    config: SelectionConfig | None,
    prior_annotations: Any,
) -> SelectionArtifacts:
    run_name = validate_run_name(run_name)
    source = Path(candidate_input)
    candidates = load_candidate_table(source)
    if config is None:
        config = SelectionConfig(run_name=run_name)
    elif config.run_name != run_name:
        config = SelectionConfig(
            batch_size=config.batch_size,
            seed=config.seed,
            run_name=run_name,
            adjacency_radius=config.adjacency_radius,
            min_separation_km=config.min_separation_km,
            qa_overlap_count=config.qa_overlap_count,
            qa_overlap_fraction=config.qa_overlap_fraction,
            random_control_count=config.random_control_count,
            random_control_fraction=config.random_control_fraction,
            weights=config.weights,
        )
    base = output_dir / run_name
    registry_path = output_dir / "geographic_split_registry.json"
    snapshot_path = base / "geographic_split_registry.json"
    # Reproduction uses the historical snapshot, not a later extended registry.
    registry_source = snapshot_path if snapshot_path.is_file() else registry_path
    registry = (
        json.loads(registry_source.read_text(encoding="utf-8"))
        if registry_source.is_file()
        else None
    )
    artifacts = select_batch(
        candidates,
        config=config,
        prior_annotations=prior_annotations,
        split_registry=registry,
    )
    registry = artifacts.geographic_splits.attrs["geographic_split_registry"]
    registry_payload = stable_json_bytes(registry)
    registry_record = {
        "path": str(snapshot_path),
        "sha256": sha256_bytes(registry_payload),
        "bytes": len(registry_payload),
        "schema": GEOGRAPHIC_REGISTRY_SCHEMA,
        "rule": registry["rule"],
    }
    artifacts.batch_manifest["geographic_split_registry"] = registry_record
    if isinstance(prior_annotations, (str, Path)):
        prior_digest = sha256_file(prior_annotations)
    elif isinstance(prior_annotations, pd.DataFrame):
        prior_digest = sha256_bytes(
            prior_annotations.to_csv(index=False, lineterminator="\n").encode("utf-8")
        )
    else:
        prior_digest = None
    batch_path = base / "annotation_batch.csv"
    split_path = base / "geographic_splits.csv"
    diagnostics_path = base / "selection_diagnostics.json"
    manifest_path = base / "batch_manifest.json"
    leakage_path = base / "leakage_audit.json"
    batch_text = artifacts.selected.to_csv(index=False, lineterminator="\n")
    split_text = artifacts.geographic_splits.to_csv(index=False, lineterminator="\n")
    batch_payload = batch_text.encode("utf-8")
    split_payload = split_text.encode("utf-8")
    leakage_payload = stable_json_bytes(artifacts.leakage_audit)
    input_digest = sha256_file(source)
    batch_digest = sha256_bytes(batch_payload)
    split_digest = sha256_bytes(split_payload)
    leakage_digest = sha256_bytes(leakage_payload)
    batch_bytes = len(batch_payload)
    split_bytes = len(split_payload)
    leakage_bytes = len(leakage_payload)
    artifacts.batch_manifest["candidate_input"] = {
        "path": str(source),
        "sha256": input_digest,
        "rows": int(len(candidates)),
    }
    artifacts.batch_manifest["run_identity"] = {
        "candidate_input": artifacts.batch_manifest["candidate_input"],
        "seed": artifacts.batch_manifest["seed"],
        "selection_config": artifacts.batch_manifest["selection_config"],
        "prior_annotations_sha256": prior_digest,
    }
    artifacts.batch_manifest["outputs"] = {
        "annotation_batch_csv": {
            "path": str(batch_path),
            "sha256": batch_digest,
            "bytes": batch_bytes,
        },
        "batch_manifest_json": str(manifest_path),
        "selection_diagnostics_json": str(diagnostics_path),
        "geographic_splits_csv": {
            "path": str(split_path),
            "sha256": split_digest,
            "bytes": split_bytes,
        },
        "leakage_audit_json": {
            "path": str(leakage_path),
            "sha256": leakage_digest,
            "bytes": leakage_bytes,
        },
        "geographic_split_registry_json": registry_record,
    }
    artifacts.diagnostics["candidate_input"] = {
        "path": str(source),
        "sha256": input_digest,
    }
    artifacts.diagnostics["outputs"] = artifacts.batch_manifest["outputs"]
    paths = {
        "annotation_batch_csv": batch_path,
        "geographic_splits_csv": split_path,
        "leakage_audit_json": leakage_path,
        "batch_manifest_json": manifest_path,
        "selection_diagnostics_json": diagnostics_path,
        "geographic_split_registry_json": snapshot_path,
    }
    if _existing_selection_matches(paths, artifacts):
        return artifacts
    base.mkdir(parents=True, exist_ok=True)
    # Validate against the append-only root registry before publishing a round.
    if registry_path.is_file():
        current = _geographic_registry(
            json.loads(registry_path.read_text(encoding="utf-8")), registry["rule"]
        )
        if current["rule"] != registry["rule"]:
            raise ValueError("geographic split registry seed changed")
        for region, assignments in registry["regions"].items():
            current["regions"].setdefault(region, {}).update(assignments)
    else:
        current = registry
    atomic_write_json(registry_path, current)
    atomic_write_json(snapshot_path, registry)
    atomic_write_text(batch_path, batch_text)
    atomic_write_text(split_path, split_text)
    atomic_write_json(leakage_path, artifacts.leakage_audit)
    atomic_write_json(manifest_path, artifacts.batch_manifest)
    atomic_write_json(diagnostics_path, artifacts.diagnostics)
    return artifacts
