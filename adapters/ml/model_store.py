"""Model artifact persistence adapter.

Saves and loads fitted models, fitted FeatureEncoder, expected input schema,
and evaluation metadata as a single validated bundle so inference never
retrains on startup and rejects incompatible artifacts cleanly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from adapters.ml.feature_encoder import FeatureEncoder
from domain.exceptions import DomainError

SCHEMA_VERSION = "1.0"
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent.parent / "artifacts"

EXPECTED_RAW_FEATURES: tuple[str, ...] = (
    "shipping_mode",
    "days_for_shipment_scheduled",
    "order_month",
    "order_day_of_week",
    "order_region",
    "benefit_per_order",
    "sales_per_customer",
    "order_profit_per_order",
    "item_count",
    "total_quantity",
    "total_discount",
    "avg_unit_price",
)


class ArtifactLoadError(DomainError):
    """Raised when saved model artifacts are missing, corrupted, or incompatible."""


@dataclass
class ModelBundle:
    """Loaded inference bundle containing model, encoder, and metadata."""

    model: Any
    encoder: FeatureEncoder
    feature_names: list[str]
    metadata: dict[str, Any]
    model_path: Path
    encoder_path: Path
    metadata_path: Path


def save_model_bundle(
    model: Any,
    encoder: FeatureEncoder,
    metadata: dict[str, Any],
    *,
    artifact_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    prefix: str = "routecast_xgb",
) -> ModelBundle:
    """Persist fitted model, fitted encoder, and JSON metadata to disk."""
    out_dir = Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_names = encoder.get_feature_names()
    model_path = out_dir / f"{prefix}_model.joblib"
    encoder_path = out_dir / f"{prefix}_encoder.joblib"
    metadata_path = out_dir / f"{prefix}_metadata.json"

    enriched_meta: dict[str, Any] = {
        **metadata,
        "schema_version": SCHEMA_VERSION,
        "saved_at_utc": datetime.now(UTC).isoformat(),
        "expected_raw_features": list(EXPECTED_RAW_FEATURES),
        "encoded_feature_names": feature_names,
        "n_encoded_features": len(feature_names),
    }

    joblib.dump(model, model_path)
    joblib.dump(encoder, encoder_path)
    metadata_path.write_text(json.dumps(enriched_meta, indent=2), encoding="utf-8")

    return ModelBundle(
        model=model,
        encoder=encoder,
        feature_names=feature_names,
        metadata=enriched_meta,
        model_path=model_path,
        encoder_path=encoder_path,
        metadata_path=metadata_path,
    )


def load_model_bundle(
    *,
    artifact_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    prefix: str = "routecast_xgb",
) -> ModelBundle:
    """Load and validate a previously saved model bundle."""
    in_dir = Path(artifact_dir)
    model_path = in_dir / f"{prefix}_model.joblib"
    encoder_path = in_dir / f"{prefix}_encoder.joblib"
    metadata_path = in_dir / f"{prefix}_metadata.json"

    missing = [
        p.name for p in (model_path, encoder_path, metadata_path) if not p.exists()
    ]
    if missing:
        raise ArtifactLoadError(
            f"Model bundle '{prefix}' is incomplete or missing in {in_dir}. "
            f"Missing files: {missing}."
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        model = joblib.load(model_path)
        encoder = joblib.load(encoder_path)
    except Exception as exc:
        raise ArtifactLoadError(
            f"Failed to load model bundle '{prefix}' from {in_dir}: {exc}"
        ) from exc

    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ArtifactLoadError(
            f"Incompatible artifact schema version: expected '{SCHEMA_VERSION}', "
            f"got '{metadata.get('schema_version')}'."
        )

    if not isinstance(encoder, FeatureEncoder):
        raise ArtifactLoadError(
            f"Saved encoder has unexpected type: {type(encoder).__name__}."
        )

    feature_names = encoder.get_feature_names()
    saved_names = metadata.get("encoded_feature_names")
    if saved_names is not None and list(saved_names) != list(feature_names):
        raise ArtifactLoadError(
            "Encoder feature names do not match metadata schema. Re-run training."
        )

    return ModelBundle(
        model=model,
        encoder=encoder,
        feature_names=feature_names,
        metadata=metadata,
        model_path=model_path,
        encoder_path=encoder_path,
        metadata_path=metadata_path,
    )
