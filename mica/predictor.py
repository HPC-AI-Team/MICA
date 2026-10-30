"""Portable memory/time prediction with configuration-aware serialization."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from math import isfinite
from pathlib import Path
from typing import Any

from .planner import CandidateRegion

TIME_ALPHAS = (0.0, 1e-6, 1e-4, .001, .01, .1, 1.0, 10.0, 100.0)
TARGETS = ("m1_saving_mb", "m2_saving_mb", "m1_cost_ms", "m2_cost_ms")


def _checked_columns(columns: list[str]) -> list[str]:
    columns = list(columns)
    if not columns or any(not isinstance(name, str) for name in columns):
        raise ValueError("Design columns must be nonempty strings")
    if columns[0] != "bias" or len(set(columns)) != len(columns):
        raise ValueError("Design columns must be unique and start with bias")
    for name in columns[1:]:
        terms = name[:-2].split("*") if name.endswith("^2") else name.split("*")
        if (len(terms) > 2 or (name.endswith("^2") and len(terms) != 1)
                or any(not term.isidentifier() or term == "bias" for term in terms)):
            raise ValueError(f"Invalid design column: {name!r}")
    return columns


def _metadata_copy(metadata: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        raise ValueError("Configuration metadata must be a JSON object")
    try:
        copied = json.loads(json.dumps(metadata, allow_nan=False, sort_keys=True))
    except (TypeError, ValueError) as exc:
        raise ValueError("Configuration metadata must contain finite JSON values") from exc
    if copied != metadata:
        raise ValueError("Configuration metadata must use JSON objects, lists and scalar values")
    return copied


@dataclass(frozen=True)
class QuadraticPredictor:
    """Coefficients for an explicit basis, including caller-precomputed terms."""

    columns: list[str]
    coefficients: list[float]
    alpha: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", _checked_columns(self.columns))
        object.__setattr__(self, "coefficients", [float(value) for value in self.coefficients])
        if (len(self.coefficients) != len(self.columns)
                or not all(isfinite(value) for value in self.coefficients)):
            raise ValueError("Need one finite coefficient per design column")
        if not isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("Ridge strength must be finite and nonnegative")

    def predict(self, features: dict[str, float]) -> float:
        result = float(sum(a * b for a, b in zip(
            self.coefficients, feature_row(features, self.columns), strict=True
        )))
        if not isfinite(result):
            raise ValueError("Prediction must be finite")
        return result


def quadratic_columns(features: list[str]) -> list[str]:
    if not features or len(set(features)) != len(features):
        raise ValueError("Feature names must be nonempty and unique")
    if any(not name.isidentifier() or name == "bias" for name in features):
        raise ValueError("Feature names must be identifiers other than bias")
    return ["bias", *features, *(name + "^2" for name in features),
            *(a + "*" + b for i, a in enumerate(features) for b in features[i + 1:])]


def feature_row(features: dict[str, float], columns: list[str]) -> list[float]:
    """Evaluate the supplied basis without adding or transforming columns."""
    def value(name: str) -> float:
        if name == "bias":
            return 1.0
        if name.endswith("^2"):
            return float(features[name[:-2]]) ** 2
        if "*" in name:
            left, right = name.split("*")
            return float(features[left]) * float(features[right])
        return float(features[name])

    try:
        row = [value(name) for name in columns]
    except OverflowError as exc:
        raise ValueError("Features must be finite") from exc
    if not all(isfinite(v) for v in row):
        raise ValueError("Features must be finite")
    return row


def fit_quadratic(
    features: list[dict[str, float]], targets: list[float], *,
    feature_names: list[str] | None = None, columns: list[str] | None = None,
    alphas: tuple[float, ...] = (0.0,),
) -> QuadraticPredictor:
    """Fit polynomial ridge; select alpha on calibration-only leave-one-out MAPE.

    Supply exactly one of feature_names and columns. Explicit columns are
    used as-is, including any precomputed per-item squared sums. By default,
    feature_names expands into a full quadratic basis.
    Scaling is recomputed inside every fold. The intercept is unpenalized.
    The CV denominator floor is 0.1 in target units, matching time calibration.
    Raw predictions are preserved; the DP clamps negative candidate costs.
    """
    import numpy as np

    if (feature_names is None) == (columns is None):
        raise ValueError("Supply exactly one of feature_names and columns")
    columns = quadratic_columns(feature_names) if columns is None else _checked_columns(columns)
    x = np.asarray([feature_row(f, columns) for f in features], dtype=float)
    y = np.asarray(targets, dtype=float)
    if len(features) < 2 or y.shape != (len(features),) or not np.isfinite(y).all():
        raise ValueError("Need at least two finite, aligned calibration rows")
    if not alphas or any(not np.isfinite(a) or a < 0 for a in alphas):
        raise ValueError("Ridge strengths must be finite and nonnegative")

    def solve(inputs, labels, alpha):
        center = inputs.mean(axis=0)
        center[0] = 0
        scale = inputs.std(axis=0)
        scale[scale == 0] = 1
        z = (inputs - center) / scale
        penalty = np.eye(z.shape[1])
        penalty[0, 0] = 0
        beta = np.linalg.lstsq(
            np.vstack([z, np.sqrt(alpha) * penalty]),
            np.concatenate([labels, np.zeros(z.shape[1])]), rcond=None,
        )[0]
        coef = beta / scale
        coef[0] -= float(coef @ center)
        return coef

    def score(alpha):
        predictions = []
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            predictions.append(float(x[i] @ solve(x[keep], y[keep], alpha)))
        return float(np.mean(abs(np.asarray(predictions) - y) / np.maximum(abs(y), 0.1)))

    alpha = min(alphas, key=score) if len(alphas) > 1 else alphas[0]
    return QuadraticPredictor(columns, solve(x, y, alpha).tolist(), float(alpha))


@dataclass(frozen=True)
class PredictionBundle:
    peak: QuadraticPredictor
    regions: dict[str, dict[str, QuadraticPredictor]]
    calibration_ids: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", _metadata_copy(self.metadata))
        if not self.regions or any(set(fits) != set(TARGETS) for fits in self.regions.values()):
            raise ValueError("Every predictor family must contain exactly the four mode targets")
        ids = [str(value) for value in self.calibration_ids]
        if len(set(ids)) != len(ids):
            raise ValueError("Calibration IDs must be unique")
        object.__setattr__(self, "calibration_ids", ids)

    def require_metadata(self, expected: dict[str, Any]) -> None:
        """Require exact configuration identity, rejecting missing old metadata.

        The caller defines the schema: model, precision, loss, chunking, etc.
        """
        expected = _metadata_copy(expected)
        if not expected or not self.metadata:
            raise ValueError("Configuration metadata is missing; recalibrate for this configuration")
        if self.metadata != expected:
            raise ValueError("Predictor configuration metadata does not match the requested configuration")

    def predict_policy(self, features: dict[str, float], policy: dict[str, str],
                       families: dict[str, str]) -> tuple[float, float]:
        """Return raw additive policy predictions in MiB and milliseconds."""
        if set(policy) != set(families):
            raise ValueError("Policy must assign every supplied region exactly once")
        peak, extra = self.peak.predict(features), 0.0
        aliases = {"none": "M0", "ho_only": "M1", "full": "M2", "M0": "M0", "M1": "M1", "M2": "M2"}
        for region, mode in policy.items():
            if families[region] not in self.regions:
                raise ValueError(f"Unknown predictor family: {families[region]!r}")
            if mode not in aliases:
                raise ValueError("Unknown checkpoint mode")
            mode = aliases[mode]
            if mode == "M0":
                continue
            fits = self.regions[families[region]]
            peak -= fits[mode.lower() + "_saving_mb"].predict(features)
            extra += fits[mode.lower() + "_cost_ms"].predict(features)
        return peak, extra

    def candidates(self, features: dict[str, float], families: dict[str, str]) -> list[CandidateRegion]:
        return [CandidateRegion(name=name, **{key: fit.predict(features) for key, fit in
                                             self.regions[family].items()})
                for name, family in families.items()]

    def save(self, path: str | Path) -> None:
        payload = dict(format_version=1, **asdict(self))
        Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, *, expected_metadata: dict[str, Any] | None = None) -> PredictionBundle:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format_version", 1) != 1:
            raise ValueError("Unsupported predictor bundle format version")
        bundle = cls(QuadraticPredictor(**data["peak"]),
                     {family: {target: QuadraticPredictor(**fit) for target, fit in fits.items()}
                      for family, fits in data["regions"].items()},
                     data["calibration_ids"], data.get("metadata", {}))
        if expected_metadata is not None:
            bundle.require_metadata(expected_metadata)
        return bundle


def _design_options(data: dict, *, timing: bool = False) -> dict:
    prefix = "time_" if timing and ("time_columns" in data or "time_feature_names" in data) else ""
    names, columns = data.get(prefix + "feature_names"), data.get(prefix + "columns")
    if (names is None) == (columns is None):
        raise ValueError(f"Supply exactly one of {prefix}feature_names and {prefix}columns")
    return {"feature_names": names, "columns": columns}


def fit_bundle(data: dict) -> PredictionBundle:
    """Fit calibration records using feature_names or explicit columns.

    Optional time_feature_names/time_columns override the time basis. Top-level
    metadata describes the common configuration; any per-row metadata must
    match it. Metadata is copied into the returned bundle.

    Each batch has id (an anonymous integer), features, peak_mb and regions.
    regions maps family names to the four TARGETS. Optional valid=False rows
    are rejected. Supply only allocator-clean labels from protected calibration.
    """
    batches = data["batches"]
    ids = [str(row["id"]) for row in batches]
    if len(batches) < 2 or any(not value.isdecimal() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Use at least two distinct anonymous integer batch IDs")
    if any(not row.get("valid", True) for row in batches):
        raise ValueError("Exclude invalid calibration batches before fitting")
    metadata = _metadata_copy(data.get("metadata", {}))
    for row in batches:
        if "metadata" in row and _metadata_copy(row["metadata"]) != metadata:
            raise ValueError("Calibration configuration metadata does not match the common configuration")
    families = set(batches[0]["regions"])
    if not families or any(set(row["regions"]) != families for row in batches):
        raise ValueError("Every calibration batch must contain the same families")
    if any(not family.isidentifier() for family in families):
        raise ValueError("Family names must be anonymous identifiers")
    if any(set(row["regions"][family]) != set(TARGETS) for row in batches for family in families):
        raise ValueError("Every calibration family must contain exactly the four mode targets")
    features = [row["features"] for row in batches]
    memory_basis, time_basis = _design_options(data), _design_options(data, timing=True)
    peak = fit_quadratic(features, [row["peak_mb"] for row in batches], **memory_basis)
    regions = {}
    for family in sorted(families):
        regions[family] = {}
        for target in TARGETS:
            timing = target.endswith("cost_ms")
            regions[family][target] = fit_quadratic(
                features, [row["regions"][family][target] for row in batches],
                **(time_basis if timing else memory_basis),
                alphas=TIME_ALPHAS if timing else (0.0,),
            )
    return PredictionBundle(peak, regions, ids, metadata)


__all__ = ["QuadraticPredictor", "PredictionBundle", "quadratic_columns", "feature_row",
           "fit_quadratic", "fit_bundle"]
