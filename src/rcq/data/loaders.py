"""Read and write dataset bundles in the documented CSV schema."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .schema import SPECS, DatasetSpec

MANIFEST = "MANIFEST.json"


def as_datetime(values) -> pd.Series:
    """Parse to ``datetime64[ns]`` so that joins never mix time resolutions."""
    return pd.to_datetime(values, errors="coerce").astype("datetime64[ns]")


@dataclass
class DataBundle:
    securities: pd.DataFrame
    prices: pd.DataFrame
    fundamentals: pd.DataFrame
    commodities: pd.DataFrame
    rates: pd.DataFrame
    revenue_mix: pd.DataFrame | None = None
    company_countries: pd.DataFrame | None = None
    country_risk: pd.DataFrame | None = None
    benchmark: pd.DataFrame | None = None
    manifest: dict = field(default_factory=dict)

    @property
    def data_status(self) -> str:
        return str(self.manifest.get("data_status", "UNKNOWN"))

    def frames(self) -> dict[str, pd.DataFrame | None]:
        return {name: getattr(self, name) for name in SPECS}


def _normalise(df: pd.DataFrame, spec: DatasetSpec) -> pd.DataFrame:
    missing = [c for c in spec.required if c not in df.columns]
    if missing:
        raise ValueError(f"{spec.filename}: missing required columns {missing}")
    out = df.copy()
    for col in spec.optional:
        if col not in out.columns:
            out[col] = pd.NA if col in ("delisting_reason", "exchange", "name") else float("nan")
    for col in spec.date_columns:
        if col in out.columns:
            out[col] = as_datetime(out[col])
    for col in ("ticker", "commodity", "country", "primary_commodity", "delisting_reason", "frequency"):
        if col in out.columns:
            out[col] = out[col].astype("string").str.strip()
    if spec.key:
        out = out.sort_values(list(spec.key), kind="mergesort").reset_index(drop=True)
    return out


def normalise_bundle(bundle: DataBundle) -> DataBundle:
    """Apply schema normalisation (dtypes, sorting) to every frame of an in-memory bundle."""
    for name, spec in SPECS.items():
        df = getattr(bundle, name)
        if df is not None:
            setattr(bundle, name, _normalise(df, spec))
    return bundle


def read_dataset(path: str | Path, spec: DatasetSpec) -> pd.DataFrame:
    return _normalise(pd.read_csv(path), spec)


def _find(data_dir: Path, filename: str) -> Path | None:
    for candidate in (data_dir / filename, data_dir / f"{filename}.gz"):
        if candidate.exists():
            return candidate
    return None


def load_bundle(data_dir: str | Path) -> DataBundle:
    """Load every dataset found in ``data_dir``; required ones must exist."""
    data_dir = Path(data_dir)
    frames: dict[str, pd.DataFrame | None] = {}
    for name, spec in SPECS.items():
        path = _find(data_dir, spec.filename)
        if path is None:
            if spec.required_dataset:
                raise FileNotFoundError(
                    f"Required dataset {spec.filename} not found in {data_dir}. "
                    f"See data/README.md for the schema. ({spec.description})"
                )
            frames[name] = None
            continue
        frames[name] = read_dataset(path, spec)
    manifest_path = data_dir / MANIFEST
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    return DataBundle(**frames, manifest=manifest)


def save_bundle(bundle: DataBundle, out_dir: str | Path, compress: bool = True) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in SPECS.items():
        df = getattr(bundle, name)
        if df is None:
            continue
        target = out_dir / (spec.filename + (".gz" if compress else ""))
        df.to_csv(target, index=False, date_format="%Y-%m-%d", float_format="%.10g")
    (out_dir / MANIFEST).write_text(json.dumps(bundle.manifest, indent=2, sort_keys=True, default=str))
    return out_dir
