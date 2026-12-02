"""Provenance, snapshots, data-quality gates and their tests (Stage 1).

Run the tests with:  PYTHONPATH=src pytest src/pairs/data/provenance.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

VALID_TIERS = {"primary_source", "research_only"}


class DataQualityError(RuntimeError):
    """Raised when a data-quality gate fails. Blocks the pipeline."""


def compute_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def current_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return "unknown"


def build_provenance_tag(
    source_name: str,
    tier: str,
    sha256_hash: str,
    survivorship_bias: bool,
    point_in_time_enforced: bool,
    license_status: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if tier not in VALID_TIERS:
        raise ValueError(f"tier must be one of {sorted(VALID_TIERS)}")
    return {
        "source_name": source_name,
        "tier": tier,
        "sha256": sha256_hash,
        "survivorship_bias": survivorship_bias,
        "point_in_time_enforced": point_in_time_enforced,
        "license_status": license_status,
        "code_commit": current_commit(),
        "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
        "extra": extra or {},
    }


def validate_prices(
    prices: pd.DataFrame | pd.Series,
    name: str = "prices",
    max_nan_frac: float = 0.05,
    max_daily_move: float = 0.5,
    max_stale_bdays: int = 3,
    as_of: pd.Timestamp | None = None,
) -> list[str]:
    """Return a list of issues. An empty list means the data passed."""
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name)
    if prices is None or prices.empty:
        return [f"{name}: empty"]

    issues: list[str] = []
    idx = prices.index

    if not isinstance(idx, pd.DatetimeIndex):
        return [f"{name}: index is not a DatetimeIndex"]
    if idx.has_duplicates:
        issues.append(f"{name}: {int(idx.duplicated().sum())} duplicate dates")
    if not idx.is_monotonic_increasing:
        issues.append(f"{name}: index not sorted ascending")

    nan_frac = prices.isna().mean()
    bad_nan = nan_frac[nan_frac > max_nan_frac]
    if not bad_nan.empty:
        issues.append(
            f"{name}: {len(bad_nan)} columns exceed {max_nan_frac:.0%} missing "
            f"(e.g. {list(bad_nan.index[:5])})"
        )

    nonpos = (prices <= 0).any()
    if nonpos.any():
        issues.append(f"{name}: non-positive prices in {list(nonpos[nonpos].index[:5])}")

    moves = prices.pct_change(fill_method=None).abs() > max_daily_move
    jumpy = moves.any()
    if jumpy.any():
        issues.append(
            f"{name}: daily moves above {max_daily_move:.0%} in "
            f"{list(jumpy[jumpy].index[:5])} (check split adjustment)"
        )

    now = as_of if as_of is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    last = idx.max().normalize()
    lag = len(pd.bdate_range(last, now.normalize())) - 1
    if lag > max_stale_bdays:
        issues.append(f"{name}: latest date {last.date()} is {lag} business days old")

    return issues


def enforce_quality_gate(issues: list[str]) -> None:
    if issues:
        raise DataQualityError("Data-quality gate failed:\n- " + "\n- ".join(issues))


def save_snapshot(
    out_dir: Path,
    stem: str,
    raw_bytes: bytes,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Write raw bytes plus provenance. The hash is computed here, not trusted."""
    digest = compute_sha256(raw_bytes)
    provenance = {**provenance, "sha256": digest}
    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"{stem}_{digest[:12]}"
    data_path = out_dir / f"{base}.bin"
    meta_path = out_dir / f"{base}.provenance.json"
    data_path.write_bytes(raw_bytes)
    meta_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return {"data_path": str(data_path), "meta_path": str(meta_path), "sha256": digest}


# ----------------------------------------------------------------------------
# Tests (collected by pytest when this file is passed to it explicitly)
# ----------------------------------------------------------------------------
_NOW = pd.Timestamp("2026-12-02")


def _good_frame() -> pd.DataFrame:
    idx = pd.bdate_range("2026-11-02", "2026-12-01")
    return pd.DataFrame({"AAA": 100.0, "BBB": 50.0}, index=idx)


def test_clean_data_passes():
    assert validate_prices(_good_frame(), as_of=_NOW) == []


def test_split_jump_is_flagged():
    df = _good_frame()
    df.iloc[10, 0] = 20.0
    assert any("split" in i for i in validate_prices(df, as_of=_NOW))


def test_duplicates_and_stale_are_flagged():
    df = _good_frame()
    df = pd.concat([df, df.iloc[[0]]]).sort_index()
    issues = validate_prices(df, as_of=pd.Timestamp("2026-12-20"))
    assert any("duplicate" in i for i in issues)
    assert any("business days old" in i for i in issues)


def test_gate_blocks():
    import pytest

    with pytest.raises(DataQualityError):
        enforce_quality_gate(["bad"])


def test_snapshot_hash_is_computed(tmp_path):
    info = save_snapshot(tmp_path, "x", b"abc", {"source_name": "t"})
    assert info["sha256"] == compute_sha256(b"abc")
