"""Automated external data connectors for Kaggle REST API and OGD India (data.gov.in)."""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests


def download_kaggle_dataset(
    dataset_slug: str,
    target_dir: Path,
    username: str | None = None,
    api_key: str | None = None,
    timeout: int = 30,
) -> list[Path]:
    """Download and unzip a Kaggle dataset via Kaggle REST API v1.

    Requires `KAGGLE_USERNAME` and `KAGGLE_KEY` either passed explicitly or set
    in environment variables. Returns extracted CSV paths.
    """
    user = (username or os.getenv("KAGGLE_USERNAME", "")).strip()
    key = (api_key or os.getenv("KAGGLE_KEY", "")).strip()
    if not user or not key:
        raise ValueError(
            "Kaggle credentials missing. Set KAGGLE_USERNAME and KAGGLE_KEY or pass them in the connector form."
        )
    if "/" not in dataset_slug:
        raise ValueError("dataset_slug must be formatted as '<owner>/<dataset-name>'.")

    owner, slug = dataset_slug.strip().split("/", 1)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{slug}"
    resp = requests.get(url, auth=(user, key), timeout=timeout)
    resp.raise_for_status()

    target_dir.mkdir(parents=True, exist_ok=True)
    extracted_csvs: list[Path] = []
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        for member in zf.namelist():
            if member.lower().endswith(".csv"):
                safe_name = Path(member).name
                dest = target_dir / f"kaggle_{safe_name}"
                dest.write_bytes(zf.read(member))
                extracted_csvs.append(dest)

    if not extracted_csvs:
        raise ValueError(f"No CSV files found inside Kaggle archive for {dataset_slug}.")
    return extracted_csvs


def fetch_ogd_india_resource(
    resource_id: str,
    api_key: str | None = None,
    limit: int = 500,
    timeout: int = 25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch records from Open Government Data (data.gov.in) REST API."""
    key = (api_key or os.getenv("DATA_GOV_IN_API_KEY", "")).strip()
    if not key:
        raise ValueError(
            "OGD India API key missing. Provide DATA_GOV_IN_API_KEY from data.gov.in."
        )
    rid = resource_id.strip()
    if not rid:
        raise ValueError("resource_id must not be empty.")

    url = f"https://api.data.gov.in/resource/{rid}"
    resp = requests.get(
        url,
        params={"api-key": key, "format": "json", "limit": int(limit)},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    records = payload.get("records", [])
    df = pd.DataFrame(records)
    meta = {
        "title": payload.get("title", "OGD Resource"),
        "total": int(payload.get("total", len(records))),
        "count": len(records),
    }
    return df, meta
