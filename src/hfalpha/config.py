"""Configuration loading.

A single ``config.yaml`` at the repository root is the only source of truth for
sample period, instrument specs and evaluation splits, so that every script in
``scripts/`` reproduces the same study.
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Instrument:
    symbol: str
    tick_size: float
    fee_taker_bps: float
    fee_maker_bps: float


class Config:
    def __init__(self, raw: dict[str, Any], root: Path):
        self._raw = raw
        self.root = root

    # -- raw section access ------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self._raw[key]

    # -- convenience -------------------------------------------------------
    @property
    def symbols(self) -> list[str]:
        return list(self._raw["data"]["symbols"])

    @property
    def bucket_ms(self) -> int:
        return int(self._raw["grid"]["bucket_ms"])

    @property
    def horizons_ms(self) -> list[int]:
        return list(self._raw["labels"]["horizons_ms"])

    def path(self, key: str) -> Path:
        """Resolve a directory key from the ``data`` section against the repo root."""
        p = self.root / self._raw["data"][key]
        p.mkdir(parents=True, exist_ok=True)
        return p

    def instrument(self, symbol: str) -> Instrument:
        spec = self._raw["instrument"][symbol]
        return Instrument(symbol=symbol, **spec)

    def dates(self) -> list[dt.date]:
        start = dt.date.fromisoformat(str(self._raw["data"]["start"]))
        end = dt.date.fromisoformat(str(self._raw["data"]["end"]))
        n = (end - start).days + 1
        return [start + dt.timedelta(days=i) for i in range(n)]

    def split_of(self, day: dt.date) -> str:
        """Return ``train`` / ``valid`` / ``test`` for a calendar day.

        The scaler and rule ranking use the training interval.
        """
        train_end = dt.date.fromisoformat(str(self._raw["evaluation"]["train_end"]))
        valid_end = dt.date.fromisoformat(str(self._raw["evaluation"]["valid_end"]))
        if day <= train_end:
            return "train"
        if day <= valid_end:
            return "valid"
        return "test"


@lru_cache(maxsize=1)
def load_config(path: str | Path | None = None) -> Config:
    cfg_path = Path(path or os.environ.get("HFALPHA_CONFIG") or REPO_ROOT / "config.yaml")
    with open(cfg_path) as fh:
        raw = yaml.safe_load(fh)
    if raw["grid"]["bucket_ms"] != 100:
        raise ValueError("the factor lookbacks currently require a 100 ms grid")
    config = Config(raw, cfg_path.resolve().parent)
    ev = config["evaluation"]
    if (ev["block_ms"] % config.bucket_ms or 86_400_000 % ev["block_ms"]
            or ev["block_ms"] <= max(config.horizons_ms)):
        raise ValueError("block length must fit the grid and divide the UTC day")
    if {config.split_of(day) for day in config.dates()} != {"train", "valid", "test"}:
        raise ValueError("train, valid and test must be nonempty chronological intervals")
    return config
