"""Min-max scaling fitted on the training rows only (spec PP1, PP2, AC5, MO1).

    scaler = MinMaxScaler.fit(y[:split.train_end])    # the fold's training rows (PP1)
    x = scaler.transform(y)                           # later rows: applied unchanged
    y_hat = scaler.inverse(x_hat)                     # back to degrees C before scoring
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MinMaxScaler:
    """Maps the training rows' [min, max] to [0, 1] (PP1). Later rows may fall outside [0, 1]."""
    data_min: float
    data_max: float

    @classmethod
    def fit(cls, train_values: np.ndarray) -> MinMaxScaler:
        """spec PP1: fit on the training rows only."""
        values = np.asarray(train_values, dtype="float64")
        if values.size == 0 or np.isnan(values).any():
            raise ValueError("The training rows are empty or contain missing values (DA4).")
        low, high = float(values.min()), float(values.max())
        if high <= low:
            raise ValueError("The training rows are constant; min-max scaling is undefined.")
        return cls(low, high)

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype="float64") - self.data_min) / (self.data_max - self.data_min)

    def inverse(self, scaled: np.ndarray) -> np.ndarray:
        return np.asarray(scaled, dtype="float64") * (self.data_max - self.data_min) + self.data_min

    def check_fitted_on(self, train_values: np.ndarray) -> None:
        """spec AC5: the scaler's min and max equal those of the training rows."""
        values = np.asarray(train_values, dtype="float64")
        if (self.data_min, self.data_max) != (float(values.min()), float(values.max())):
            raise AssertionError(
                f"Scaler [{self.data_min}, {self.data_max}] does not match the training rows "
                f"[{values.min()}, {values.max()}] (AC5, PP1).")

    def save(self, path: str | os.PathLike) -> None:
        """spec MO1: saved next to the final model."""
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | os.PathLike) -> MinMaxScaler:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
