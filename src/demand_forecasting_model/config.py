"""All settings of the run, fixed before any test score was seen."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    # Full weeks only: the data starts on a Tuesday (1 Dec 2009) and ends on a Friday (9 Dec 2011).
    first_week: str = "2009-12-07"
    last_week: str = "2011-11-28"
    n_products: int = 300
    min_active_weeks: int = 20
    horizon: int = 4  # weeks ahead
    n_test_origins: int = 12
    n_val_origins: int = 6
    season: int = 52  # weeks
    ma_window: int = 4  # weeks, moving-average baseline
    min_history: int = 13  # weeks of history an anchor needs before it is used for training
    coverage: float = 0.8
    seed: int = 0
    lgb_params: dict = field(default_factory=lambda: {
        "n_estimators": 400,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "verbose": -1,
    })

    @property
    def n_test_weeks(self) -> int:
        return self.n_test_origins + self.horizon - 1


CONFIG = Config()


def origins(T: int, cfg: Config = CONFIG) -> tuple[list[int], list[int]]:
    """Validation and test forecast origins as week indices.

    An origin o means: train on weeks < o, forecast weeks o .. o + horizon - 1.
    Validation targets all end before the first test week, so choosing a model per
    group on validation never looks at a test week.
    """
    first_test = T - cfg.n_test_weeks
    test = list(range(first_test, first_test + cfg.n_test_origins))
    last_val = first_test - cfg.horizon
    val = list(range(last_val - cfg.n_val_origins + 1, last_val + 1))
    return val, test
