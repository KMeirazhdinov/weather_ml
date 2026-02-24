from dataclasses import dataclass
from pathlib import Path
import yaml


@dataclass(frozen=True)
class Config:
    experiment_name: str
    run_name: str
    tracking_uri: str

    freq: str
    n_days: int
    target_col: str

    max_lag: int
    horizon: int

    model_type: str
    alpha: float

    train_frac: float


def load_config(path: str | Path) -> Config:
    path = Path(path)
    d = yaml.safe_load(path.read_text(encoding="utf-8"))

    return Config(
        experiment_name=d["experiment_name"],
        run_name=d["run_name"],
        tracking_uri=d["tracking"]["uri"],
        freq=d["data"]["freq"],
        n_days=int(d["data"]["n_days"]),
        target_col=d["data"]["target_col"],
        max_lag=int(d["features"]["max_lag"]),
        horizon=int(d["features"]["horizon"]),
        model_type=d["model"]["type"],
        alpha=float(d["model"]["alpha"]),
        train_frac=float(d["split"]["train_frac"]),
    )