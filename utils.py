import numpy as np
import pandas as pd

TEST_START = "2023-01-01"


def load_data(path="data/btc_daily.csv"):
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    # a few days can have High == Low (bad data): their volatility is 0, we drop them
    return df[df["vol"] > 0]


def mse(vol_true, vol_pred):
    """Mean squared error on variance."""
    return np.mean((vol_true**2 - vol_pred**2) ** 2)


def qlike(vol_true, vol_pred):
    """QLIKE loss on variance. Under-prediction is penalized more than over-prediction."""
    ratio = vol_true**2 / vol_pred**2
    return np.mean(ratio - np.log(ratio) - 1)
