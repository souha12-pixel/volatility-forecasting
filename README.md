# Volatility forecasting: classical models vs time series foundation models

Can a pretrained time series foundation model (Chronos) forecast daily volatility
better than classical models (GARCH, HAR)? This project compares them out of sample
on Bitcoin, with a walk-forward evaluation that only uses information available at
forecast time.

## Steps

1. Data and volatility - `01_data_and_volatility.ipynb`
2. Train/test split and naive baselines - `02_baselines.ipynb`
3. Classical models, HAR and GARCH - `03_har_garch.ipynb`
4. Chronos-2 foundation model, zero-shot - `04_chronos.ipynb`
5. Comparison and statistical tests (Diebold-Mariano, before/after Chronos-2 release, VaR backtest) - `05_comparison.ipynb`

## Setup

```
conda create -n vol-forecast python=3.12 -y
conda activate vol-forecast
pip install -r requirements.txt
```

Run the notebooks in order: each one saves its forecasts in `data/` for the next one.
Data is downloaded from Yahoo Finance with `yfinance`. Shared settings (test period) and
error metrics are in `utils.py`.
