# Volatility forecasting: classical models vs time series foundation models

Can a pretrained time series foundation model (Chronos-2) forecast daily volatility
better than classical models (GARCH, HAR)? This project compares them out of sample
on Bitcoin, with a walk-forward evaluation that only uses information available at
forecast time.

## Steps

1. Data and volatility - `01_data_and_volatility.ipynb`
2. Train/test split and naive baselines - `02_baselines.ipynb`
3. Classical models, HAR and GARCH - `03_har_garch.ipynb`
4. Chronos-2 foundation model, zero-shot - `04_chronos.ipynb`
5. Comparison and statistical tests (Diebold-Mariano, before/after Chronos-2 release, VaR backtest) - `05_comparison.ipynb`

## Setup of the test

- Daily Bitcoin prices from Yahoo Finance, 2018-01-01 to 2026-11-30.
- Target: daily volatility estimated from the high-low range (Parkinson estimator).
- Training period: 2018-2022. Test period: 2023-01-01 to 2026-11-30 (1430 days).
- HAR and GARCH are re-estimated every 30 days on past data only. Chronos-2 is used zero-shot
  (no training on Bitcoin), with the previous 1024 days as context.
- Metrics are computed on variance: MSE and QLIKE (QLIKE penalizes under-prediction more).

## Results

| Model | MSE | QLIKE | QLIKE / HAR |
|---|---|---|---|
| Persistence (tomorrow = today) | 117.352 | 1.450 | 2.364 |
| 20-day average | 85.617 | 0.818 | 1.334 |
| HAR | 74.818 | 0.613 | 1.000 |
| GARCH(1,1), Student-t | 84.260 | 0.651 | 1.062 |
| GARCH, rescaled | 81.253 | 0.635 | 1.035 |
| Chronos-2 (expected variance) | 72.109 | 0.529 | 0.863 |
| Chronos-2 (median) | 78.698 | 0.764 | 1.245 |

1. Chronos-2 has the lowest error, without any training on Bitcoin data. The difference with HAR
   is significant (Diebold-Mariano test: p = 0.001 for QLIKE, p = 0.02 for MSE).
2. The way the forecast is built from the quantiles matters. The median under-predicts volatility
   and is significantly worse than HAR on QLIKE (p = 0.03). The expected variance (mean of the
   squared quantiles) fixes this.
3. The advantage of Chronos-2 comes from the period before its release (20 October 2025).
   Before: QLIKE 0.538 vs 0.649 for HAR (p < 0.001). After, on 407 days the model cannot have seen
   during pre-training: 0.508 vs 0.524, not significant (p = 0.83). This can be data contamination or
   a change of market regime, and 407 days are not enough to separate the two.
4. The 10%-90% interval of Chronos-2 contains the true volatility on 79% of days (target: 80%).
5. Value-at-Risk backtest (normal VaR, Kupiec test). At 95%, HAR and Chronos-2 pass, GARCH is rejected
   because it over-predicts volatility (too few violations). At 99%, HAR is rejected (2.0% of violations
   instead of 1%), GARCH and Chronos-2 pass.

**Conclusion:** zero-shot Chronos-2 is at least as good as the best classical model, but the evidence
that it is better comes from a period it may have seen during pre-training.

### Limitations

- One asset (Bitcoin) and daily data only.
- Only 407 test days after the Chronos-2 release.
- The Parkinson estimator is a noisy measure of the true volatility.
- The VaR assumes normally distributed returns.
- HAR is fitted on volatility; versions on variance or log-volatility could do better.

### Next steps

- Fine-tune Chronos-2 with LoRA on the training period and check the period after its release.
- Add other assets (equity indices, rates, commodities).
- Test with short histories, where classical models are hard to estimate.

## How to run

```
conda create -n vol-forecast python=3.12 -y
conda activate vol-forecast
pip install -r requirements.txt
```

Run the notebooks in order: each one saves its forecasts in `data/` for the next one.
Data is downloaded from Yahoo Finance with `yfinance`. Shared settings (test period) and
error metrics are in `utils.py`.
