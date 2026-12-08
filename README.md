Status: placeholder. Nothing here has been run yet.

# Demand forecasting model

Global gradient-boosted and neural forecasts of demand per product and location, compared against seasonal naive baselines in a rolling-origin backtest, with calibrated prediction intervals.

The public description of this build is at https://www.coreferent.com/work/demand-forecasting-model. This repository will hold the code, the scripts that produce every figure, and the results files. No figure will be published before a finished run of these scripts produces it.

## Design

- Data aligned per (product, location, period); out-of-stock periods marked and excluded or corrected (censored demand).
- Baselines first: seasonal naive (same period last year), naive, moving average (statsforecast).
- Global LightGBM via mlforecast with lags, rolling means, price, promotion and calendar features; neuralforecast models where many related series exist.
- Rolling-origin backtest: many forecast origins, fixed horizon; scored per product group.
- Intervals: quantile models or conformal intervals from backtest errors; coverage checked.
- Group-wise fallback: where a model does not beat the baseline, the baseline is used.

## Planned stages

- [ ] Load and aggregate Online Retail II to weekly product series
- [ ] Baselines and backtest harness
- [ ] LightGBM global model
- [ ] Neural model comparison
- [ ] Intervals and coverage check
- [ ] Report per product group

## Datasets

| Name | Licence | Link |
|---|---|---|
| Online Retail II (UCI) | CC BY 4.0 | https://archive.ics.uci.edu/dataset/502/online+retail+ii |

## Models

None.

## Libraries

| Name | Licence | Link |
|---|---|---|
| LightGBM | MIT | https://github.com/lightgbm-org/LightGBM |
| mlforecast | Apache-2.0 | https://github.com/Nixtla/mlforecast |
| statsforecast | Apache-2.0 | https://github.com/Nixtla/statsforecast |
| neuralforecast | Apache-2.0 | https://github.com/Nixtla/neuralforecast |

Licences were read on each repository, model card or dataset page on 8 December 2026. Check them again before any release, because they can change.

## Measurement plan

- Metric 1: MASE (mean absolute scaled error) per series, averaged per product group, over a rolling-origin backtest with a 4-week horizon.
- Metric 2: bias (mean signed error as a share of actuals).
- Metric 3: empirical coverage of the 80 percent interval (target 80 percent).
- Baseline: seasonal naive. Second baseline: naive (last value).
- Every run writes its settings, versions and scores to `results/`, and the figures on the public page are copied from those files only.

## Layout

- `src/demand_forecasting_model/`: the package.
- `scripts/`: one script per stage, runnable from the command line.
- `tests/`: unit tests for checks, graders and metrics.
- `results/`: results files from finished runs.

## Licence

MIT. See `LICENSE`. Datasets and models keep their own licences, listed above.
