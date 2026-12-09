# Demand forecasting model

Built and measured by [Coreferent](https://www.coreferent.com): how a global LightGBM forecast compares with simple baselines on 14,400 weekly forecasts. Write-up: [coreferent.com/work/demand-forecasting-model](https://www.coreferent.com/work/demand-forecasting-model). Every result we have measured: [coreferent.com/results](https://www.coreferent.com/results).

This repository forecasts weekly demand for the 300 best-selling products of a UK online
wholesaler, four weeks ahead, with one gradient-boosted model (LightGBM) trained across all
products at once. Every forecast comes with an 80% range, and the model is scored in a
rolling-origin backtest against three simple baselines measured in exactly the same way: last
week's sales, the same week last year, and the average of the last four weeks. The data is the
public Online Retail II dataset from the UCI Machine Learning Repository.

<!-- HEADLINE -->
On 300 products and 12 weekly forecast origins (14,400 forecasts, test weeks 2011-08-22 to 2011-11-28), the global LightGBM model has a mean MASE of 0.999 against 1.625 for the seasonal naive baseline (difference -0.626, 95% bootstrap interval -0.743 to -0.526) and 1.105 for a 4-week moving average, the strongest baseline on validation (difference -0.106, 95% bootstrap interval -0.140 to -0.074). WAPE is 55.5% for the model, 92.4% for seasonal naive and 60.4% for the moving average. Its 80% ranges, after conformal calibration, contained the real weekly demand 80.8% of the time.
<!-- /HEADLINE -->

Everything ran on one laptop CPU, and every number below is read from the files in `results/`
by `scripts/make_tables.py`.

## Results

MASE (mean absolute scaled error) is each product's average forecast error divided by how much
that product's sales usually move from one week to the next, so a MASE below 1 means the
forecast is closer than that typical weekly move and products of different size can be
averaged. WAPE is the total absolute error over all forecasts divided by total demand, so it is
dominated by the large products. Bias is total forecast minus total demand, as a share of
demand: a negative bias means the forecasts were too low overall.

All 300 products, 12 forecast origins, 4 weeks ahead each:

<!-- MAIN -->
| Model | Mean MASE | Median MASE | WAPE | Bias |
|---|---|---|---|---|
| Naive (last week) | 1.293 | 0.944 | 71.3% | -9.2% |
| Seasonal naive (same week last year) | 1.625 | 1.263 | 92.4% | 31.1% |
| Moving average (last 4 weeks) | 1.105 | 0.779 | 60.4% | -11.5% |
| LightGBM, squared loss | 1.193 | 0.892 | 63.2% | 3.2% |
| LightGBM, Huber loss (ours, picked on validation) | 0.999 | 0.772 | 55.5% | -9.1% |
| Per-class pick (chosen on validation) | 0.999 | 0.772 | 55.5% | -9.1% |
<!-- /MAIN -->

By demand class. Each product is put in one class from its sales before the first validation
week: smooth (sells almost every week, steady quantities), erratic (sells almost every week,
quantities jump), intermittent (many weeks without a sale, steady quantities) and lumpy (many
weeks without a sale, quantities jump). The model columns are mean MASE; the last two columns
count products one by one.

<!-- CLASS -->
| Group | Products | Naive | Seasonal naive | Moving average | Ours | Best on test | Products where ours beats seasonal naive | Products where ours beats the best baseline of the group |
|---|---|---|---|---|---|---|---|---|
| smooth | 51 | 1.075 | 1.279 | 0.913 | 0.884 | LightGBM, Huber loss | 86.3% | 54.9% |
| erratic | 173 | 1.043 | 1.274 | 0.904 | 0.800 | LightGBM, Huber loss | 88.4% | 57.8% |
| intermittent | 16 | 2.343 | 2.287 | 1.880 | 1.655 | LightGBM, Huber loss | 75.0% | 50.0% |
| lumpy | 60 | 1.918 | 2.757 | 1.641 | 1.496 | LightGBM, Huber loss | 88.3% | 56.7% |
<!-- /CLASS -->

By sales volume (rank by revenue before the first validation week):

<!-- TIER -->
| Group | Products | Naive | Seasonal naive | Moving average | Ours | Best on test | Products where ours beats seasonal naive | Products where ours beats the best baseline of the group |
|---|---|---|---|---|---|---|---|---|
| top 1-100 | 100 | 1.182 | 1.360 | 1.032 | 0.929 | LightGBM, Huber loss | 84.0% | 62.0% |
| 101-200 | 100 | 1.390 | 1.727 | 1.185 | 1.067 | LightGBM, Huber loss | 85.0% | 58.0% |
| 201-300 | 100 | 1.307 | 1.789 | 1.098 | 1.001 | LightGBM, Huber loss | 93.0% | 50.0% |
<!-- /TIER -->

By how far ahead the forecast is (mean MASE):

<!-- HORIZON -->
| Weeks ahead | Seasonal naive | Moving average | Ours |
|---|---|---|---|
| 1 | 1.541 | 1.050 | 0.938 |
| 2 | 1.585 | 1.088 | 0.966 |
| 3 | 1.646 | 1.135 | 1.043 |
| 4 | 1.730 | 1.148 | 1.051 |
<!-- /HORIZON -->

The 80% ranges, scored on the same test forecasts. Width is the average range width divided by
average weekly demand, so 1.0 would mean a range as wide as a typical week's sales.

<!-- INTERVALS -->
| Interval | Target coverage | Measured coverage | Mean width / mean demand | Coverage, smooth | Coverage, erratic | Coverage, intermittent | Coverage, lumpy |
|---|---|---|---|---|---|---|---|
| Quantile LightGBM (10th to 90th percentile) | 80.0% | 80.0% | 1.72 | 80.8% | 78.7% | 84.9% | 81.7% |
| Same, after conformal calibration | 80.0% | 80.8% | 1.74 | 81.9% | 79.6% | 85.7% | 82.1% |
<!-- /INTERVALS -->

What the validation origins (six earlier origins, no test week in them) chose. These scores
decided which LightGBM loss is reported as "ours" and which model each demand class would fall
back to; none of them was looked at again after the test run.

<!-- VALIDATION -->
| Model | Mean MASE on validation |
|---|---|
| Naive (last week) | 0.899 |
| Seasonal naive (same week last year) | 1.213 |
| Moving average (last 4 weeks) | 0.762 |
| LightGBM, squared loss | 0.812 |
| LightGBM, Huber loss | 0.695 |

Picked per demand class on validation: smooth: LightGBM, Huber loss, erratic: LightGBM, Huber loss, intermittent: LightGBM, Huber loss, lumpy: LightGBM, Huber loss.
<!-- /VALIDATION -->

One forecast from the test run, for the largest product (REGENCY CAKESTAND 3 TIER):

<!-- EXAMPLE -->
Product 22423, forecast made at the start of the week of 2011-11-07:

| Week starting | Weeks ahead | Forecast (units) | 80% range (units) | Actual (units) |
|---|---|---|---|---|
| 2011-11-07 | 1 | 219 | 96 to 435 | 162 |
| 2011-11-14 | 2 | 217 | 97 to 440 | 231 |
| 2011-11-21 | 3 | 210 | 96 to 403 | 247 |
| 2011-11-28 | 4 | 231 | 96 to 443 | 222 |
<!-- /EXAMPLE -->

**Where the baseline wins.** On the average per class and per volume tier the model is ahead in
every group, and the per-class fallback chosen on validation never switched to a baseline. One
product at a time the picture is closer: in every group the best baseline of that group was
better than the model for between about two fifths and one half of the products (the
last column of the class and volume tables). The gain is real on average, but a business that
wanted a model only where it helps would make the fallback choice per product or per smaller
group, on a longer validation window than the six origins used here. The seasonal naive
baseline did badly throughout because demand for many of these products in autumn 2011 was
lower than in autumn 2010 (its bias is strongly positive), and two years of history give it
only one earlier season to copy.

**The model forecasts low.** With the Huber loss the model is pulled towards typical weeks and
away from the occasional very large wholesale order, so its total forecast is below total
demand (bias above). The squared-loss variant has almost no bias but larger errors. Which one
fits depends on the cost of running out against the cost of holding stock.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/) and about 2 GB of free memory (the data step peaked at 1.2 GB, the backtest at 0.4 GB). The dataset is a
45 MB download from the UCI Machine Learning Repository. The times are from an Apple M3 Max
CPU while other jobs were running on the same machine, so read them as rough.

```bash
uv sync

# 1. Download the data (about 45 MB)
mkdir -p data/raw
curl -L -o data/raw/online_retail_ii.zip "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
unzip -o data/raw/online_retail_ii.zip -d data/raw

# 2. Clean the invoice lines, build the weekly panel, pick the 300 products (about 25 seconds)
uv run python scripts/prepare_data.py

# 3. Baseline forecasts at every origin (under 1 second)
uv run python scripts/run_baselines.py

# 4. LightGBM backtest: 18 origins, retrained at each, with the interval models (about 2 minutes)
uv run python scripts/run_lightgbm.py --n-jobs 4

# 5. Scores per model, per group, per horizon, and interval coverage (a few seconds)
uv run python scripts/evaluate.py

# 6. Rewrite the tables in this README from results/*.json
uv run python scripts/make_tables.py

# Tests and lint
uv run pytest
uv run ruff check
```

We ran step 4 twice: every number in the tables above came out the same, while the raw
`results/metrics.json` differed in far decimal places, because LightGBM's multi-threaded sums are
not bit-for-bit repeatable.

`scripts/run_lightgbm.py --smoke` and `scripts/evaluate.py --smoke` run the whole pipeline on
one origin with 20 trees in a few seconds, without touching `results/`. The forecasts
themselves are written to `results/runs/`, which is not committed; steps 3 and 4 regenerate
them.

## How it works

**From invoices to weekly demand.** The dataset has about 1.07 million invoice lines from
December 2009 to December 2011. We keep lines whose stock code is a product (five digits,
sometimes with a letter), drop postage, fees and manual adjustments, drop exact duplicate lines,
and keep cancellations, which are lines with a negative quantity. Weekly demand for a product
is units sold minus units cancelled in that week, floored at zero. Netting cancellations
matters here: an order of 74,215 units in January 2011 was cancelled 16 minutes later, and
counting it as demand would put a spike in the history that never happened. Weeks run Monday
to Sunday, and only full weeks are kept: 104 weeks from 7 December 2009 to the week of 28
November 2011.

**Which products.** The 300 products with the most revenue before the first validation week
(20 June 2011), among those that sold in at least 20 of those weeks. Choosing them on early
weeks only means the selection does not know which products did well in the test period. They
account for about half of all revenue in the data.

**The backtest.** A forecast origin is a week at which we pretend to stand: the model is
trained on every week before it and forecasts that week and the three after. There are 12 test
origins, one per week from 22 August to 7 November 2011, so the test covers the last 15 weeks
of the data and every product gets 48 test forecasts (12 origins times 4 weeks ahead), 14,400 in
total. Before them come 6 validation origins whose four forecast weeks all end before the first
test week. The validation scores are the only scores used to make choices. The model is
retrained from scratch at every origin.

**One model for all products, one row per week ahead.** LightGBM sees one row per product,
target week and number of weeks ahead (1 to 4). Every input is read from weeks up to the last
known week: the last four weeks' sales, averages over 4, 8 and 13 weeks, the spread over 8
weeks, how many of the last 13 weeks had no sale, weeks since the last sale, the product's last
price, and last year's sales in the target week and around it. The calendar of the target week
(week of the year, month) is known in advance and is used too. All sales inputs and the target
are divided by the product's mean over the last 13 weeks, so a product selling 20 a week and
one selling 2,000 a week look alike to the model, and the forecast is multiplied back.
Forecasting each horizon directly avoids feeding the model's own forecasts back in as inputs.

**Two losses, chosen on validation.** We trained the point model with squared loss and with
Huber loss (squared for small errors, linear for large ones, which limits the pull of one huge
order). Huber had the lower validation MASE, so it is the model called "ours". Both are shown on
test. The other settings (400 trees, learning rate 0.03, 31 leaves, at least 50 rows per leaf,
80% row and column sampling, seed 0) were set once before any score was seen and not tuned.

**Ranges, then a conformal check.** Two more LightGBM models are trained with the quantile loss
at the 10th and 90th percentile, which gives an 80% range directly. Quantile models are often
too narrow or too wide, so at each test origin we also apply conformalized quantile regression:
the same two models are refit on data that ends four weeks before the origin, their ranges are
scored on those four weeks (4,800 forecasts), and the range at the origin is widened or narrowed
by the amount that would have made 80% of those calibration points fall inside. Range ends are
rounded outwards to whole units, because demand is a count. Here the raw quantile ranges were
already close to 80% and the conformal step changed them only a little.

**Groups for the report.** The demand classes use the usual cut-offs of Syntetos and Boylan:
average interval between weeks with a sale of 1.32 weeks, and a squared coefficient of variation
of the non-zero quantities of 0.49. The volume tiers are the revenue ranks 1 to 100, 101 to 200
and 201 to 300.

**What was scaled down.** The public description of this build is a larger system. This
repository is a reference build at laptop scale, and these parts were left out or reduced:

- No locations. The data has a country per invoice, but about 86% of revenue is in the United
  Kingdom, so we forecast per product only.
- No out-of-stock correction. The data has no stock records, so a week with no sale cannot be
  told apart from a week the product was unavailable, and censored demand is not handled.
- No promotions or holidays file. The data has neither; the calendar features and last year's
  sales stand in for seasonality, and price is the product's last price.
- No neural forecasting models. With 300 series and 104 weeks there is little for them to learn
  that the global LightGBM model cannot, and they did not fit the time budget.
- Weekly, not daily, and 2 years of history instead of 3, which is what the dataset has.
- We wrote the baselines, features and backtest directly with pandas, NumPy and LightGBM instead
  of using the Nixtla libraries named in the plan, so every step is visible in a few small files.

## What this does not show

- One dataset, one retailer, one period. The test covers August to November 2011, the run-up to
  Christmas for a gift wholesaler. Results in a quiet season or for another business can differ.
- Wholesale demand. Many customers are shops buying in bulk, so single orders swing weekly
  sales much more than in a store selling to consumers.
- One model setting and one seed. We did not search over model settings, and we did not repeat
  the run with other seeds. The 95% interval in the headline comes from resampling products, not
  from repeated training.
- Only the top 300 products, chosen on early sales. Slow sellers and new products, where simple
  methods often win, are not in the test.
- The intervals are checked on average. Coverage near 80% overall does not mean each product's
  range is right; it varies by class (see the interval table).
- The per-class fallback was chosen on six validation origins. It picked the model for every
  class, so this run does not test what happens when the fallback is used.
- Timing is not a result here. The run shared the machine with other jobs, so the times in "Run
  it yourself" are rough and no speed claim is made.

## Built on

| Item | Use here | Licence | Link |
|---|---|---|---|
| Online Retail II, by Daqing Chen, UCI Machine Learning Repository (DOI 10.24432/C5CG6D) | All data | CC BY 4.0 | https://archive.ics.uci.edu/dataset/502/online+retail+ii |
| LightGBM | Point and quantile models | MIT | https://github.com/microsoft/LightGBM |
| pandas | Data handling | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| NumPy | Features and metrics | BSD-3-Clause | https://github.com/numpy/numpy |
| scikit-learn | Needed by LightGBM's scikit-learn interface | BSD-3-Clause | https://github.com/scikit-learn/scikit-learn |
| openpyxl | Reading the Excel file | MIT | https://foss.heptapod.net/openpyxl/openpyxl |
| PyArrow | Parquet files | Apache-2.0 | https://github.com/apache/arrow |
| pytest | Tests | MIT | https://github.com/pytest-dev/pytest |
| Ruff | Lint | MIT | https://github.com/astral-sh/ruff |

The dataset licence was read on its UCI page on 9 December 2026. Full notices are in
`NOTICE.md`.

## Licence

MIT for the code in this repository, see `LICENSE`. The dataset keeps its own licence (CC BY
4.0) and is not included here.

Built by Coreferent, https://www.coreferent.com. Questions: hello@coreferent.com
