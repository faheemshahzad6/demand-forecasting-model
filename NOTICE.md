# Third-party notices

This repository's own code is under the MIT licence (see `LICENSE`). It uses the following
third-party data and libraries through their public interfaces. None of their files are copied
into this repository.

## Dataset

| Dataset | Use here | Licence |
|---|---|---|
| [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) | All sales data | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode) |

Attribution: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D. Licensed under Creative Commons Attribution 4.0 International.

Changes made: we drop non-product lines and exact duplicates, net cancellations against sales,
aggregate to weekly units per product and keep 300 products. The data is downloaded by the user
and is not redistributed here. The results files contain aggregate scores, a few product codes
and one product's weekly sales and forecasts.

## Libraries

| Library | Licence |
|---|---|
| [LightGBM](https://github.com/microsoft/LightGBM) | MIT |
| [pandas](https://github.com/pandas-dev/pandas) | BSD-3-Clause |
| [NumPy](https://github.com/numpy/numpy) | BSD-3-Clause (with bundled parts under 0BSD, MIT, Zlib and CC0-1.0) |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | BSD-3-Clause |
| [SciPy](https://github.com/scipy/scipy) (installed with scikit-learn) | BSD-3-Clause |
| [openpyxl](https://foss.heptapod.net/openpyxl/openpyxl) | MIT |
| [PyArrow](https://github.com/apache/arrow) | Apache-2.0 |
| [pytest](https://github.com/pytest-dev/pytest) | MIT |
| [Ruff](https://github.com/astral-sh/ruff) | MIT |

Licences were read from each package's installed metadata and, for the dataset, from its UCI
page on 9 December 2026.
