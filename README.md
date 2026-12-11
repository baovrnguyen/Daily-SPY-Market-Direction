# Daily SPY Market Direction Prediction with Randomized Weighted Majority

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Online%20Learning-2563EB)
![Domain](https://img.shields.io/badge/Domain-Financial%20ML-0F766E)
![Project](https://img.shields.io/badge/Project-April%202026-64748B)

An online machine learning system that adaptively combines six market-direction predictors to forecast the daily movement of SPY, an ETF tracking the S&P 500. The project connects a provable regret guarantee with empirical evaluation on two years of historical financial data.

**Key result:** Across 484 evaluated trading days, the algorithm incurred 21.10 expected excess mistakes relative to the best fixed expert in hindsight — approximately **74.7% below the theoretical worst-case regret bound** of 83.29.

[Read the project report](docs/project_report.pdf) · [View backtesting results](#results)

## Table of Contents

- [About the Project](#about-the-project)
- [Methodology](#methodology)
- [Results](#results)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [License](#license)
- [Author](#author)
- [Acknowledgements and References](#acknowledgements-and-references)

## About the Project

Financial markets are sequential and nonstationary, making them a natural application for online learning. Instead of fitting a static model once, this project updates a probability distribution over a collection of simple predictors as new market observations become available.

Developed as a graduate Theory of Machine Learning course project at the University of Colorado Boulder in April 2026, this work investigates whether an adaptive learner can remain competitive with the best fixed predictor without knowing in advance which predictor will perform best.

### Objectives

- Formulate daily market direction prediction as an online binary classification problem.
- Apply randomized weighted majority with exponential weight updates to combine six directional predictors.
- Evaluate sequential prediction performance using cumulative expected mistakes and regret.
- Compare empirical backtesting results with theoretical performance guarantees.

### Built With

- **Python** — algorithm implementation and historical backtesting.
- **pandas** — time-series data handling and preprocessing.
- **yfinance** — historical SPY price retrieval from Yahoo Finance.

## Methodology

### Dataset

| Attribute | Description |
| --- | --- |
| Asset | SPDR S&P 500 ETF Trust (SPY) |
| Source | Yahoo Finance via `yfinance` |
| Historical data window | April 1, 2024 – April 1, 2026 |
| Frequency | Daily adjusted closing prices |
| Evaluated observations | 484 trading days |
| Target | +1 for a nonnegative daily return; −1 for a negative daily return |
| Loss function | Binary 0–1 classification loss |

### Expert Predictors

Each expert makes a prediction using only information available before the trading day being predicted.

| Expert | Prediction rule |
| --- | --- |
| 1-day momentum | Predict the same direction as the previous day's movement. |
| 1-day mean reversion | Predict the opposite direction of the previous day's movement. |
| 5-day momentum | Predict the direction of the sum of the previous five daily returns. |
| Always bullish | Always predict an upward/nonnegative movement. |
| Always bearish | Always predict a downward movement. |
| 5/20 moving-average crossover | Predict up when the trailing 5-day average price is at least the trailing 20-day average; otherwise, predict down. |

### Randomized Weighted Majority (RWM)

The learner starts with equal weights for all six experts and repeats the following process on each trading day:

1. Normalize the expert weights to obtain a probability distribution.
2. Sample an expert and use its directional prediction.
3. Observe the actual market-direction label and compute every expert's binary loss.
4. Record the learner's expected mistake probability under the current distribution.
5. Penalize incorrect experts using exponential weight updates before the next round.

The probability assigned to expert $i$ at round $t$ and its subsequent weight update are

$$
p_{t,i}=\frac{w_{t,i}}{\sum_{j=1}^{N} w_{t,j}},\qquad
w_{t+1,i}=w_{t,i}\exp(-\eta\ell_{t,i}).
$$

Here, $\ell_{t,i}\in\{0,1\}$ is the expert's mistake loss, and $\eta$ controls how strongly the learner penalizes incorrect predictions. The learner's expected loss is the weighted average of the experts' losses.

### Theoretical Guarantee

Regret measures the difference between the learner's cumulative expected mistakes and the cumulative mistakes of the best fixed expert in hindsight:

$$
R_T=\sum_{t=1}^{T}\sum_{i=1}^{N}p_{t,i}\ell_{t,i}
-\min_{i\in\{1,\ldots,N\}}\sum_{t=1}^{T}\ell_{t,i}.
$$

The project report derives the following upper bound for $0<\eta\leq 1$:

$$
R_T\leq\eta T+\frac{2\ln N}{\eta}.
$$

With $\eta=\min\{1,\sqrt{2\ln N/T}\}$, the regret is bounded above by $O(\sqrt{T\ln N})$. For a fixed expert pool, average regret tends to zero: the learner's average excess loss relative to the best fixed expert vanishes over time. This guarantee does not imply that the learner's absolute error rate tends to zero.

## Results

### Backtesting Performance

| Metric | Result |
| --- | ---: |
| Trading days evaluated | 484 |
| Number of experts | 6 |
| Learning rate | 0.0860 |
| Learner's cumulative expected mistakes | 225.10 |
| Best fixed expert | Always bullish |
| Best fixed expert's cumulative mistakes | 204 |
| Final expected regret | **21.10** |
| Theoretical worst-case regret bound | 83.29 |
| Observed regret below theoretical bound | **74.7%** |

The last percentage is calculated from the reported results as $(1-21.10/83.29)\times100\%$. It measures the gap to the upper bound, not an improvement in prediction accuracy over the best expert.

### Cumulative Mistakes and Expert Weights

![Original backtest plots showing cumulative mistakes and changing expert probabilities](assets/backtest_results.png)

*Figure 1. Cumulative prediction mistakes (left) and normalized expert weights (right), reproduced from the project report, page 6.*

The learner's cumulative expected loss remains close to that of the best fixed expert. Over time, the algorithm assigns increasing probability to the always-bullish predictor, the strongest fixed expert in this particular sample.

### SPY Price History and Cumulative Regret

![Original plots showing SPY adjusted closing prices and the learner's regret](assets/price_and_regret.png)

*Figure 2. Historical SPY adjusted closing prices (left) and expected regret (right), reproduced from the project report, page 12.*

Expected regret rises early in the experiment and later grows more slowly. The reported empirical regret is consistent with the theoretical upper bound, but this does not establish predictive superiority over the best fixed expert or profitable trading performance.

## Getting Started

### Dependencies

A Python 3 environment and internet access for retrieving historical data are required. The report confirms the use of `pandas` and `yfinance`; NumPy and Matplotlib are useful for numerical operations and reproducing the plots. Exact package versions and the original environment were not recorded in the report.

### Installation

The following is a suggested local setup. Replace `<repository-url>` and `<repository-directory>` with the actual GitHub repository URL and cloned folder name.

```bash
git clone <repository-url>
cd <repository-directory>
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pandas yfinance numpy matplotlib
```

On Windows PowerShell, activate the environment using `.\.venv\Scripts\Activate.ps1` instead.

## Usage

Run the project's original Python script or notebook using the following experiment configuration. The original implementation filename is not specified in the report, so the command below is an example to customize rather than a verified repository entry point.

```bash
python <backtest-script.py>
```

| Experiment setting | Value |
| --- | --- |
| Ticker | `SPY` |
| Start date | `2024-04-01` |
| End date | `2026-04-01` |
| Short and long moving-average windows | 5 and 20 trading days |
| Expert count | 6 |
| Learning rate | `min(1, sqrt(2 * log(N) / T))` |

For reproduction, construct lagged expert predictions, align them with the daily labels, and evaluate the learner sequentially. Calculate cumulative expected losses using the weights **before** each update, then compare with the best fixed expert's total mistakes. Generate the cumulative loss, weight evolution, price history, and regret plots.

The reported learner metric is an expected mistake count, not a single random simulation's realized mistake count. Historical data revisions, preprocessing choices, and package versions may affect reproduction.

## Limitations

- Binary classification loss ignores return magnitude, transaction costs, leverage, and other trading frictions.
- The theoretical benchmark is the best **fixed** expert, not an oracle that switches strategies as market regimes change.
- The empirical experiment covers one asset, six hand-designed predictors, and one historical window.
- Sequential updates can be sensitive to observation order, noisy signals, and data quality.

This repository documents an academic machine learning experiment, not a validated or production-ready trading system.

## Roadmap

- [x] Formulate market direction as an online classification problem.
- [x] Implement randomized weighted majority and evaluate six fixed experts.
- [x] Derive regret guarantees and compare them with historical backtesting results.
- [ ] Evaluate across multiple assets and longer market histories.
- [ ] Compare against switching-expert and adaptive-expert benchmarks.
- [ ] Expand the expert pool with learned predictors and macroeconomic signals.
- [ ] Evaluate return magnitude, transaction costs, and risk-adjusted performance.

## Contributing

Suggestions for improving the methodology, extending the evaluation, or making the experiments easier to reproduce are welcome through GitHub issues or pull requests, where enabled.

## License

No software license is specified in the supplied project report. Consult the repository's license, if present, for permissions and reuse terms.

## Author

**Bao Nguyen**  
Department of Applied Mathematics  
University of Colorado Boulder  
Graduate Theory of Machine Learning Project | April 2026

[Full project report](docs/project_report.pdf)

## Acknowledgements and References

- Shalev-Shwartz, S., & Ben-David, S. (2014). *Understanding Machine Learning: From Theory to Algorithms*. Cambridge University Press, Chapter 21.
- Mohri, M., Rostamizadeh, A., & Talwalkar, A. (2018). *Foundations of Machine Learning*. MIT Press, Chapter 8.
- Xi, Q. (2006). [COS 511: Foundations of Machine Learning, Lecture 14](https://www.cs.princeton.edu/courses/archive/spr06/cos511/scribe_notes/0330.pdf). Princeton University.
- [Yahoo Finance](https://finance.yahoo.com/) — historical financial data.
- [Catia Silva's README template](https://github.com/catiaspsilva/README-template) — documentation structure.
