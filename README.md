<picture>
  <source media="(max-width: 640px)" srcset="assets/mobile.svg">
  <img src="assets/cover.svg" width="100%" alt="Full TEP encodes 12 quarters of fundamentals, 12 quarters of market data and 504 trading days of prices separately. Max pooling combines the histories for six forecasts at 3, 6, 9, 12, 24 and 36 months.">
</picture>

# One firm, six forecast horizons

When a firm publishes its accounts, the [Transformer Encoder for Panel Data (TEP)](korangi/models.py) estimates how likely a firm is to default within **3, 6, 9, 12, 24 and 36 months**. The same firm can look safe over the next quarter and risky over the next three years.

We replicate experiments from [Korangi, Mues & Bravo](https://doi.org/10.1016/j.ejor.2022.10.032) and test two questions. Which model catches more defaults when analysts can review only 5% of US observations? How well do US-trained models rank Canadian firms without local fitting?

[Results](docs/results.md) · [Methods](docs/methods.md) · [Experiment map](docs/experiments.md) · [Data access](docs/data.md) · [Quickstart](#quickstart) · [MIT license](LICENSE)

## How the model works

1. **Encode each history separately.** One transformer reads accounting ratios, another reads firm and macroeconomic indicators, and a third reads daily prices. Each produces 72 values per time step.
2. **Combine the histories.** The [full model](korangi/models.py#L696-L715) stacks the three sequences into 528 time steps (12 + 12 + 504). It keeps the maximum of each feature across all steps, leaving one vector of 72 values.
3. **Estimate risk at each horizon.** A linear layer and six sigmoids turn that vector into six scores. If default occurs ten months after the report, the [training targets](docs/methods.md#replication-target) are **0, 0, 0, 1, 1, 1**. The model can assign a lower score to a longer horizon because it does not enforce monotonicity.

The input traces above are illustrative. The chart below shows how well full TEP ranked US observations in [2011–2020](docs/results.md#paper-comparison). **ROC-AUC peaked at 0.9144 at six months** and fell to 0.8182 at three years.

<picture>
  <source media="(max-width: 640px)" srcset="assets/horizons-mobile.svg">
  <img src="assets/horizons.svg" width="100%" alt="Full TEP, US temporal test. ROC-AUC at 3, 6, 9, 12, 24 and 36 months was 0.8985, 0.9144, 0.8835, 0.8909, 0.8513 and 0.8182.">
</picture>

## Which firms should an analyst review first?

At 12 months, market-only TEP ranked observations best overall by ROC-AUC. But when both models could flag just the top 5%, **full TEP caught 18 more positive observations**.

[Run 07](korangi/temporal.py) ranked 49,469 US firm-quarter observations from 2011–2020. Of these, 1,464 preceded default within 12 months. Each model selected 2,473 rows.

| US model | ROC-AUC | Hits | Precision | Recall |
|---|---:|---:|---:|---:|
| Market TEP | **0.8988** | 757 | 30.61% | 51.71% |
| Full TEP | 0.8909 | **775** | **31.34%** | **52.94%** |

The lists shared 688 positive rows. Switching to full TEP gained 87 and lost 69. [The ranking code](korangi/top5.py) pools the test period retrospectively. One issuer can contribute several rows.

## From US firms to Canadian proceedings

In [run 10](korangi/full.py), four tabular models used 49,944 US training rows. The fundamentals-only TEP came from a separate run with longer histories. All five scored the same 39,929 Canadian rows, including 175 positives, at a 12-month horizon.

| Frozen model | Canada ROC-AUC | Average precision |
|---|---:|---:|
| Logit | 0.8534 | 0.0300 |
| XGBoost | 0.8985 | 0.0439 |
| TabICLv2 | **0.9192** | 0.0396 |
| KumoTabular | 0.9051 | 0.0420 |
| Fundamental TEP | 0.8856 | **0.0488** |

TabICLv2 led on ROC-AUC and fundamental TEP on average precision. The Canadian test counts initial orders under the Companies’ Creditors Arrangement Act (CCAA), a narrower event than the [US default definition](docs/methods.md#us-panel-and-events). [Compare both test sets](docs/results.md).

## Quickstart

Use Python 3.12 from the repository root. The synthetic checks run on CPU without WRDS, a GPU or model downloads.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
python -m korangi --help
```

Explore [a synthetic example](notebooks/windows.ipynb) or follow the [experiment map](docs/experiments.md) to rebuild a specific protocol with authorized inputs.

## Limitations

We [limited the repeat cross-validation to quarterly inputs](docs/results.md#why-we-reran-only-the-quarterly-models). Repeating the price models across ten folds would have taken about 9 hours 40 minutes of GPU time at the original runtimes. We tested prices and fusion separately on later US years in run 07.

The results come from historical runs. Earlier comparisons used different preprocessing, the US test period had been inspected before, and the Canadian endpoint differs from US default. The statistical significance of the 18-row gain is unknown.

[MIT license](LICENSE) · [Provenance and software versions](docs/provenance.md) · [Data and reuse conditions](docs/data.md#reuse)
