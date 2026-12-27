<picture>
  <source media="(max-width: 640px)" srcset="assets/mobile.svg">
  <img src="assets/cover.svg" width="920" alt="US temporal test at 12 months. At 2,473 reviews each, full TEP identified 775 positive observations and market TEP identified 757.">
</picture>

# Which firms should an analyst review first?

A model can rank default risk better overall and still miss more cases at a fixed review budget. On the US time split, the market-only transformer led on ROC-AUC. **The three-channel model found 18 more positive observations in the top 5%.**

This project replicates experiments from [Korangi, Mues & Bravo](https://doi.org/10.1016/j.ejor.2022.10.032) and tests two extensions. Do the rankings hold in later US years? How do US-trained models perform in Canada with no local fitting?

[Results](docs/results.md) · [Methods](docs/methods.md) · [Experiment map](docs/experiments.md) · [Data access](docs/data.md) · [Quickstart](#quickstart) · [Limitations](#limitations)

## A fixed review budget

[Run 07](korangi/temporal.py) ranked 49,469 US firm-quarter observations from 2011–2020. Of these, 1,464 preceded default within 12 months. Each model selected 2,473 rows.

| US model | ROC-AUC | Hits | Precision | Recall |
|---|---:|---:|---:|---:|
| Market TEP | **0.8988** | 757 | 30.61% | 51.71% |
| Full TEP | 0.8909 | **775** | **31.34%** | **52.94%** |

The lists shared 688 positive rows. Switching to full TEP gained 87 and lost 69. [The ranking code](korangi/top5.py) pools the test period retrospectively. One issuer can contribute several rows.

## From US firms to Canadian proceedings

In [run 10](korangi/full.py), four tabular models used 49,944 US training rows. The fundamental TEP came from a separate run with longer histories. All five scored the same 39,929 Canadian rows, including 175 positives.

| Frozen model | Canada ROC-AUC | Average precision |
|---|---:|---:|
| Logit | 0.8534 | 0.0300 |
| XGBoost | 0.8985 | 0.0439¹ |
| TabICLv2 | **0.9192** | 0.0396 |
| KumoTabular | 0.9051 | 0.0420 |
| Fundamental TEP | 0.8856 | **0.0488** |

¹ XGBoost led the four tabular models on average precision. TEP had the highest AP overall. Canada uses a narrower legal event under the Companies’ Creditors Arrangement Act (CCAA). [See both test sets and the evidence behind each number.](docs/results.md)

## How the model works

The [Transformer Encoder for Panel data (TEP)](korangi/models.py) encodes accounting ratios, market indicators and daily prices in separate branches. The full model combines their histories and predicts risk at 3, 6, 9, 12, 24 and 36 months.

**Full TEP · US temporal ROC-AUC by forecast horizon**

![ROC-AUC at 3, 6, 9, 12, 24 and 36 months was 0.8985, 0.9144, 0.8835, 0.8909, 0.8513 and 0.8182.](assets/horizons.svg)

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

[Provenance and software versions](docs/provenance.md) · [Data and reuse conditions](docs/data.md#reuse)
