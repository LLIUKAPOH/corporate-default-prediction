# Results and evidence

All numbers below come from prior research. No models were trained for this repository. ROC-AUC measures how often a positive ranks above a negative, with half credit for ties. Average precision (AP) weights precision by increments in recall. Its baseline depends on prevalence. The notebook field `pr_auc_AP` uses average precision.

## Run 10 · executed notebook

The stored output reports COMPLETE for all five models. The US tabular training set contained 49,944 rows with 1,137 positives. US validation had 12,231 rows with 473 positives. The US test had 40,022 rows with 1,374 positives. The Canadian test had 39,929 rows with 175 positives (0.4383%). Slide 8 separately reports 52 firms with CCAA events. That firm count cannot be reconstructed from the aggregate output.

| Model | US ROC-AUC | US AP | CA ROC-AUC | CA AP |
|---|---:|---:|---:|---:|
| Logit | 0.829426 | 0.171937 | 0.853380 | 0.029956 |
| XGBoost | **0.850556** | **0.245394** | 0.898544 | 0.043867 |
| TabICLv2 | 0.837745 | 0.220919 | **0.919184** | 0.039595 |
| KumoTabular | 0.843071 | 0.216912 | 0.905122 | 0.041996 |
| TEP, fundamentals | 0.842942 | 0.241160 | 0.885564 | **0.048794** |

Slide 8 agrees after rounding. Slide 10 shows the four US tabular results. The frozen TEP used 86,745 training rows from 07, twelve quarters and six targets. The other models used 28 current ratios plus missing indicators and one 12-month target. Comparing their scores does not isolate architecture.

**Run 09.** Slide 10 reports US ROC-AUC of 0.839 for XGBoost and 0.862 for KumoTabular on an 8,192-row training context. The corresponding full-context scores rounded to 0.851 and 0.843. The comparison uses the two models shown at both context sizes on slide 10.

## US results · presentation evidence

The following figures are transcribed from the seminar deck. The research history identifies the contributing runs. Raw score files were absent.

| TEP input | Firm holdout, 12m | Temporal 07, 12m | Firm result source |
|---|---:|---:|---|
| Fundamentals | 0.8661 | 0.8383 | Corrected 02a |
| Market | 0.9153 | 0.8988 | Corrected 02a |
| Prices | 0.8158 | 0.8298 | Historical 02b |
| Three channels | 0.9109 | 0.8909 | Historical 04 |

Slides 3 and 7 report firm-holdout market ROC-AUC of 0.8730 for Logit and 0.9131 for XGBoost (01). The TEP advantage over XGBoost was 0.0022. Changes across columns also reflect preprocessing and tuning. Temporal market and full TEP averaged 0.8825 and 0.8761 over the six horizons.

**Review budget, slide 6.** Run 07 used 86,745 training rows, 14,756 validation rows and 49,469 test rows. At 12 months, 757/1,464 versus 775/1,464 gives a recall gain of 1.23 percentage points. Positive overlap was 688. No monthly capacity constraint or significance test was applied.

## Why we reran only the quarterly models

We wanted to know whether accounting ratios added predictive value to market indicators across different firms. We therefore repeated the ten-fold comparison with fundamentals, market indicators and their combination. We ordered reports by publication date and fitted the scalers within each training fold. The [grouped run](../korangi/grouped.py) comprised 30 cross-validation fits and three separate temporal fits. Only the 30 grouped fits enter the comparisons below.

Across the six horizons, market TEP beat fundamental TEP in all ten folds, with a mean ROC-AUC advantage of 0.0348. Adding fundamentals to market inputs changed mean ROC-AUC by −0.0008. These figures come from the historical analysis of the grouped run.

Adding prices would have addressed a different question. Based on the original timings, repeating the price branch and its combinations would have required about 9 hours 40 minutes of GPU time across 05a and 05b. We kept the original three-channel CV estimates as a reference and evaluated prices and fusion separately in [run 07](../korangi/temporal.py). That later-year test also let us compare market and full TEP at a fixed review budget. The quarterly comparison alone says nothing about the value of prices.

### Historical three-channel cross-validation

The original 05a/05b runs provide a reference for how full TEP varied across ten firm folds. Values are mean ROC-AUC ± standard deviation across folds, from Table 5 of the paper and the original project summary.

| Full TEP | Paper | Original 05a/05b |
|---|---:|---:|
| Mean across six horizons | 0.869 ± 0.011 | 0.902 ± 0.013 |
| 12 months | 0.871 ± 0.010 | 0.911 ± 0.014 |

The original runs reused preprocessing and model settings from the firm holdout. Those choices can bias the estimates. Subtracting the quarterly scores above from these historical scores would confound the effect of prices with the change in protocol.

## Paper comparison

[Paper, Table 4](https://doi.org/10.1016/j.ejor.2022.10.032) and slides 4–5 report the following ROC-AUC values. The two rows use different test designs.

| Full TEP | 3m | 6m | 9m | 12m | 24m | 36m |
|---|---:|---:|---:|---:|---:|---:|
| Paper, grouped by firm | .867 | .860 | .850 | .847 | .833 | .824 |
| Extension 07, later years | .8985 | .9144 | .8835 | .8909 | .8513 | .8182 |

| Mean across horizons | Joint | Freeze price | Freeze price then market |
|---|---:|---:|---:|
| Paper | .835 | .841 | .847 |
| Historical 04 | .8803 | .9042 | .9034 |

Both staged regimes beat joint training in these runs. Their ordering reversed. The historical difference between the two was 0.0008.

**Price lookback, slide 11.** For 3, 6, 9, 12 and 24 months of history, mean ROC-AUC was .698, .710, .711, .716 and .736 in Table 2. The historical 02b/03 series was .7521, .7693, .7693, .7791 and .8059. Here the input window changes while the six forecast horizons stay fixed.

**Shapley, slide 12.** Earlier and recent 252-day price blocks contributed 32.8 and 28.4 Gini points. Both use the last quotation as a reference. See [interpretation limits](methods.md#attribution).

The historical analysis notes report seven coalitions in 06. Mean channel contributions were 26.8 Gini points for fundamentals, 33.4 for market and 20.9 for prices. The contributions refer to the historical firm split in 06. The temporal comparison in 07 uses a different set of models.
