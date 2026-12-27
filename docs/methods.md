# Study design

## Replication target

Korangi, Mues and Bravo study US-listed, non-financial firms below USD 10 billion in market value over 1990–2020. Their [paper](https://doi.org/10.1016/j.ejor.2022.10.032) compares algorithms, forecast horizons, price lookbacks and staged training. This independent reconstruction uses different source coverage. Its absolute scores cannot establish an improvement over the authors.

A forecast row is a firm at a reporting date. The implementation uses publication time `ts` as the origin. A default ten months later gives cumulative targets **0, 0, 0, 1, 1, 1** at 3, 6, 9, 12, 24 and 36 months. In the full model, three encoders feed a shared linear layer with six outputs. Each output has its own sigmoid. The summed binary cross-entropy loss allows the scores to decrease between horizons even though the targets are cumulative.

## US panel and events

[Event assembly](../pipeline/s1_defaults.py) combines Compustat deletion codes 02/03, CRSP bankruptcy delistings, entry into S&P D/SD, EDGAR Item 1.03 and matched CDS events. Item 2.04 needs another source within 365 days in either direction. Events within five years of the cluster start share the earliest date. This broad default proxy includes bankruptcy and other distress events. It can miss defaults and capture other exits.

[Panel assembly](../pipeline/s5_assemble.py) finds the strictly next event, measures days divided by 30.4375 and drops the first 365 days after an event including day zero. Missing next events produce zero labels in the historical panel. A missing release date or a lag outside 0–180 days falls back to quarter end plus 45 days. The later tabular comparison imposes additional checks.

The source panel notes report about 883,000 rows, including 590,751 in-sample rows and 16,515 firms. [Block sampling](../pipeline/s6_paper_sampling.py) keeps up to twelve rows before each event and draws a contiguous block per survivor. It allows four available quarters with left padding. The resulting 182,081 rows are the expected input to the corrected runners. These are archive descriptions and code guards, not fresh panel counts. Conditioning on subsequent events changes prevalence and limits deployment interpretations.

## Channels and training

| Branch | Input window | Representation |
|---|---|---|
| Fundamentals | 12 quarters | 28 ratios and 28 missing flags |
| Market | 12 quarters | 27 firm and 21 macro/market features, each with a flag |
| Price | 63, 126, 189, 252 or 504 trading days | Log close, high and low relative to last close, plus missing flag |

The price window ends strictly before publication. Quotes older than 31 days are treated as absent. Historical tensors and corrected 02a select flags from training missingness, including padding. The grouped and temporal runners retain all indicators. Quarterly inputs use robust centering and scaling, clipping at ±6 and zero after scaling for missing values. [Models and grids](../korangi/models.py) include Logit, XGBoost, a feed-forward network, LSTM, dilated TCN and TEP.

TEP projects each step to width 72 with a kernel-one convolution, adds sinusoidal positions and applies self-attention over the observed history. For depth L in {1, 2, 3, 4, 6, 12}, the default uses 72/L heads and feed-forward width 288. Time max-pooling precedes a linear map to six logits. Fusion concatenates encoded sequences before pooling. Joint training updates all branches. Staged training starts with prices, freezes them for market training, then can freeze both before adding fundamentals.

## Which split?

- **Firm holdout.** The panel stratifies firms by a 36-month event indicator, seed 42, with 60/20/20 assignments. The question is performance on unseen issuers.
- **Historical CV and time split.** The tensor builder orders by quarter end and fits scalers once on the firm-training partition. Reusing these tensors under other partitions can expose held-out distributions. Quarter ends can also disagree with release order. Historical 07 used a 2004 training cutoff without the later maturity guard. Do not use those results as corrected estimates.
- **Corrected quarterly protocols.** Build histories in publication order, reject future releases and estimate scales from the unique history rows available to each training split. The [reported quarterly comparison](results.md#why-we-reran-only-the-quarterly-models) used seed 42, one fundamental layer and four market layers. It included 30 grouped fits and three separate temporal fits. The optional multi-seed protocol fixes depth at two and uses seeds 42–44.
- **Temporal 07.** Training origins through 2004 must mature before 2005, effectively ending around 2001. Validation origins in 2005–07 must mature before 2011. Test origins in 2011–20 must mature before 2024. Maturity adds 36 × 30.4375 days. Issuers can recur. All 18 depth trials start fresh with seed 42. Early stopping monitors validation BCE and mean validation ROC-AUC selects each depth, preferring shallower ties. The 504-day window and fusion order were fixed. Test years had already been inspected.
- **Clean-time diagnostic.** An independent market-only sequence starts with all eligible panel rows, uses a 2001 training cutoff and retains inherited labels. Its local notebook numbers 10–12 have no connection to the foundation-model numbering.

## Fixed transfer

[Run 09 preparation](../pipeline/prepare_context.py) checks publication dates for the current and preceding four source quarters, verifies outcome timing and filters insufficient follow-up. The four tabular methods share the same 28 current-quarter ratios and flags. Run 09 draws 8,192 training rows without replacement with seed 42. Run 10 uses all 49,944 retained rows. US validation selects baseline settings. Foundation models condition on US examples. No Canadian labels enter fitting or selection.

[Canada](../pipeline/cohort.py) uses a reviewed domestic CCAA initial order in the next **12 calendar months**. A different insolvency proceeding alone does not qualify. Candidate matches need entity review. US-overlapping issuers and linked groups are excluded. Unresolved links shorten follow-up. A negative needs observation through horizon end. A positive needs an observable event. The cohort requires at least four historical records and fourteen observed features. The primary period is 2011–20. Currency conversion uses prior FX observations. Single-vintage accounts may include later restatements.

The optional run 11 protocol applies five frozen 07 models to the same primary rows as 10. It retains US market benchmarks and flags missing quotes. Coverage subsets matter because absent histories can still produce scores. Changes across countries combine population, ascertainment, prevalence and endpoint changes.

## Attribution

[Shapley routines](../korangi/models.py) allocate Gini (2 × ROC-AUC − 1) over channel coalitions and masked history blocks. The recent blocks contain four quarters or 252 days. The older blocks contain eight quarters or 252 days. The earlier price block still references the final quote. Its contribution cannot be read as isolated predictive content available a year earlier. Contributions describe model behavior, without establishing causality.
