# Credit Card Default Risk: Econometric, Machine-Learning and Scorecard Models

**A cost-sensitive comparison of logit, probit, tree, random forest and WoE scorecard models on the UCI Taiwan credit-card default data**

**Author:** Sameer Chawla
**Programme:** MSc Economics, Gokhale Institute of Politics and Economics (GIPE), Pune
**Methods:** Linear probability model, logit/probit with robust SEs, average marginal effects, classification tree, random forest, weight-of-evidence (WoE) scorecard, cost-based threshold selection, expected-loss scenarios
**Code:** `Credit_Default_Risk.R` · **Data:** UCI Machine Learning Repository, *Default of Credit Card Clients* (downloaded by the script)

> **Headline result.** Prior-repayment behaviour dominates default prediction. Each additional delayed month raises predicted default probability by about 3.0 percentage points (logit average marginal effect), and a customer who was already 2+ months late in the latest month has about 1.8 times the odds of default. All discriminating models reach a test AUC of about 0.78 (Gini about 0.56); the models are close to indistinguishable on ranking power. Under an assumed 10:1 cost ratio (missed default NT$20,000 vs wrongly flagged good customer NT$2,000), the validation-selected random forest has the lowest test cost, NT$6.52m, only about 7% below the trivial "flag everyone" policy (NT$7.01m). These are predictive associations on 2005 Taiwanese data, not causal effects, and the loss figures rest on assumed, not estimated, costs.

## At a glance

| Item | Result |
|---|---|
| Data | 30,000 clients, 25 raw columns, no missing values; default rate 22.12% (6,636 defaults) |
| Split | Stratified 70/15/15: 20,999 train / 4,500 validation / 4,501 test |
| Predictors | 10 engineered behavioural variables; SEX, EDUCATION, MARRIAGE and AGE are not used |
| Logit: delay count | Odds ratio 1.227 (95% CI 1.182–1.273); AME +0.0296 (CI 0.024–0.035) |
| Logit: latest-month delay | Odds ratio 1.801 (CI 1.689–1.922) |
| Interaction (utilisation × delay count) | LR χ² = 20.19, p = 7.0 × 10⁻⁶; AIC and BIC both favour it |
| Multicollinearity | VIF: utilisation 30.4, average utilisation 22.9 |
| Pruned tree | One split only (`recent_delay < 1.5`); test AUC 0.646 |
| Random forest | mtry = 3 chosen by OOB Brier (0.1379 vs 0.1397 and 0.1409) |
| Champion (validation cost) | Random forest, cutoff 0.07 |
| Champion test cost | NT$6.52m (vs NT$7.01m flag-everyone, NT$19.92m approve-everyone) |

## 1. Research question

Which repayment and balance behaviours predict next-month default, how much do flexible models improve on interpretable ones, and what does an explicit asymmetric cost of errors imply for the decision threshold and for expected loss?

The project is an applied comparison. It does not claim a new credit-risk model or identify causal effects of delinquency on default.

## 2. Data and variable construction

Source: Yeh & Lien (2009), UCI dataset 350, 30,000 credit-card clients in Taiwan, April–September 2005. Outcome: `default payment next month`.

| Variable | Construction |
|---|---|
| `utilisation` | Latest bill / credit limit |
| `avg_util` | Mean of six bills / credit limit |
| `repay_ratio` | Payments in months 1–5 / positive bills in months 2–6 (0 if no prior bill) |
| `no_prior_bill` | Indicator: no positive prior bill |
| `delay_count` | Number of months with repayment status > 0 |
| `max_delay` | Worst delay status (floored at 0) |
| `recent_delay` | Latest-month status (floored at 0) |
| `balance_change` | (Bill 1 − Bill 6) / limit |
| `payment_vol` | SD of six payments / limit |
| `limit` | Credit limit (NT$) |

Demographic fields (sex, education, marital status, age) are deliberately excluded from all models. `repay_ratio` has extreme outliers (maximum 376), which the tree and forest tolerate but the linear-index models do not handle gracefully.

![EDA panels](output/figures/01_eda_panels.png)

*Figure 1. Training outcomes, default rate by delay count (rises from about 12% to about 70%), utilisation by outcome, and credit-limit distribution.*

## 3. Models

1. **LPM, logit, probit** with HC1 robust standard errors; logit odds ratios and average marginal effects (`marginaleffects`).
2. **Logit with utilisation × delay-count interaction.** The interaction coefficient is −0.140, so the delay effect is weaker at high utilisation (log-odds slope 0.287 at zero utilisation, about 0.147 at full utilisation).
3. **Classification tree** pruned by 5-fold cross-validated error (`rpart`). CV selects a single split.
4. **Random forest** (`ranger`, probability forest, 300 trees), mtry tuned on out-of-bag Brier score.
5. **WoE scorecard:** quintile bins from training data only, smoothed WoE (+0.5), logit on WoE, points scaled to 600 at 20:1 good odds with 20 points to double the odds.

Models are compared on the validation set using a cost function (2,000 per false positive, 20,000 per false negative) with the threshold grid 0.05–0.80. The test set is touched only once, for the final metrics.

## 4. Results

### 4.1 Logit coefficients

| Variable | Odds ratio | 95% CI |
|---|---|---|
| `no_prior_bill` | 2.010 | 1.723–2.346 |
| `recent_delay` | 1.801 | 1.689–1.922 |
| `delay_count` | 1.227 | 1.182–1.273 |
| `max_delay` | 1.219 | 1.151–1.290 |
| `payment_vol` | 0.564 | 0.346–0.917 |
| `limit` (per NT$100,000) | 0.863 | n/a |

`utilisation` and `avg_util` are individually insignificant (VIF above 20) because they carry nearly the same information (correlation 0.91). Their separate coefficients should not be interpreted.

### 4.2 Test-set performance (positive class = default)

| Model | Cutoff | Recall | Specificity | AUC | KS | Brier | Cost (NT$) |
|---|---|---|---|---|---|---|---|
| Logit | 0.10 | 0.969 | 0.150 | 0.7787 | 0.432 | 0.1360 | 6,576,000 |
| Probit | 0.10 | 0.965 | 0.158 | 0.7786 | 0.431 | 0.1364 | 6,604,000 |
| Logit + interaction | 0.10 | 0.962 | 0.170 | 0.7768 | 0.436 | 0.1360 | 6,576,000 |
| Tree | 0.05 | 1.000 | 0.000 | 0.6458 | 0.292 | 0.1455 | 7,010,000 |
| **Random forest** | 0.07 | 0.947 | 0.221 | 0.7785 | 0.429 | **0.1345** | **6,520,000** |
| Scorecard | 0.09 | 0.980 | 0.116 | 0.7785 | 0.437 | 0.1362 | 6,600,000 |

Majority-class accuracy is 77.9%. LPM test RMSE is 0.3704.

![Random forest ROC](output/figures/04_roc_rf.png)

*Figure 2. ROC curve of the champion random forest (AUC 0.7785).*

**Reading these results honestly.**

- **Accuracy is misleading here.** With a 10:1 cost ratio the optimal cutoff is near 1/11, so the champion flags 3,673 of 4,501 customers (82%). Its accuracy (38%) is far below the 77.9% majority baseline by design. The confusion matrix is 775 TN, 2,730 FP, 53 FN, 943 TP.
- **The champion is only marginally better.** Test AUC is the same (about 0.778) for logit, probit, scorecard and forest. The forest's advantage is a better Brier score and a roughly 1% lower cost than logit, which is small enough that it may not survive another random split.
- **The tree is a stump.** Its PR-AUC (0.589) is the highest in the table only because a two-valued score produces a degenerate precision-recall curve. It should not be read as evidence of better ranking.

### 4.3 Calibration and importance

![Calibration](output/figures/05_calibration.png)

*Figure 3. Test calibration of the random forest by decile of predicted PD. Predicted and observed rates agree closely, with mild over-prediction in the 0.4–0.5 band (0.448 predicted vs 0.373 observed).*

![RF importance](output/figures/03_rf_importance.png)

*Figure 4. Random forest permutation importance. Utilisation and average utilisation rank highest in the forest although they are weak in the logit; with correlated predictors, permutation importance is shared and unstable, so the rankings should not be compared across model families.*

![Decision tree](output/figures/02_decision_tree.png)

*Figure 5. Cross-validation-pruned tree: one split on `recent_delay < 1.5`.*

### 4.4 Risk bands and expected loss

PD bands use the random forest on the test set.

| Risk grade | Customers | Mean PD | Observed default rate | Baseline EL (NT$) |
|---|---|---|---|---|
| Low (<10%) | 1,462 | 6.3% | 7.0% | 6.12m |
| Moderate (10–25%) | 1,699 | 16.1% | 16.1% | 13.95m |
| High (25–50%) | 771 | 35.2% | 30.7% | 11.60m |
| Very high (≥50%) | 569 | 67.4% | 67.1% | 15.15m |

EL = PD × LGD × EAD, with EAD = positive latest bill + CCF × undrawn limit.

| Scenario | LGD | CCF | Total expected loss (NT$) |
|---|---|---|---|
| Optimistic | 0.3 | 0.25 | 21.6m |
| Baseline | 0.5 | 0.50 | 46.8m |
| Adverse | 0.7 | 0.75 | 80.6m |

![Expected loss](output/figures/06_expected_loss.png)

*Figure 6. Baseline expected loss by risk grade.*

LGD, CCF and the cost ratio are assumptions, not estimates from the data. The latest bill is a proxy for exposure at default.

## 5. Limitations

- **Single, old, single-country sample** (Taiwan, 2005). No out-of-time test; performance in other markets or periods is unknown.
- **Assumed cost ratio and loss parameters.** Conclusions about the champion model and total loss depend on the 10:1 ratio and on LGD/CCF choices. A sensitivity analysis over the cost ratio is the natural next step.
- **Scorecard coefficient signs.** The WoE scorecard contains collinear variables (utilisation/average utilisation; delay count/max delay), so some coefficients carry unintuitive signs and some bin points are non-monotonic. A production scorecard would drop one of each collinear pair.
- **Score and risk grade come from different models.** The credit score uses the scorecard; the risk bands use the random-forest PD. Scores range from 479.7 to 588.2, so no customer reaches the 600-point anchor.
- **Differences between models are small.** Single train/validation/test split, no repeated resampling or confidence intervals on test metrics.
- **Association, not causation.** Odds ratios and marginal effects describe predictive relationships.

## 6. Replication

```r
install.packages(c("readxl", "lmtest", "sandwich", "car", "marginaleffects",
                   "rpart", "ranger", "pROC", "yardstick"))
source("Credit_Default_Risk.R", echo = TRUE)
```

Developed with R 4.5.0 (Windows). The script downloads the data from UCI, sets `set.seed(42)`, prints all tables to the console and writes CSVs to `credit_output/`. All six figures are saved automatically into `output/figures/` (the script overwrites them on every run), and an extra table of test cost under different assumed cost ratios is written to `credit_output/cost_ratio_sensitivity.csv`.

```
TAIWAN-CREDIT-DEFAULT-RISK/
├── README.md
├── Credit_Default_Risk.R
├── LICENSE
├── .gitignore
├── credit_output/
│   ├── model_metrics.csv
│   ├── scorecard_points.csv
│   ├── risk_segments.csv
│   ├── loss_scenarios.csv
│   ├── cost_ratio_sensitivity.csv
│   └── test_customers.csv
└── output/figures/
    ├── 01_eda_panels.png
    ├── 02_decision_tree.png
    ├── 03_rf_importance.png
    ├── 04_roc_rf.png
    ├── 05_calibration.png
    └── 06_expected_loss.png
```

## 7. References

- Yeh, I.-C., & Lien, C.-H. (2009). The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473–2480. Data: UCI Machine Learning Repository, Default of Credit Card Clients (CC BY 4.0).
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Wright, M. N., & Ziegler, A. (2017). ranger: A fast implementation of random forests. *Journal of Statistical Software*, 77(1), 1–17.
- Siddiqi, N. (2017). *Intelligent Credit Scoring* (2nd ed.). Wiley.
- Robin, X. et al. (2011). pROC: an open-source package for R and S+ to analyze and compare ROC curves. *BMC Bioinformatics*, 12, 77.

**Scope:** Applied empirical work; findings concern predictive performance and assumed-cost decision rules, not causal effects or production credit policy.
