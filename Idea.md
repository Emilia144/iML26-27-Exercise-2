# Feature effects from underfit to overfit

## Selected datasets

| Dataset | Prediction target | First feature to explain |
|---|---|---|
| Diamonds (53,940 rows) | Diamond price in dollars | **Carat weight.** Does predicted price rise steadily? Do jumps near common weights, such as one carat, show up across model depths and refits? |
| White Wine Quality (4,898 rows) | Sensory quality score | **Alcohol content.** Does predicted quality rise, level off, or change direction? Do apparent thresholds persist across refits? |

Diamonds also includes cut, color, clarity, and physical dimensions. Carat and dimensions describe related aspects of size. A partial dependence plot that changes carat while holding dimensions fixed can evaluate unrealistic combinations. We can check how that choice affects the carat curve.

White Wine Quality contains 11 lab measurements, including alcohol, acidity, and residual sugar. We will use the white wine file so the curve describes one group of wines. The quality target is a discrete tasting score, which we will model with regression to compare average predicted scores.

For the first experiment, use all 11 wine measurements and keep the available Diamonds predictors, including the dimensions and the categorical inputs. Separate the targets from the inputs and encode the Diamonds categories as part of preprocessing. Start by plotting alcohol and carat because each gives us a clear question. If a second plot adds a different insight, consider residual sugar or volatile acidity for wine. For Diamonds, we can check whether the carat pattern persists within a clarity grade.

Sources are the [ggplot2 Diamonds data](https://github.com/tidyverse/ggplot2/blob/main/data-raw/diamonds.csv) and [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality).

Compared the local ggplot2 Diamonds CSV with the [Kaggle Diamonds download](https://www.kaggle.com/datasets/shivam2503/diamonds). All 53,940 rows match in the same order across the 10 data columns after normalizing numeric formatting. The Kaggle CSV also has one extra unnamed column. Both versions contain the same zero dimensions and extreme values.

## How we will identify underfitting and overfitting

We will use decision-tree regressors and vary the maximum depth. Start with depths 1, 2, 4, 6, 10, and 16, plus an unrestricted tree. Within each dataset, every depth gets the same inputs, training rows, and validation folds. We will fit any learned preprocessing within each fold.

1. Set aside a reproducible test split for each dataset. Use five-fold cross-validation on the remaining rows to compare depths.
2. Plot mean training and validation R² against depth and show the variation in validation scores across folds.
3. Choose representative depths separately for each dataset based on the patterns below. Refit those trees on the full development set and report test R² and mean absolute error (MAE). MAE expresses the average absolute error in dollars or wine quality points.

| Fit | How we will argue for it |
|---|---|
| Underfit | Training and validation scores are both weak relative to more flexible trees. A depth-1 tree can make only two different predictions, and an improvement on both sets as depth increases would support the capacity argument. |
| Good fit | Validation performance is near the best observed and holds up across folds. If several depths perform similarly, use the simpler one as the representative. |
| Overfit | A deeper tree improves training performance while validation performance declines relative to a simpler candidate. Small leaves help explain how the tree can adapt to individual training examples. If the decline does not appear, explore minimum leaf size before assigning the label. |

Once we have the three fit examples, compare their centered partial dependence curves on the same reference rows and feature values. Look for changes in direction, jumps, or plateaus. Refitting can help show which patterns persist. Interpret the curves as patterns in model predictions.

## Optional learning curves and noise experiment

A learning curve varies **training-set size** while keeping model settings fixed. For the three selected depths, train on progressively larger subsets of the development data and track training and validation R². Keep the validation rows fixed for each comparison. This can help show whether the deeper tree benefits from seeing more examples.

We could repeat the experiment with controlled **target noise**. At each training-set size, compare the same training rows with their original targets and with a small amount of random noise added to the training targets. Choose noise levels relative to the spread of each target, repeat with several fixed random seeds, and evaluate all models against the original validation targets. An optional score on the perturbed training targets can show how readily a tree fits the injected noise.

This would let us ask whether flexible trees lose more validation performance or develop less stable feature-effect curves when the training labels are noisier. The depth sweep is the main experiment. We can decide whether to add the noise study once we see the initial results.

A random forest is another optional follow-up. We could compare its carat curve with a single tree's and see whether the same jumps survive when predictions are averaged across many trees.

## Roadmap

- [x] **Choose and obtain the datasets.** The Diamonds and white wine CSVs are in `data/`.
- [x] **Review the starter workflow.** Traced `scripts/run_experiment.py` from model construction through evaluation and plots. We will keep that structure and add validation for depth selection before scoring the selected trees on the held-out test set. Running the Bike Sharing example is optional.
- [x] **Load and verify our data.** Added the two CSV loaders. Verified row counts, target separation, expected predictors, and absence of missing values. The three existing smoke tests pass in the local virtual environment.
- [x] **Build and check the tree factory.** Added `make_tree()` with configurable depth. It one-hot encodes Diamonds categories during fitting and keeps the numeric predictors. White wine uses a plain tree. Verified fit and prediction on small samples from both datasets, including a Diamonds category seen only at prediction time.
- [x] **Implement and verify the depth sweep.** Added `evaluate_tree_depths()`. It sets aside 25% of each dataset for the final test and returns training and validation R² for the same five development folds at every depth. Verified 35 score rows per dataset and ran the existing smoke tests.
- [x] **Save and plot the sweep.** Run `uv run python scripts/run_depth_sweep.py` from the project root. It saves 70 fold scores to `results/depth_sweep_scores.csv` and one PNG per dataset. Error bars show one standard deviation across the five folds.
- [x] **Review Diamonds data quality.** Twenty records have a zero in at least one physical dimension. In a sensitivity check on the five development folds, excluding those records from training changed mean validation R² by at most 0.0016 when evaluated on identical positive-dimension validation rows. Depth 16 still beat the unrestricted tree in every fold. Also found 146 exact repeat rows beyond the first occurrence and unusually large values in `y` and `z`. The raw data and experiment code were left intact.
- [x] **Choose and justify three fits per dataset.** Selected depths 1, 16, and unrestricted for Diamonds and depths 1, 4, and unrestricted for white wine using development R². Kept all predictors and rows. Run `uv run python scripts/run_experiment.py` to refit on the full development sets and write test R² and MAE to `results/scores.csv`.
- [x] **Generate the initial explanations.** The same experiment run reuses each fitted tree to produce centered partial dependence for carat and alcohol. It writes `results/curves.csv` and one plot per dataset, with the three models on a shared grid.
- [x] **Assess and interpret the explanations.** Compared centered PDPs from five refits per depth on shared reference rows and grids. Recorded which patterns persisted and what a reader might misinterpret. A learning curve, noise experiment, or random forest remains optional.
- [x] **Document reproduction.** Rewrote `README.md` with data sources, commands, findings, and an AI-use statement for the author to review. Preserved the original assignment as `old_readme.md`.
- [x] **Make the supporting checks executable.** Added `scripts/audit_results.py` for the Diamonds sensitivity check, dataset and reference-row counts, paired validation differences, and the exact PDP statistics. Added an optional Kaggle comparison and restored an executable Bike Sharing example with separate outputs.
- [ ] **Next step — prepare and submit.** Commit the five-minute presentation as `presentation/presentation.pdf`. Cover the datasets, evidence for the fit labels, how the curves differ, and what those differences mean. Open a merge request from the fork before the deadline listed in `old_readme.md`.

For implementation, discuss and agree on each coding step before starting it.

The first development run shows different degrees of overfitting. From the best mean validation depth to the unrestricted tree, Diamonds validation R² falls from 0.967 (depth 16) to 0.963, while white wine falls from 0.275 (depth 4) to 0.024. The unrestricted tree scores lower than the best mean depth on all five matched folds for each dataset.

The held-out test R² follows the same ordering. The selected intermediate tree scores 0.970 on Diamonds and 0.229 on white wine, compared with 0.964 and 0.102 for the unrestricted trees. White wine test MAE favors the unrestricted tree (0.515 versus 0.628 quality points). The white wine fit labels therefore describe generalization under the chosen squared-error criterion, and the two metrics give different rankings.

## Initial interpretation of the curves

- **Diamonds.** The depth-1 tree gives the carat curve a single large jump between the sampled values 0.90 and 1.00 carat. The deeper trees also rise there and continue rising beyond one carat before flattening on the plotted grid. The depth-16 and unrestricted curves differ by about $58 on average across the 29 plotted values, despite their different test scores. Prioritize checking the size of the rise near one carat and the agreement between the deeper curves across refits. Only 10 of 13,485 reference diamonds weigh at least three carats, and the PDP varies carat while holding correlated dimensions fixed. A reader could take the large-carat plateau too literally when pricing an actual stone.
- **White wine.** The depth-1 tree shows one jump around 11% alcohol. The deeper curves also rise near 12%, and the unrestricted tree adds smaller dips and rises. Prioritize testing whether the second rise persists and whether the smaller variations move between refits. Only 33 of 1,225 reference wines have at least 13% alcohol. A reader could mistake a model's local jump for evidence that changing alcohol would improve a wine's tasting score.

Use the same reference rows and feature grid for each refit. Compare the spread of the centered curves and the prediction changes across the selected intervals. These are preliminary patterns from one fit per depth.

## What persisted across refits

The final experiment refits each depth on five overlapping subsets, each using four folds of the development data. The holdout rows supply inputs for the PDPs, with the same rows and grid for every fit. The tree seed stays fixed. The experiment writes `results/refit_curves.csv` and one overlay per dataset. The spread describes sensitivity to this training data perturbation.

- **Diamonds.** Both deeper trees rose between 0.90 and 1.00 carat in all five refits. For paired refits, their mean absolute curve difference ranged from about $45 to $186 across the grid, while their average pointwise standard deviations across refits were about $365 and $376. The deeper trees tell a similar broad story despite different test R². The depth-1 curve is highly stable and reduces that story to one large step. Sparse support and correlated dimensions limit conclusions about an exact premium or a plateau at high carat weights.
- **White wine.** Between about 11.59% and 11.90% alcohol, depth 4 rose in four of five refits and was flat in one. The unrestricted tree rose in all five, with increases from 0.04 to 0.45 quality points. Its local change from 9.0% to 9.2% went in both directions across refits. Average pointwise standard deviation was about 0.078 points for depth 4 and 0.098 for the unrestricted tree. A broad rise is better supported by this check than an exact threshold or small local dip. These predictions cannot establish what changing a wine's alcohol would do to its tasting score.

## Reproduce the evidence

Follow the setup in [README.md](README.md), then run the depth sweep, final experiment, and audit in that order. The sweep writes the fold scores used to choose depths. The final experiment regenerates the held-out scores, full-fit PDPs, and refit PDPs. The audit writes `results/diamonds_sensitivity.csv` and `results/audit_summary.json`, including the reference counts, interval changes by refit, and mean pointwise standard deviations cited here. Pass `--kaggle-diamonds` with the extracted Kaggle CSV to repeat the optional source comparison. Use `--bike-sharing-example` with `run_experiment.py` to rerun the starter separately.
