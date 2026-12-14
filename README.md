# Decision trees and pruning on Iris

A compact notebook that trains a decision tree classifier on the classic Iris dataset and compares two ways to stop it from overfitting: pre-pruning and post-pruning.

## What's inside

[`DT example.ipynb`](DT%20example.ipynb) covers:

1. **Baseline tree**: fit `DecisionTreeClassifier` on all of Iris and plot the full tree with `sklearn.tree.plot_tree`.
2. **Pre-pruning**: limit growth up front by tuning `max_depth`, `min_samples_split`, `criterion` and similar parameters with `GridSearchCV`.
3. **Post-pruning**: grow the full tree, then cut it back with cost-complexity pruning (`ccp_alpha`), picking the alpha that scores best on held-out data.

Each pruned tree is plotted so the drop in complexity is visible next to its accuracy.

## Run it

```sh
pip install pandas matplotlib scikit-learn jupyter
jupyter notebook "DT example.ipynb"
```

The Iris data loads from scikit-learn, so no download is needed.

**Tech:** Python, scikit-learn, Matplotlib
