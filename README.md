# Shill Bidding Detection

A classification project that predicts whether an online auction bidder is engaged in shill bidding (bidding to artificially inflate an item's price) from their bidding behaviour.

## Dataset

The notebook loads `Shill Bidding Dataset (1).csv` (6,321 rows × 12 columns). Each row describes a bidder in an auction, with features such as bidder tendency, bidding ratio, successive outbidding, last bidding, number of auction bids, starting-price average, early bidding, winning ratio, and auction duration. The target column, `Class`, labels whether the bidder is a shill bidder.

> **TODO (Mohd):** The CSV is not in this repository (the notebook reads it from a Google Colab path). Add the data file or link to the original dataset source. It would also help to note where the dataset came from.

## Approach

- Checked for missing values and split the data into training and validation sets (70/30, stratified by class; 4,424 training and 1,897 validation rows)
- Trained a decision tree classifier (scikit-learn) and visualised the tree
- Compared validation accuracy across tree depths (1–9) to check the effect of limiting depth
- Trained a constrained tree (`max_depth=8`, `max_leaf_nodes=25`) as a simpler model

## Results (as reported in the notebook)

- Unconstrained decision tree: training score 1.000, validation accuracy 0.9995
- Constrained tree (`max_depth=8`, `max_leaf_nodes=25`): training score 0.9995, validation accuracy 0.9995

> **Note:** Accuracy this high usually means the features almost perfectly separate the classes in this dataset, so it should not be read as expected performance on real auction data. A useful next step would be checking for features that leak the label and reporting precision/recall for the shill-bidding class, since that class is the minority.

## Tools

Python, pandas, NumPy, Matplotlib, scikit-learn, Jupyter Notebook (Google Colab)

## How to run

1. Add the dataset CSV to the project (see TODO above) and update the file path in the notebook.
2. Install the libraries: `pip install pandas numpy matplotlib scikit-learn`
3. Open `shill_bidder.ipynb` in Jupyter or Google Colab and run the cells in order.

## What this project demonstrates

- Framing a fraud-detection problem as binary classification
- Train/validation splitting with stratification for an imbalanced target
- Using tree depth as a control for model complexity and interpreting a decision tree
