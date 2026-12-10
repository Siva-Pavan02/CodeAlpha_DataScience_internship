# Task 4 · Sales Prediction

Estimate sales in thousands of units from TV, radio, and newspaper budgets in
thousands of dollars. The data covers 200 markets and contains channel spend
and sales. It supports budget scenarios. Dates and customer-segment fields
would be needed for time-series forecasts and segment-level estimates.

**Dataset** [Advertising.csv on Kaggle](https://www.kaggle.com/datasets/bumba5341/advertisingcsv) · [An Introduction to Statistical Learning resources](https://www.statlearning.com/resources-first-edition)

## Run

```bash
python -m pip install -r requirements.txt
python sales_prediction.py
```

The script fits multiple linear regression on 160 rows and evaluates it on
40 held-out rows. It compares the model to a baseline that predicts average
training sales for each market.

## Results

| Test metric | Result |
| --- | ---: |
| Linear regression MAE | 1.461 thousand units |
| Linear regression RMSE | 1.782 thousand units |
| Linear regression R² | 0.899 |
| Mean baseline MAE | 4.963 thousand units |

With budgets of $150,000 for TV, $20,000 for radio, and $25,000 for newspaper,
the model estimates **13.541 thousand units**. Changing one channel at a time
by $10,000 gives the following model estimates.

| Channel | Estimated sales change (thousand units) |
| --- | ---: |
| TV | +0.447 |
| Radio | +1.892 |
| Newspaper | +0.028 |

Radio has the largest estimated change per dollar in this model. That makes
it a candidate for a controlled budget test before reallocating spend. These
estimates describe associations in the dataset, and results may differ in new
markets or outside the observed budget ranges.

![Actual and predicted sales with a reference diagonal](sales_predictions.png)
