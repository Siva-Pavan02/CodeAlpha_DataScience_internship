# Task 1 · Iris Flower Classification

Predict setosa, versicolor, or virginica from sepal length, sepal width, petal
length, and petal width. The CSV contains 150 labeled flowers with 50 of each
species. The record ID is excluded from the inputs.

**Dataset** [Iris.csv on Kaggle](https://www.kaggle.com/datasets/saurabh00007/iriscsv)

## Run

```bash
python -m pip install -r requirements.txt
python iris_classification.py
```

The script uses a stratified 80/20 split so the 30 test flowers include 10 of
each species. It learns the measurement scaling and logistic regression
parameters from the 120 training flowers. It prints the classification report
and saves the confusion matrix.

## Results

**Test accuracy was 93.33% (28 of 30 correct).** One versicolor was predicted
as virginica, and one virginica was predicted as versicolor.

| Species | Precision | Recall | F1 score | Test flowers |
| --- | ---: | ---: | ---: | ---: |
| Setosa | 1.00 | 1.00 | 1.00 | 10 |
| Versicolor | 0.90 | 0.90 | 0.90 | 10 |
| Virginica | 0.90 | 0.90 | 0.90 | 10 |

Precision measures how often a predicted species was correct. Recall measures
how many actual flowers of that species were identified. F1 combines those
two measures. Scores can vary with a different split of this small dataset.

![Confusion matrix for the three iris species](confusion_matrix.png)
