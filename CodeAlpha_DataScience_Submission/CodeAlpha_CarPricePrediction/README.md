# Task 3 · Car Price Prediction

Estimate used-car selling prices in lakh INR from make, model year, reference price,
kilometers driven, fuel type, seller type, transmission, and prior owners.
The dataset provides odometer distance, while horsepower and fuel economy
are absent.

**Dataset** [Car price prediction (used cars) on Kaggle](https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars)

## Run

```bash
python -m pip install -r requirements.txt
python car_price_prediction.py
```

The 301-row CSV includes motorcycles and scooters. The script maps the
listed passenger-car models to their makes, excludes 101 two-wheelers, and
drops two duplicate car records. It expresses model year as age relative to
2020, a fixed reference for this dataset. It one-hot encodes categorical
fields inside the model pipeline and trains a random forest on 158 rows.
The 40 held-out cars are used for evaluation. The baseline predicts the
median selling price of the training cars for every car.

## Results

| Test metric | Result |
| --- | ---: |
| Random forest MAE | 1.048 lakh INR |
| Random forest RMSE | 2.562 lakh INR |
| Random forest R² | 0.806 |
| Median baseline MAE | 3.060 lakh INR |

The random forest reduced average absolute error relative to the median
baseline. Several listings had substantial errors, including a 35.00 lakh INR
listing predicted at 19.94 lakh INR. RMSE penalizes these larger misses more
heavily than MAE. These scores describe one split of a small historical dataset.

![Actual and predicted used-car prices with a reference diagonal](car_price_predictions.png)
