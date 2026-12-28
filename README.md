# House_price_predictor

Estimates the asking price of a flat in Bucharest, using a machine learning model
trained on about 8,300 real listings from March-April 2021.

## Setup

Tested with Python 3.15. In a terminal opened in this folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Use

```powershell
.venv\Scripts\python train.py      # download the data, train and test the model
.venv\Scripts\python predict.py    # describe a flat, get a price
```

Run `train.py` once before the first prediction, and again whenever you change it.

## How it works

Read the files in this order:

1. `housing_data.py` downloads the listings and removes typos and repeated ads.
2. `train.py` trains the model on 80% of the flats, then tests it on the other 20%.
3. `predict.py` asks about a flat and gives those answers to the saved model.

The model is a **random forest**: 200 decision trees, each trained on a slightly
different sample of flats, whose answers are averaged.

## Limits

- It only knows Bucharest.
- The prices are from 2021, so estimates are lower than today's prices.
- These are asking prices from ads, not final sale prices.

## Data

[Bucharest House Prices](https://www.kaggle.com/datasets/acatalin14/bucharest-house-prices-september-2020)
on Kaggle (`house_sales_april_2021.csv`). It has no stated licence, so the data is
downloaded by the code and not stored in this repository.
