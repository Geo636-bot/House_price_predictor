# House_price_predictor

A console program that estimates what a home costs, using machine learning.
Choose one of seven countries, or train it on your own CSV file.

## Install on Windows

Download `HousePricePredictor.exe` from the
[latest release](https://github.com/Geo636-bot/House_price_predictor/releases/latest)
and double-click it. You don't need Python. The window stays empty for up to 20 seconds
while the program opens.

Windows may say that it protected your PC, because the program isn't signed. To open
it anyway, choose **More info**, then **Run anyway**.

The program keeps its downloads and models in `%LOCALAPPDATA%\HousePricePredictor`.
To remove everything, delete that folder and the `.exe`.

## Run from the code

Tested with Python 3.15. In a terminal opened in this folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

## Use

1. Choose a country.
2. Choose the default data or your own CSV file.
3. Estimate a price, or see what homes there usually cost.

The first time you choose a country, its data is downloaded and a model is trained,
which takes up to a minute. After that it opens straight away.

## Built-in data

"Typical error" is how far off the model usually is on homes it has never seen.
"Without AI" is the same for a simple guess: the usual price per m² in that place,
multiplied by the size.

| Country | Homes | Typical error | Without AI |
|---|---|---|---|
| Romania | 8,329 flats in Bucharest, 2021 asking prices | 8.8% | 12.3% |
| Poland | 21,063 flats in 15 cities, 2024 asking prices | 7.9% | 14.6% |
| Portugal | 91,135 flats and houses, 2024-2026 asking prices | 19.5% | 27.8% |
| Spain | 17,658 homes in Madrid, 2020 asking prices | 11.2% | 15.5% |
| United Kingdom | 3,449 homes in and around London, 2020 asking prices | 12.4% | 13.0% |
| United States | 21,436 houses in the Seattle area, 2014-2015 sale prices | 9.2% | 14.1% |
| Australia | 6,938 homes in Melbourne, 2016-2017 sale prices | 11.6% | 17.7% |

The prices are as old as the data, so expect today's prices to be different.

## Your own CSV file

The file needs one row per home, column names in the first row, and a price column.
At least 100 homes are needed; a few thousand is much better. The program asks which
columns are the price, the size and the place, and works with any others you have:

```csv
City,Surface,Rooms,Year,Price
Cluj-Napoca,54,2,1985,135000
Iasi,71,3,2015,118000
```

Files saved by Excel with `;` between the columns also work.

## How it works

Read the files in this order:

1. `countries.py` describes the built-in data. Add a country here.
2. `housing_data.py` downloads or opens the data, and removes typos and repeated ads.
3. `train.py` trains a model on 80% of the homes, then tests it on the other 20%.
4. `predict.py` asks about a home and estimates its price.
5. `main.py` and `ui.py` show the menus.

The model is a **random forest**: 100 decision trees, each trained on a slightly
different sample of homes, whose answers are averaged. It predicts the price per m²,
which is then multiplied by the size of the home.

After changing the code, choose "Train again" in the menu to see if the model improved.

### Build the .exe

```powershell
.venv\Scripts\python -m pip install pyinstaller==6.22.3
.venv\Scripts\python -m PyInstaller --onefile --name HousePricePredictor main.py
```

The result is `dist\HousePricePredictor.exe`.

## Data sources

The data is downloaded from Kaggle and not stored in this repository, because some
of it can't be freely shared.

| Country | Dataset | Licence |
|---|---|---|
| Romania | [Bucharest House Prices](https://www.kaggle.com/datasets/acatalin14/bucharest-house-prices-september-2020) | not stated |
| Poland | [Apartment Prices in Poland](https://www.kaggle.com/datasets/krzysztofjamroz/apartment-prices-in-poland) | Apache 2.0 |
| Portugal | [Portugal Real Estate](https://www.kaggle.com/datasets/luvathoms/portugal-real-estate-2024) | MIT |
| Spain | [Madrid Real Estate Market](https://www.kaggle.com/datasets/mirbektoktogaraev/madrid-real-estate-market) | original authors |
| United Kingdom | [Housing Prices in London](https://www.kaggle.com/datasets/arnavkulkarni/housing-prices-in-london) | CC0 |
| United States | [House Sales in King County](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction) | CC0 |
| Australia | [Melbourne Housing Snapshot](https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot) | CC BY-NC-SA 4.0 |
