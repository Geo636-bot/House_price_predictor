"""Step 1: get the data and clean it.

The data is 9,774 flats advertised for sale in Bucharest in March-April 2021:
https://www.kaggle.com/datasets/acatalin14/bucharest-house-prices-september-2020
"""

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "acatalin14/bucharest-house-prices-september-2020"
)
CSV_NAME = "house_sales_april_2021.csv"
CSV_PATH = Path(__file__).parent / "data" / CSV_NAME

# "Features" are the facts about a flat that the model learns from.
TEXT_FEATURES = ["location_area", "partitioning", "comfort"]
NUMBER_FEATURES = [
    "useful_surface",
    "rooms_count",
    "bathrooms_count",
    "construction_year",
    "floor",
    "max_level",
    "subway_dist",
    "furnished",
    "heater_owner",
]
FEATURES = TEXT_FEATURES + NUMBER_FEATURES

# The "target" is what the model has to predict: the price in EUR.
TARGET = "price"


def load_raw_data():
    """Read the CSV file, downloading it the first time."""
    if not CSV_PATH.exists():
        print("Downloading the dataset from Kaggle...")
        with urllib.request.urlopen(DATA_URL, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        CSV_PATH.parent.mkdir(exist_ok=True)
        CSV_PATH.write_bytes(archive.read(CSV_NAME))
    return pd.read_csv(CSV_PATH)


def clean_data(df):
    """Remove mistakes and repeats, which would teach the model wrong things."""
    df = df.copy()

    # Floors are text ("Parter", "3", ...), but the model needs numbers.
    # Anything else, such as "Mansarda", becomes a missing value.
    floors = df["level"].replace({"Parter": "0", "Demisol": "-1"})
    df["floor"] = pd.to_numeric(floors, errors="coerce")

    # Drop typos, such as a flat for 350 EUR or one 319 km from the metro.
    price_per_m2 = df["price"] / df["useful_surface"]
    df = df[
        price_per_m2.between(400, 8000)
        & (df["rooms_count"] <= 6)
        & (df["subway_dist"] < 20_000)
    ]

    # The same flat is often advertised several times. If one copy is used for
    # training and another for testing, the model has already seen the answer
    # and its score looks better than it really is.
    same_flat = [
        "location_area",
        "rooms_count",
        "useful_surface",
        "level",
        "max_level",
        "construction_year",
    ]
    return df.drop_duplicates(same_flat, keep="last").reset_index(drop=True)
