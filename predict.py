"""Step 3: estimate the price of a flat.

Run with:  .venv\\Scripts\\python predict.py
"""

import difflib
import unicodedata

import joblib
import numpy as np
import pandas as pd

from housing_data import FEATURES, TEXT_FEATURES
from train import MODEL_PATH


def simplify(text):
    """Ignore capitals and diacritics, so "Grivița" matches "Grivita"."""
    letters = unicodedata.normalize("NFKD", text)
    return "".join(c for c in letters if not unicodedata.combining(c)).strip().lower()


def ask_area(areas):
    by_simple_name = {simplify(area): area for area in areas}
    while True:
        answer = simplify(input("Neighbourhood (for example Titan): "))
        if answer in by_simple_name:
            return by_simple_name[answer]
        similar = [name for name in by_simple_name if answer and answer in name]
        similar += difflib.get_close_matches(answer, by_simple_name, n=5)
        names = [by_simple_name[name] for name in dict.fromkeys(similar)][:8]
        if names:
            print("  Not found. Did you mean: " + ", ".join(names) + "?")
        else:
            print("  Not found. Known neighbourhoods: " + ", ".join(areas))


def ask_number(question, low, high, required=False):
    while True:
        answer = input(f"{question}: ").strip().replace(",", ".")
        if not answer and not required:
            return np.nan
        try:
            number = float(answer)
        except ValueError:
            number = np.nan
        if low <= number <= high:
            return number
        print(f"  Please type a number from {low} to {high}.")


def ask_choice(question, choices):
    while True:
        answer = simplify(input(f"{question} ({'/'.join(choices)}): "))
        if not answer:
            return np.nan
        if answer in choices:
            return choices[answer]
        print("  Please type one of: " + ", ".join(choices))


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("There is no trained model yet. Run train.py first.")
    saved = joblib.load(MODEL_PATH)

    yes_no = {"yes": 1, "no": 0}
    layouts = ["decomandat", "semidecomandat", "nedecomandat", "circular"]

    print("Describe the flat. Except for the first three questions, you can press")
    print("Enter to skip, but more answers usually give a better estimate.\n")
    flat = {
        "location_area": ask_area(saved["areas"]),
        "useful_surface": ask_number("Useful surface in m2", 15, 400, required=True),
        "rooms_count": ask_number("Rooms", 1, 6, required=True),
        "bathrooms_count": ask_number("Bathrooms", 1, 6),
        "construction_year": ask_number("Construction year", 1860, 2022),
        "floor": ask_number("Floor (0 = parter)", -1, 25),
        "max_level": ask_number("Floors in the building", 1, 25),
        "subway_dist": ask_number("Metres to the nearest metro station", 0, 20_000),
        "partitioning": ask_choice("Layout", {name: name for name in layouts}),
        "comfort": ask_choice("Comfort", {name: name for name in ["lux", "1", "2", "3"]}),
        "furnished": ask_choice("Furnished", yes_no),
        "heater_owner": ask_choice("Own heating (centrala proprie)", yes_no),
    }

    # Mark the text columns as text, even when their answer was skipped.
    table = pd.DataFrame([flat])[FEATURES].astype(dict.fromkeys(TEXT_FEATURES, "str"))
    price = saved["model"].predict(table)[0]
    low, high = saved["range"]
    print(f"\nEstimated asking price: {price:,.0f} EUR")
    print(f"Likely range:           {price * low:,.0f} - {price * high:,.0f} EUR")
    print("These are 2021 prices. Flats cost more today.")


if __name__ == "__main__":
    main()
