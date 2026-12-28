"""Step 2: train a model, test it, and save it.

main.py does this for you. To train without the menus:
    .venv\\Scripts\\python train.py                  (every built-in country)
    .venv\\Scripts\\python train.py Romania Poland   (only these)
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

from countries import COUNTRIES
from housing_data import PRICE, DataError, load_country

MODEL_FOLDER = Path(__file__).parent / "models"
# Models saved by another version can't be trusted, so they are trained again.
MODEL_VERSION = f"1 / scikit-learn {sklearn.__version__}"


def make_questions(data):
    """Describe each column, so the program knows how to ask about it."""
    questions = []
    for name in data.table.columns.drop(PRICE):
        values = data.table[name].dropna()
        question = {"name": name, "required": name in data.required}
        if pd.api.types.is_numeric_dtype(values):
            question["kind"] = "number"
            question["low"], question["high"] = values.min(), values.max()
        else:
            question["options"] = sorted(values.unique())
            question["kind"] = "choice" if values.nunique() <= 20 else "search"
        questions.append(question)
    return questions


def build_model(questions, rows):
    def columns(kind):
        return [q["name"] for q in questions if q["kind"] == kind]

    # Models only understand numbers, so the text columns are converted first.
    prepare = make_column_transformer(
        # Many options (like neighbourhoods) -> how expensive each one is.
        (
            TargetEncoder(
                target_type="continuous",
                cv=KFold(5, shuffle=True, random_state=0),
            ),
            columns("search"),
        ),
        # A few options (like the layout) -> one yes/no column for each option.
        # Missing answers are first replaced by the most common option.
        (
            make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist"),
            ),
            columns("choice"),
        ),
        # Missing numbers -> the middle value of that column.
        (SimpleImputer(strategy="median"), columns("number")),
    )

    # A random forest is 100 decision trees. Each learns from a slightly
    # different sample of homes, and their answers are averaged.
    forest = RandomForestRegressor(
        n_estimators=100,
        min_samples_leaf=2,
        max_features=0.5,
        max_samples=min(rows, 15_000),  # keeps big datasets quick
        random_state=0,
    )

    # Learning log(price) makes a 10% error count the same for a cheap home
    # as for an expensive one.
    return TransformedTargetRegressor(
        make_pipeline(prepare, forest), func=np.log, inverse_func=np.exp
    )


def sizes(table, surface):
    """The size of each home, or 1 if the data doesn't include sizes.

    The model learns the price per m2, which is then multiplied by the size.
    That works better than learning the full price directly.
    """
    return table[surface] if surface else pd.Series(1.0, index=table.index)


def simple_guess(data, train, test):
    """Estimate prices without AI, to check that the model is worth using."""
    per_unit = train[PRICE] / sizes(train, data.surface)
    usual = pd.Series(per_unit.median(), index=test.index)
    if data.place:
        by_place = per_unit.groupby(train[data.place]).median()
        usual = test[data.place].map(by_place).fillna(usual)
    return usual * sizes(test, data.surface)


def errors(actual, predicted):
    """The typical (median) error in %, and the average error in money."""
    difference = np.abs(predicted - actual)
    return {"typical": np.median(difference / actual), "average": difference.mean()}


def train_model(data):
    """Train and test a model. Returns everything the program needs to use it."""
    questions = make_questions(data)
    names = [q["name"] for q in questions]

    # Hide 20% of the homes from the model, so it can be tested on homes it has
    # never seen. This is the most important idea in machine learning.
    train, test = train_test_split(data.table, test_size=0.2, random_state=42)
    model = build_model(questions, len(train))
    model.fit(train[names], train[PRICE] / sizes(train, data.surface))
    predicted = model.predict(test[names]) * sizes(test, data.surface)

    # 8 out of 10 test homes had a real price between these two multiples of
    # the prediction. They are used to show a realistic price range.
    price_range = np.quantile(test[PRICE] / predicted, [0.1, 0.9])

    # The test is finished, so the final model can learn from every home.
    homes = data.table
    model = build_model(questions, len(homes))
    model.fit(homes[names], homes[PRICE] / sizes(homes, data.surface))

    return {
        "version": MODEL_VERSION,
        "title": data.title,
        "note": data.note,
        "currency": data.currency,
        "model": model,
        "questions": questions,
        "surface": data.surface,
        "price_range": price_range,
        "rows_in_file": data.rows_in_file,
        "homes": len(homes),
        "tested_on": len(test),
        "model_errors": errors(test[PRICE], predicted),
        "simple_errors": errors(test[PRICE], simple_guess(data, train, test)),
        "prices": summarize_prices(data),
    }


def summarize_prices(data):
    """The usual prices, overall and in the places with the most homes."""
    prices = data.table[PRICE]
    summary = {"overall": prices.quantile([0.1, 0.5, 0.9]).tolist()}
    if data.place:
        per_unit = prices / sizes(data.table, data.surface)
        homes = data.table.assign(per_unit=per_unit)
        places = homes.groupby(data.place).agg(
            homes=(PRICE, "size"), price=(PRICE, "median"), per_unit=("per_unit", "median")
        )
        summary["place"], summary["surface"] = data.place, data.surface
        summary["places"] = places.nlargest(15, "homes").sort_values(
            "per_unit", ascending=False
        )
    return summary


def model_path(name):
    return MODEL_FOLDER / f"{name.lower().replace(' ', '_')}.joblib"


def save_model(saved, name):
    MODEL_FOLDER.mkdir(exist_ok=True)
    joblib.dump(saved, model_path(name), compress=3)


def load_model(name):
    """Load a saved model, or return None if there isn't a usable one."""
    try:
        saved = joblib.load(model_path(name))
    except Exception:  # missing, damaged, or made by another version
        return None
    usable = isinstance(saved, dict) and saved.get("version") == MODEL_VERSION
    return saved if usable else None


def main():
    wanted = [name.lower() for name in sys.argv[1:]]
    known = [country.name.lower() for country in COUNTRIES]
    for name in wanted:
        if name not in known:
            raise SystemExit(f"Unknown country: {name}. Known: {', '.join(known)}")
    for country in COUNTRIES:
        if wanted and country.name.lower() not in wanted:
            continue
        try:
            saved = train_model(load_country(country))
        except DataError as error:
            print(error)
            continue
        save_model(saved, country.name)
        print(
            f"{country.name:<15} {saved['homes']:>7,} homes | typical error "
            f"{saved['model_errors']['typical']:.1%} "
            f"(without AI: {saved['simple_errors']['typical']:.1%})"
        )


if __name__ == "__main__":
    main()
