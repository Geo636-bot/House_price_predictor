"""Step 2: train the model, test it, and save it.

Run with:  .venv\\Scripts\\python train.py
"""

from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import TransformedTargetRegressor, make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

from housing_data import FEATURES, NUMBER_FEATURES, TARGET, clean_data, load_raw_data

MODEL_PATH = Path(__file__).parent / "models" / "house_price_model.joblib"


def build_model():
    # Models only understand numbers, so the other columns are converted first.
    prepare = make_column_transformer(
        # Neighbourhood -> a number based on how expensive its flats are.
        (
            TargetEncoder(
                target_type="continuous",
                cv=KFold(5, shuffle=True, random_state=0),
            ),
            ["location_area"],
        ),
        # Partitioning and comfort -> one yes/no column for each option.
        # Missing answers are first replaced by the most common option.
        (
            make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(min_frequency=10, handle_unknown="infrequent_if_exist"),
            ),
            ["partitioning", "comfort"],
        ),
        # Missing numbers -> the middle value of that column.
        (SimpleImputer(strategy="median"), NUMBER_FEATURES),
    )

    # A random forest is 200 decision trees. Each learns from a slightly
    # different sample of flats, and their answers are averaged.
    forest = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        max_features=0.5,
        random_state=0,
        n_jobs=4,
    )

    # Learning log(price) makes a 10% error count the same for a cheap flat
    # as for an expensive one.
    return TransformedTargetRegressor(
        make_pipeline(prepare, forest), func=np.log, inverse_func=np.exp
    )


def simple_guess(train, test):
    """Estimate prices without AI: the neighbourhood's usual EUR/m2 x surface."""
    price_per_m2 = train[TARGET] / train["useful_surface"]
    by_area = price_per_m2.groupby(train["location_area"]).median()
    usual_price = test["location_area"].map(by_area).fillna(price_per_m2.median())
    return usual_price * test["useful_surface"]


def print_score(name, actual, predicted):
    average_error = mean_absolute_error(actual, predicted)
    typical_error = np.median(np.abs(predicted - actual) / actual)
    print(
        f"{name:<14} average error {average_error:>7,.0f} EUR | "
        f"typical error {typical_error:.1%} | R2 {r2_score(actual, predicted):.2f}"
    )


def main():
    raw = load_raw_data()
    flats = clean_data(raw)
    print(f"{len(raw):,} listings, {len(flats):,} left after cleaning\n")

    # Hide 20% of the flats from the model, so it can be tested on flats it has
    # never seen. This is the most important idea in machine learning.
    train, test = train_test_split(flats, test_size=0.2, random_state=42)

    model = build_model()
    model.fit(train[FEATURES], train[TARGET])
    predicted = model.predict(test[FEATURES])

    print(f"Tested on {len(test):,} flats the model has never seen:")
    print_score("Simple guess", test[TARGET], simple_guess(train, test))
    print_score("Random forest", test[TARGET], predicted)

    # 8 out of 10 test flats had a real price between these two multiples of
    # the prediction. predict.py uses them to show a realistic price range.
    low, high = np.quantile(test[TARGET] / predicted, [0.1, 0.9])

    # The test is finished, so the saved model can learn from every flat.
    model.fit(flats[FEATURES], flats[TARGET])
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "range": (low, high),
            "areas": sorted(flats["location_area"].unique()),
        },
        MODEL_PATH,
        compress=3,
    )
    print(f"\nSaved the model to {MODEL_PATH.relative_to(Path(__file__).parent)}")


if __name__ == "__main__":
    main()
