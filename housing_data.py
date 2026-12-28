"""Step 1: get the data and clean it.

Both the built-in data and your own CSV files end up as a HomeData object, so
the rest of the program doesn't need to know where the data came from.
"""

import io
import os
import re
import sys
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

IS_EXE = getattr(sys, "frozen", False)  # running as HousePricePredictor.exe?
if IS_EXE:
    # The .exe runs from a temporary folder that is deleted when it closes, so
    # downloads and models are kept in the user's own app folder instead.
    SAVE_FOLDER = Path(os.environ["LOCALAPPDATA"]) / "HousePricePredictor"
else:
    SAVE_FOLDER = Path(__file__).parent
DATA_FOLDER = SAVE_FOLDER / "data"
PRICE = "__price__"  # what the price column is called after cleaning
MAX_ROWS = 100_000  # bigger files are sampled, to keep training quick
MIN_ROWS = 100  # with fewer homes than this there is too little to learn from


class DataError(Exception):
    """A problem with the data, with a message meant for the user."""


@dataclass
class HomeData:
    title: str
    note: str
    currency: str
    table: pd.DataFrame  # one row per home: the price and one column per question
    rows_in_file: int
    place: str | None = None
    surface: str | None = None
    required: list[str] = field(default_factory=list)


def tidy(df):
    """Show 0/1 and true/false columns as no/yes, and limit the size."""
    df = df.copy()
    for column in df.columns.drop(PRICE):
        values = {str(value).lower() for value in df[column].dropna().unique()}
        if values <= {"0", "1", "0.0", "1.0"} or values <= {"true", "false"}:
            text = df[column].astype("str").str.lower()
            answers = {"0": "no", "0.0": "no", "false": "no"}
            answers |= {"1": "yes", "1.0": "yes", "true": "yes"}
            df[column] = text.map(answers)
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=0)
    return df.reset_index(drop=True)


# --- Built-in data ------------------------------------------------------------


def load_country(country):
    """Read a built-in dataset, downloading it the first time, and clean it."""
    path = DATA_FOLDER / country.csv_name
    if not path.exists():
        download(country, path)
    df = pd.read_csv(path, low_memory=False)
    rows_in_file = len(df)

    if country.fix:
        df = country.fix(df)
    # Impossible values, such as a building from the year 8170, become blank.
    for column, (low, high) in country.limits.items():
        df = df.assign(**{column: df[column].where(df[column].between(low, high))})
    # Drop homes with an impossible price, such as a flat for 350 EUR.
    df = df[(df[country.price] / df[country.surface]).between(*country.price_per_unit)]
    # The same home is often advertised several times. If one copy is used for
    # training and another for testing, the model has already seen the answer
    # and its score looks better than it really is.
    df = df.drop_duplicates(country.same_home, keep="last")

    names = country.columns
    df = df[[country.price, *names]].rename(columns={country.price: PRICE, **names})
    return HomeData(
        title=country.name,
        note=country.covers,
        currency=country.currency,
        table=tidy(df),
        rows_in_file=rows_in_file,
        place=names[country.place],
        surface=names[country.surface],
        required=[names[column] for column in country.required],
    )


def download(country, path):
    url = (
        f"https://www.kaggle.com/api/v1/datasets/download/{country.dataset}"
        f"?datasetVersionNumber={country.version}"
    )
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        content = archive.read(country.csv_name)
    except (OSError, zipfile.BadZipFile, KeyError) as error:
        raise DataError(
            f"Could not download the data for {country.name} ({error}). "
            "Check your internet connection and try again."
        ) from error
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


# --- Your own CSV files -------------------------------------------------------

PRICE_WORDS = r"price|pre[tțţ]|cena|precio|preis|prix|pre[cç]o|prezzo|fiyat"
SIZE_WORDS = r"surface|area|size|sq|m2|m²|suprafa|superfic|powierzchnia|fläche|metre"
PLACE_WORDS = (
    r"city|town|neighbo|district|suburb|location|place|region|county|zip|post"
    r"|zona|zone|cartier|sector|ora[sșş]|jude[tțţ]|localitate|miasto|ciudad"
)
ID_WORDS = r"(?i:^(id|index|unnamed.*|url|link|.*[_ ]id|.*date.*)$)|[a-z]Id$"
POSTCODE_WORDS = r"zip|postcode|postal|cod_?postal"
UNITS = r"\s|€|\$|£|\b(?:eur|euro|ron|lei|usd|gbp|pln|aud|m2|m²|mp|sqm|sqft)\b"


def read_own_csv(path):
    """Read a CSV file saved by any program, such as Excel."""
    try:
        content = Path(path).read_bytes()
    except OSError as error:
        raise DataError(f"Could not open the file: {error.strerror}.") from error
    for encoding in ["utf-8-sig", "cp1250", "latin-1"]:
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    # Some programs separate the columns with ";" instead of ",".
    first_line = text.lstrip().split("\n", 1)[0]
    separator = max(",;\t|", key=first_line.count)
    try:
        df = pd.read_csv(io.StringIO(text), sep=separator, dtype="str")
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise DataError("This doesn't look like a CSV file.") from error
    if len(df.columns) < 2:
        raise DataError("The file needs a price column and at least one other column.")

    df.columns = [str(column).strip() for column in df.columns]
    for column in df.columns:
        if not re.search(POSTCODE_WORDS, column, re.IGNORECASE):
            # "120.000" is 120 thousand in most of Europe, but 120 elsewhere.
            # Files with ";" are European, and no price has 3 decimals.
            is_price = re.search(PRICE_WORDS, column, re.IGNORECASE)
            thousands = [".", ","] if is_price else ["."] if separator == ";" else [","]
            df[column] = to_numbers(df[column], thousands)
    return df


def to_numbers(column, thousands):
    """Turn text like "120,000 EUR" into 120000. Real text is left alone."""
    text = column.str.lower().str.replace(UNITS, "", regex=True)
    for separator in thousands:
        # Remove it only if it's always followed by groups of 3 digits.
        with_separator = text[text.str.contains(separator, regex=False, na=False)]
        grouped = rf"-?[1-9]\d{{0,2}}(\{separator}\d{{3}})+([.,]\d+)?"
        if with_separator.str.fullmatch(grouped).all():
            text = text.str.replace(separator, "", regex=False)
    numbers = pd.to_numeric(text.str.replace(",", ".", regex=False), errors="coerce")

    filled_in = column.notna().sum()
    is_number = filled_in > 0 and numbers.notna().sum() >= 0.9 * filled_in
    return numbers if is_number else column


def guess_column(columns, words):
    """Pick the column whose name fits best, or None."""
    matches = [c for c in columns if re.search(words, c, re.IGNORECASE)]

    # Prefer "Price [EUR]" to "Price/m2", and then the shortest name.
    def how_bad(column):
        return bool(re.search(r"/|per|m2|m²|sq", column, re.IGNORECASE)), len(column)

    return min(matches, key=how_bad, default=None)


def reason_to_ignore(df, column):
    """Say why a column can't help the model, or None if it can."""
    values = df[column].dropna()
    if values.nunique() < 2:
        return "always the same"
    if re.search(PRICE_WORDS, column, re.IGNORECASE):
        return "gives the price away"
    if re.search(ID_WORDS, column):
        return "an ID, link or date"
    is_text = not pd.api.types.is_numeric_dtype(values)
    if is_text and values.nunique() > max(50, len(values) / 2):
        return "different for almost every home"
    return None


def clean_own_data(df, price, surface, place, others, currency, title, note):
    """Turn your CSV file into data the model can learn from."""
    required = [column for column in [place, surface] if column]
    table = df[[price, *required, *others]].rename(columns={price: PRICE})
    table = table[table[PRICE] > 0]
    if surface:
        table = table[table[surface] > 0]
    if place and pd.api.types.is_numeric_dtype(table[place]):
        # "Sector 3" is a name, not a quantity, so treat it as text.
        table[place] = table[place].map("{:.10g}".format, na_action="ignore")
    # Drop prices that are 30 times lower or higher than usual: likely typos.
    usual_price = table[PRICE].median()
    table = table[table[PRICE].between(usual_price / 30, usual_price * 30)]
    table = table.drop_duplicates().dropna(axis="columns", how="all")
    if len(table) < MIN_ROWS:
        raise DataError(
            f"Only {len(table)} usable homes were found. At least {MIN_ROWS} are "
            "needed, and a few thousand is much better."
        )
    return HomeData(
        title=title,
        note=note,
        currency=currency,
        table=tidy(table),
        rows_in_file=len(df),
        place=place,
        surface=surface,
        required=required,
    )
