"""Step 3: ask about a home, and estimate its price with a trained model."""

import difflib
import unicodedata

import numpy as np
import pandas as pd

from ui import ask, number_text, warn


def simplify(text):
    """Ignore capitals and accents, so "Grivița" matches "Grivita"."""
    letters = unicodedata.normalize("NFKD", text.replace("ł", "l").replace("Ł", "L"))
    return "".join(c for c in letters if not unicodedata.combining(c)).strip().lower()


def find_option(answer, options):
    """Find the option the user meant. Returns (option, suggestions)."""
    by_simple_name = {simplify(option): option for option in options}
    answer = simplify(answer)
    if answer in by_simple_name:
        return by_simple_name[answer], []
    similar = [name for name in by_simple_name if name.startswith(answer)]
    if len(similar) == 1:
        return by_simple_name[similar[0]], []
    similar += [name for name in by_simple_name if answer in name]
    similar += difflib.get_close_matches(answer, by_simple_name, n=5)
    return None, [by_simple_name[name] for name in dict.fromkeys(similar)][:10]


def ask_number(question):
    low, high = question["low"], question["high"]
    limits = f"{number_text(low)} to {number_text(high)}"
    while True:
        answer = ask(f"{question['name']} [{limits}]").replace(",", ".")
        if not answer:
            if question["required"]:
                warn("This one is needed.")
                continue
            return np.nan
        try:
            number = float(answer)
        except ValueError:
            number = np.nan
        if low <= number <= high:
            return number
        warn(f"Please type a number from {limits}, the range found in the data.")


def ask_option(question):
    options = question["options"]
    is_short = question["kind"] == "choice"
    hint = " / ".join(options) if is_short else "type ? for a list"
    while True:
        answer = ask(f"{question['name']} [{hint}]")
        if not answer:
            if question["required"]:
                warn("This one is needed.")
                continue
            return np.nan
        if answer == "?":
            warn(", ".join(options))
            continue
        option, suggestions = find_option(answer, options)
        if option is not None:
            if simplify(option) != simplify(answer):
                warn(f"Using {option}.")
            return option
        if suggestions:
            warn("Not found. Did you mean: " + ", ".join(suggestions) + "?")
        else:
            warn("Not found. Type ? to see all the options.")


def ask_about_home(questions):
    answers = {}
    for question in sorted(questions, key=lambda q: not q["required"]):
        ask_this = ask_number if question["kind"] == "number" else ask_option
        answers[question["name"]] = ask_this(question)
    return answers


def estimate_price(saved, answers):
    """Returns the estimated price, and the low and high end of a likely range."""
    # Mark the text columns as text, even when their answer was skipped.
    kinds = {
        q["name"]: "float" if q["kind"] == "number" else "str"
        for q in saved["questions"]
    }
    home = pd.DataFrame([answers])[list(kinds)].astype(kinds)
    price = saved["model"].predict(home)[0]
    if saved["surface"]:
        price *= answers[saved["surface"]]  # the model predicts the price per m2
    low, high = saved["price_range"]
    return price, price * low, price * high
