"""House price predictor. Start here:

.venv\\Scripts\\python main.py
"""

import re
import sys
from pathlib import Path

import pandas as pd
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from countries import COUNTRIES
from housing_data import (
    IS_EXE,
    PLACE_WORDS,
    PRICE_WORDS,
    SIZE_WORDS,
    DataError,
    clean_own_data,
    guess_column,
    load_country,
    read_own_csv,
    reason_to_ignore,
)
from predict import ask_about_home, estimate_price
from train import load_model, save_model, train_model
from ui import GoBack, ask, console, menu, number_text, warn


def main():
    # Never crash on a letter that an old console can't show.
    sys.stdout.reconfigure(errors="replace")
    console.print(
        Panel(
            "Estimate what a home costs, using machine learning.\n"
            "[dim]Type back to leave a question, or press Ctrl+C to quit.[/]",
            title="[bold]House price predictor[/]",
            border_style="cyan",
            expand=False,
        )
    )
    options = [(country.name, country.covers) for country in COUNTRIES]
    options.append(("Another country", "with your own CSV file"))
    while (choice := menu("Choose a country", options, leave="Quit")) is not None:
        country_menu(COUNTRIES[choice] if choice < len(COUNTRIES) else None)
    console.print("Goodbye!")


def country_menu(country):
    """Choose between the built-in data and your own CSV file."""
    name = country.name if country else "Another country"
    own_name = f"own {name}"
    while True:
        options = []
        if country:
            options.append(("Default data", country.covers))
        options.append(("My own CSV file", "train a model on your own data"))
        last = load_model(own_name)
        if last:
            options.append(("My last CSV file", last["note"]))

        choice = menu(f"{name}: which data?", options)
        if choice is None:
            return
        try:
            picked = options[choice][0]
            if picked == "Default data":
                use_country(country)
            elif picked == "My own CSV file":
                saved = train_and_save(ask_for_own_data(country), own_name)
                model_menu(saved)
            else:
                model_menu(last)
        except GoBack:
            continue
        except DataError as error:
            warn(str(error))


def use_country(country, train_again=False):
    saved = None if train_again else load_model(country.name)
    if saved is None:
        with console.status(f"Getting the data for {country.name}..."):
            data = load_country(country)
        saved = train_and_save(data, country.name)
    # Training again only helps after changing the code, which an .exe can't do.
    if model_menu(saved, can_train_again=not IS_EXE) == "train again":
        use_country(country, train_again=True)


def train_and_save(data, name):
    with console.status(f"Training on {len(data.table):,} homes..."):
        saved = train_model(data)
        save_model(saved, name)
    return saved


# --- Using a trained model ----------------------------------------------------


def model_menu(saved, can_train_again=False):
    show_report(saved)
    options = [
        ("Estimate a price", "answer a few questions about a home"),
        ("See usual prices", "what homes in this data cost"),
    ]
    if can_train_again:
        options.append(("Train again", "after you change the code"))
    while True:
        choice = menu(saved["title"], options)
        if choice is None:
            return None
        if choice == 0:
            try:
                show_estimate(saved)
            except GoBack:
                pass
        elif choice == 1:
            show_usual_prices(saved)
        else:
            return "train again"


def show_report(saved):
    model, simple = saved["model_errors"], saved["simple_errors"]
    currency = escape(saved["currency"])
    console.print()
    console.print(
        Panel(
            f"Learned from {saved['homes']:,} homes ({escape(saved['note'])}).\n"
            f"Tested on {saved['tested_on']:,} homes it had never seen:\n"
            f"  Typical error  [bold green]{model['typical']:.1%}[/]"
            f"  [dim](a simple guess without AI: {simple['typical']:.1%})[/]\n"
            f"  Average error  [bold green]{model['average']:,.0f} {currency}[/]"
            f"  [dim](a simple guess without AI: {simple['average']:,.0f})[/]",
            title=f"[bold]{escape(saved['title'])}: how good is the model?[/]",
            border_style="green",
            expand=False,
        )
    )
    if model["typical"] >= simple["typical"]:
        warn("This model is no better than a simple guess, so don't rely on it.")
        warn("More homes or more useful columns would help.")


def show_estimate(saved):
    console.print("\n[dim]Press Enter to skip a question. More answers help.[/]")
    answers = ask_about_home(saved["questions"])
    price, low, high = estimate_price(saved, answers)
    currency = escape(saved["currency"])
    console.print()
    console.print(
        Panel(
            f"[bold green]{price:,.0f} {currency}[/]\n"
            f"Likely between {low:,.0f} and {high:,.0f} {currency}\n"
            f"[dim]Based on {escape(saved['note'])}.[/]",
            title="[bold]Estimated price[/]",
            border_style="green",
            expand=False,
        )
    )


def show_usual_prices(saved):
    prices, currency = saved["prices"], saved["currency"]
    low, middle, high = prices["overall"]
    console.print(
        f"\nHalf of the homes cost less than [bold green]{middle:,.0f} "
        f"{escape(currency)}[/]. Most cost between {low:,.0f} and {high:,.0f}."
    )
    if "places" not in prices:
        return
    table = Table(title="Places with the most homes", title_justify="left")
    table.add_column(escape(prices["place"]), style="bold")
    table.add_column("Homes", justify="right")
    table.add_column(f"Usual price ({escape(currency)})", justify="right")
    if prices["surface"]:
        table.add_column(f"Price / {escape(prices['surface'])}", justify="right")
    for place, row in prices["places"].iterrows():
        cells = [escape(place), f"{row['homes']:,.0f}", f"{row['price']:,.0f}"]
        if prices["surface"]:
            cells.append(f"{row['per_unit']:,.0f}")
        table.add_row(*cells)
    console.print(table)


# --- Your own CSV file --------------------------------------------------------


def ask_for_own_data(country):
    """Ask for a CSV file, and what its columns mean."""
    console.print(
        "\nYour file needs one row per home, column names in the first row, and a "
        "price column.\n[dim]Tip: drag the file into this window to paste its path.[/]"
    )
    while True:
        # Dragging a file into PowerShell can add & and quotes around the path.
        answer = ask("Path to the CSV file").lstrip("& ").strip("\"'")
        if answer:
            path = Path(answer).expanduser()
            try:
                df = read_own_csv(path)
                break
            except DataError as error:
                warn(str(error))

    console.print(f"\nFound {len(df):,} rows.")
    show_columns(df)
    numbers = list(df.select_dtypes("number").columns)
    if not numbers:
        raise DataError("None of the columns contain numbers, so there is no price.")
    price = ask_column("Which column is the price?", df, numbers, PRICE_WORDS)

    rest = [c for c in df.columns if reason_to_ignore(df, c) is None and c != price]
    sizes = [column for column in rest if column in numbers]
    size = ask_column("Which is the size of the home?", df, sizes, SIZE_WORDS, True)
    places = [column for column in rest if column != size]
    place = ask_column("Which is the city or area?", df, places, PLACE_WORDS, True)
    others = choose_other_columns(df, [c for c in df if c not in (price, size, place)])
    if not (size or place or others):
        raise DataError("The model needs at least one column besides the price.")

    return clean_own_data(
        df,
        price,
        size,
        place,
        others,
        currency=ask("Currency", default=country.currency if country else "EUR"),
        title=country.name if country else path.stem,
        note=f"your file {path.name}",
    )


def show_columns(df):
    table = Table()
    table.add_column("#", justify="right", style="cyan")
    table.add_column("Column", style="bold")
    table.add_column("Examples", style="dim")
    for number, column in enumerate(df.columns, start=1):
        values = df[column].dropna().unique()[:3]
        is_number = pd.api.types.is_numeric_dtype(df[column])
        examples = [number_text(v) if is_number else str(v)[:30] for v in values]
        table.add_row(str(number), escape(column), escape(", ".join(examples)))
    console.print(table)


def ask_column(question, df, allowed, words, optional=False):
    """Ask for a column by number or name, suggesting the most likely one."""
    if not allowed:
        return None
    guess = guess_column(allowed, words)
    hint = " (0 = none)" if optional else ""
    while True:
        answer = ask(question + hint, default=guess or ("0" if optional else ""))
        if optional and answer == "0":
            return None
        column = answer
        if answer not in df.columns and answer.isdecimal():
            if 1 <= int(answer) <= len(df.columns):
                column = df.columns[int(answer) - 1]
        if column in allowed:
            return column
        if column in df.columns:
            warn(f"{column} can't be used here.")
        else:
            warn("Please type a number or a name from the table.")


def choose_other_columns(df, columns):
    """Let the user switch the remaining columns on and off."""
    reasons = {column: reason_to_ignore(df, column) for column in columns}
    used = {column for column in columns if reasons[column] is None}
    while columns:
        table = Table(title="Other columns", title_justify="left")
        table.add_column("#", justify="right", style="cyan")
        table.add_column("Column", style="bold")
        table.add_column("Used?")
        for column in columns:
            reason = f" [dim]{reasons[column]}[/]" if reasons[column] else ""
            state = "[green]yes[/]" if column in used else "[red]no[/]"
            position = df.columns.get_loc(column) + 1
            table.add_row(str(position), escape(column), state + reason)
        console.print()
        console.print(table)
        answer = ask("Numbers to switch on or off (Enter = continue)")
        if not answer:
            break
        for number in re.findall(r"\d+", answer):
            position = int(number) - 1
            column = df.columns[position] if 0 <= position < len(df.columns) else None
            if column not in columns:
                warn(f"{number} is not in this table.")
            elif reasons[column] == "always the same":
                warn(f"{column} is always the same, so it can't help.")
            else:
                used ^= {column}
    return [column for column in columns if column in used]


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        console.print("\nGoodbye!")
    except Exception:
        if not IS_EXE:
            raise
        # The window closes when the program ends, so wait until it's been read.
        console.print_exception()
        console.input("\nSomething went wrong. Press Enter to close.")
