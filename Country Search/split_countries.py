"""Create a reproducible 40/10 country split from countries.txt."""

from pathlib import Path
import random


SEED = 42
PROJECT_DIR = Path(__file__).resolve().parent


def main():
    countries = (PROJECT_DIR / "countries.txt").read_text(
        encoding="utf-8"
    ).splitlines()

    if len(countries) != 50 or len(set(countries)) != 50:
        raise ValueError("countries.txt must contain exactly 50 unique countries.")
    if any(not country or country != country.strip() for country in countries):
        raise ValueError("Use one country per line without surrounding whitespace.")

    random.Random(SEED).shuffle(countries)
    development = countries[:40]
    test = countries[40:]

    for filename, names in (
        ("development_countries.txt", development),
        ("test_countries.txt", test),
    ):
        (PROJECT_DIR / filename).write_text(
            "\n".join(names) + "\n", encoding="utf-8"
        )

    print(f"Saved 40 development countries and 10 test countries (seed {SEED}).")


if __name__ == "__main__":
    main()
