"""Create the SQLite tables used to store articles and their passages."""

from pathlib import Path
import sqlite3


PROJECT_DIR = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_DIR / "search.db"


def main():
    # SQLite creates the database file if it does not already exist.
    with sqlite3.connect(DATABASE_PATH) as connection:
        # Enable this for every connection that writes related records.
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS articles (
                id INTEGER PRIMARY KEY,
                country TEXT NOT NULL UNIQUE,
                url TEXT NOT NULL,
                downloaded_at TEXT NOT NULL,
                split TEXT NOT NULL
                    CHECK (split IN ('development', 'test')),
                original_text TEXT NOT NULL,
                cleaned_text TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS passages (
                id INTEGER PRIMARY KEY,
                article_id INTEGER NOT NULL,
                position INTEGER NOT NULL CHECK (position >= 0),
                text TEXT NOT NULL,
                FOREIGN KEY (article_id) REFERENCES articles(id),
                UNIQUE (article_id, position)
            );
        """)

    print(f"Database ready: {DATABASE_PATH}")


if __name__ == "__main__":
    main()
