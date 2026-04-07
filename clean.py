import io
import re
import warnings
import pandas as pd
from dateutil import parser as dateparser

INPUT = "data/messy_sales.csv"
OUTPUT = "data/cleaned_sales.csv"
EXPECTED_COLUMNS = {"date", "customer_id", "product", "amount", "region"}

# Matches "Mon DD, YYYY" — removes the comma so CSV parsing treats it as one field
_MONTH_DATE_RE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2},\s*(\d{4})\b"
)


def preprocess_raw(text: str) -> str:
    """Remove commas embedded inside 'Mon DD, YYYY' date strings."""
    return _MONTH_DATE_RE.sub(lambda m: m.group(0).replace(",", ""), text)


def validate_columns(df: pd.DataFrame):
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing expected columns: {missing}")


def parse_date(val) -> tuple[str | None, bool]:
    """Return (parsed_date_str, had_error). Unparseable values return (None, True)."""
    if pd.isna(val):
        return None, False
    try:
        return dateparser.parse(str(val)).strftime("%Y-%m-%d"), False
    except (ValueError, OverflowError):
        return None, True


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    stats = {}
    stats["rows_in"] = len(df)

    # Normalize whitespace and blank strings to NaN — do this before dedup
    str_cols = df.select_dtypes(include="str").columns
    df[str_cols] = df[str_cols].apply(lambda col: col.str.strip())
    df = df.apply(lambda col: col.map(
        lambda v: None if isinstance(v, str) and v.strip() == "" else v
    ))

    # Normalize dates — keep row, set null and warn on parse failure
    unparseable = []
    parsed_dates = []
    for i, val in enumerate(df["date"]):
        result, errored = parse_date(val)
        parsed_dates.append(result)
        if errored:
            unparseable.append((i, val))
    df["date"] = parsed_dates

    if unparseable:
        for idx, val in unparseable:
            warnings.warn(f"Row {idx}: could not parse date '{val}' — set to null")
    stats["unparseable_dates"] = len(unparseable)

    # Drop exact duplicates after normalization
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    stats["duplicates_removed"] = before_dedup - len(df)

    stats["rows_out"] = len(df)
    stats["nulls_per_column"] = df.isna().sum().to_dict()
    return df, stats


def report(stats: dict):
    print("=== Cleaning Summary ===")
    print(f"  Rows in:             {stats['rows_in']}")
    print(f"  Duplicates removed:  {stats['duplicates_removed']}")
    print(f"  Unparseable dates:   {stats['unparseable_dates']}")
    print(f"  Rows out:            {stats['rows_out']}")
    print("  Nulls per column:")
    for col, count in stats["nulls_per_column"].items():
        print(f"    {col}: {count}")


def main():
    with open(INPUT) as f:
        raw = preprocess_raw(f.read())

    df = pd.read_csv(io.StringIO(raw))
    validate_columns(df)

    cleaned, stats = clean(df)
    cleaned.to_csv(OUTPUT, index=False)
    report(stats)
    print(f"\nSaved to {OUTPUT}")


if __name__ == "__main__":
    main()
