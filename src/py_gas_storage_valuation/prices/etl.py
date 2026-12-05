from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import polars as pl


def clean_raw_data(df: pl.DataFrame):
    df = df.filter(pl.col("ShortCode") == "G3BM").sort("TrdDate")
    df = df.filter(pl.col("Area") == "TTF")
    # drop useless columns
    df = df.drop(["Area", "Cmdty", "ProductType", "Currency", "UOM"])

    print(
        len(df.select(["TrdDate", "Maturity", "ExpiryDate", "InstrumentISIN"]))
    )
    print(
        sum(
            df.select(
                ["TrdDate", "Maturity", "ExpiryDate", "InstrumentISIN"]
            ).is_duplicated()
        )
    )
    df = (
        df.sort("Tm")
        .unique(
            subset=["TrdDate", "Maturity", "ExpiryDate", "InstrumentISIN"],
            keep="last",
        )
        .sort(["TrdDate", "Maturity"])
    )
    df = df.drop("InstrumentISIN")

    assert len(df.select(["TrdDate", "Maturity", "ExpiryDate"])) == len(
        df.select(["TrdDate", "Maturity", "ExpiryDate"]).unique()
    )

    return df


def to_features(df: pl.DataFrame):
    return df.with_columns(
        pl.col("TrdDate").str.to_date().alias("trading_date"),
        pl.col("Maturity").str.to_date("%Y%m").alias("delivery_month"),
    ).select(
        [
            "trading_date",
            pl.col("delivery_month").dt.year().alias("maturity_year"),
            pl.col("delivery_month").dt.month().alias("maturity_month"),
            pl.col("trading_date").dt.month().alias("trading_month"),
            (
                (
                    pl.col("delivery_month").dt.year()
                    - pl.col("trading_date").dt.year()
                )
                * 12
                + pl.col("delivery_month").dt.month()
                - pl.col("trading_date").dt.month()
            ).alias("months_to_delivery"),
            pl.col("Px").alias("settlement_price"),
        ]
    )


@dataclass(frozen=True)
class CalibrationPanel:
    """Aligned daily TTF observations and their calendar coordinates.

    ``values`` and the per-contract features have shape (dates, 12). Column
    ``k - 1`` is the contract delivering ``k`` calendar months after the
    trading date. ``quote_mask`` marks observed prices, whereas ``valid_mask``
    marks usable values (returns also require the preceding trading-day quote).
    Missing values are NaN; calendar features exist even for missing quotes.
    """

    kind: Literal["prices", "returns"]
    values: np.ndarray
    trading_dates: np.ndarray
    trading_month: np.ndarray
    tenors: np.ndarray
    delivery_year: np.ndarray
    delivery_month: np.ndarray
    days_to_delivery: np.ndarray
    quote_mask: np.ndarray
    valid_mask: np.ndarray


def to_calibration_panel(
    df: pl.DataFrame, *, kind: Literal["prices", "returns"] = "returns"
) -> CalibrationPanel:
    """Build a dated, 12-tenor panel from the cleaned feature DataFrame.

    Days to delivery are calendar days until the first day of the delivery
    month. Returns compare the *same fixed contract* on consecutive observed
    exchange trading dates, before restricting the output to 12 tenors. No
    return is fabricated when the preceding day's contract quote is missing.
    """
    if kind not in ("prices", "returns"):
        raise ValueError("kind must be 'prices' or 'returns'")

    dates = df.get_column("trading_date").unique().sort().to_list()
    date_index = {date: index for index, date in enumerate(dates)}
    shape = (len(dates), 12)
    values = np.full(shape, np.nan, dtype=np.float64)
    quote_mask = np.full(shape, False, dtype=bool)
    delivery_year = np.full(shape, 0, dtype=np.int16)
    delivery_month = np.full(shape, 0, dtype=np.int8)
    days_to_delivery = np.full(shape, 0, dtype=np.int32)

    for row, trading_day in enumerate(dates):
        for column in range(12):
            month_number = trading_day.year * 12 + trading_day.month + column
            year, month_index = divmod(month_number, 12)
            month = month_index + 1
            delivery_year[row, column] = year
            delivery_month[row, column] = month
            days_to_delivery[row, column] = (
                date(year, month, 1) - trading_day
            ).days

    quotes = {}
    for trading_day, year, month, tenor, price in df.select(
        "trading_date",
        "maturity_year",
        "maturity_month",
        "months_to_delivery",
        "settlement_price",
    ).iter_rows():
        key = (trading_day, year, month)
        if key in quotes:
            raise ValueError(f"duplicate quote for {key}")
        if price is None or not np.isfinite(price):
            raise ValueError(f"invalid settlement price for {key}")
        if tenor != (year - trading_day.year) * 12 + month - trading_day.month:
            raise ValueError(f"inconsistent months_to_delivery for {key}")
        quotes[key] = price

    for (trading_day, year, month), price in quotes.items():
        tenor = (year - trading_day.year) * 12 + month - trading_day.month
        if not 1 <= tenor <= 12:
            continue

        row = date_index[trading_day]
        quote_mask[row, tenor - 1] = True
        if kind == "prices":
            values[row, tenor - 1] = price
        elif row > 0:
            previous_price = quotes.get((dates[row - 1], year, month))
            if previous_price is not None:
                if price <= 0 or previous_price <= 0:
                    raise ValueError(
                        "log returns require positive settlement prices"
                    )
                values[row, tenor - 1] = np.log(price / previous_price)

    return CalibrationPanel(
        kind=kind,
        values=values,
        trading_dates=np.array(dates, dtype="datetime64[D]"),
        trading_month=np.array([day.month for day in dates], dtype=np.int8),
        tenors=np.arange(1, 13, dtype=np.int8),
        delivery_year=delivery_year,
        delivery_month=delivery_month,
        days_to_delivery=days_to_delivery,
        quote_mask=quote_mask,
        valid_mask=np.isfinite(values),
    )


def to_numpy_training_data(
    df: pl.DataFrame, *, kind: Literal["prices", "returns"] = "returns"
) -> np.ndarray:
    """Return only the panel's date-by-tenor price/return values."""
    return to_calibration_panel(df, kind=kind).values


def main():
    if not pl.read_parquet(
        "./data/ttf futures/settlement/ttf_futures.parquet"
    ).is_empty():
        print("Data already cleaned, skipping...")
        return

    df = pl.read_parquet("./data/ttf futures/settlement/ttf_futures.parquet")
    df = clean_raw_data(df)
    df = to_features(df)
    print(df.columns)
    df.write_parquet("./data/ttf futures/settlement/ttf_cleaned.parquet")


if __name__ == "__main__":
    main()
