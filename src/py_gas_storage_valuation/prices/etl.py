import polars as pl


def clean_raw_data(df: pl.DataFrame):
    df = df.filter(pl.col("ShortCode") == "G3BM").sort("TrdDate")
    df = df.filter(pl.col("Area") == "TTF")
    # drop useless columns
    df = df.drop(
        ["Area", "Cmdty", "InstrumentISIN", "ProductType", "Currency", "UOM"]
    )
    print(len(df.select(["TrdDate", "Maturity", "ExpiryDate"])))
    print(
        len(df.select(["TrdDate", "Maturity", "ExpiryDate"]).is_duplicated())
    )

    return df


def main():
    df = pl.read_parquet("./data/ttf futures/settlement/ttf_futures.parquet")
    df = clean_raw_data(df)
    print(df.columns)


if __name__ == "__main__":
    main()
