import pandas as pd


def first_look(df):
    """Return (shape, summary) where summary has one row per column of df."""
    summary = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(dt) for dt in df.dtypes],
        "missing": [int(df[col].isna().sum()) for col in df.columns],
        "unique": [int(df[col].nunique()) for col in df.columns]
    })
    return df.shape, summary
