import pandas as pd


def select_orders(df, countries, low, high):
    """Return order_id, country, amount for the orders that pass the rule."""
    in_country = df["country"].isin(countries)
    amount_btw_or_vip = df["amount"].between(low, high) | df["vip"]

    return df.loc[in_country & amount_btw_or_vip, ["order_id", "country", "amount"]]
