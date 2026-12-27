"""Clean the Bproperty listings and keep distinct Dhaka homes for rent."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "property_listing_data_in_Bangladesh.csv"
OUT = ROOT / "data" / "dhaka_rent_clean.csv"
UNITS = {"Thousand": 1_000, "Lakh": 100_000}
HOME = ["address", "sqft", "beds", "baths", "rent"]


def number(text: pd.Series) -> pd.Series:
    return pd.to_numeric(text.str.replace(",", "").str.extract(r"([\d.]+)")[0])


def load_listings() -> pd.DataFrame:
    """All Dhaka flats and duplexes, one row per advert."""
    raw = pd.read_csv(RAW)
    parts = raw["adress"].str.split(",")
    df = pd.DataFrame(
        {
            "title": raw["title"].str.strip(),
            "address": raw["adress"].str.strip(),
            "city": parts.str[-1].str.strip(),
            "area": parts.str[-2].str.strip(),
            "type": raw["type"],
            "sqft": number(raw["area"]),
            "beds": number(raw["beds"]),
            "baths": number(raw["bath"]),
            "rent": number(raw["price"]) * raw["price"].str.split().str[1].map(UNITS),
            "updated": pd.to_datetime(raw["lastUpdated"]),
        }
    )
    # Addresses that say only "Dhaka" have no area, so they cannot be used.
    df = df[(df["city"] == "Dhaka") & (df["type"] != "Building") & df["area"].notna()].copy()
    df["rent_per_sqft"] = df["rent"] / df["sqft"]
    # One Dhanmondi advert asks Tk 9.24 lakh for 1,700 sq ft, over 500 Tk per sq ft.
    df = df[df["rent_per_sqft"] <= 300]
    # A few adverts filed under apartments are for offices.
    df = df[~df["title"].str.contains("office space|rental office", case=False)]
    df["duplex"] = (df["type"] == "Duplex").astype(int)
    df["furnished"] = df["title"].str.contains("furnished", case=False).astype(int)
    df["log_rent"] = np.log(df["rent"])
    df["log_sqft"] = np.log(df["sqft"])
    return df.drop(columns="city").reset_index(drop=True)


def distinct_homes(listings: pd.DataFrame) -> pd.DataFrame:
    """Keep the newest advert when address, size, rooms and rent all match."""
    return (
        listings.sort_values("updated", ascending=False, kind="stable")
        .drop_duplicates(HOME)
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    listings = load_listings()
    homes = distinct_homes(listings)
    homes.to_csv(OUT, index=False)
    print(f"{len(listings):,} Dhaka adverts, {len(homes):,} distinct, {homes['area'].nunique()} areas")
