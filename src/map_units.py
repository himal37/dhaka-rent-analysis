"""Match listing neighbourhoods to thanas (police station areas) for the map.

Run with the path to the U.S. Census Bureau geodatabase to rebuild the boundary file:
    python src/map_units.py Bangladesh.gdb
Source: data.humdata.org/dataset/bangladesh-subnational-boundaries-and-tabular-data (CC BY)
"""
import sys

import geopandas as gpd
import pandas as pd

from clean import ROOT

BOUNDARIES = ROOT / "data" / "dhaka_map_units.geojson"

# Boundaries are from 2011. Thanas are merged where one listing name covers several.
THANAS = {
    "MIRPUR": "Mirpur", "PALLABI": "Mirpur", "SHAH ALI": "Mirpur", "DARUS SALAM": "Mirpur", "KAFRUL": "Mirpur",
    "ADABOR": "Mohammadpur", "MOHAMMADPUR": "Mohammadpur",
    "SHER-E-BANGLA NAGAR": "Agargaon", "UTTARA": "Uttara", "TURAG": "Turag", "DAKSHINKHAN": "Dakshin Khan",
    "UTTAR KHAN": "Uttar Khan", "KHILKHET": "Khilkhet", "BIMAN BANDAR": "Airport", "CANTONMENT": "Cantonment",
    "BADDA": "Badda", "GULSHAN": "Gulshan", "RAMPURA": "Rampura", "KHILGAON": "Khilgaon", "TEJGAON": "Tejgaon",
    "TEJGAON IND. AREA": "Tejgaon Industrial", "DHANMONDI": "Dhanmondi", "KALABAGAN": "Kalabagan",
    "HAZARIBAGH": "Hazaribag", "RAMNA": "Ramna", "MOTIJHEEL": "Motijheel", "PALTAN": "Paltan",
    "SABUJBAGHTHANA": "Sabujbagh", "SHAHBAGH": "Shahbagh", "NEW MARKETTHANA": "New Market", "LALBAGH": "Lalbagh",
    "KAMRANGIR CHAR": "Kamrangir Char", "CHAK BAZAR": "Chak Bazar", "BANGSHAL": "Bangshal", "KOTWALI": "Kotwali",
    "SUTRAPUR": "Sutrapur", "GENDARIA": "Gendaria", "SHYAMPUR": "Shyampur", "KADAMTALI": "Kadamtali",
    "JATRABARI": "Jatrabari", "DEMRA": "Demra",
}
BASHUNDHARA = ["BHATARA", "WARD NO-17 (PART)"]  # parts of Badda thana that hold Bashundhara R-A
OUTER = ["BERAID", "SATARKUL", "DUMNI", "NASIRABAD"]  # mostly rural in 2011, kept grey

AREAS = {
    "Mirpur": "Mirpur", "Ibrahimpur": "Mirpur", "Kafrul": "Mirpur", "Kachukhet": "Mirpur",
    "Mohammadpur": "Mohammadpur", "Adabor": "Mohammadpur", "Shyamoli": "Mohammadpur", "Lalmatia": "Mohammadpur",
    "Agargaon": "Agargaon", "Taltola": "Agargaon", "Uttara": "Uttara", "Turag": "Turag",
    "Dakshin Khan": "Dakshin Khan", "Uttar Khan": "Uttar Khan", "Khilkhet": "Khilkhet", "Nikunja": "Khilkhet",
    "Cantonment": "Cantonment", "Bashundhara R-A": "Bashundhara", "Badda": "Badda", "Aftab Nagar": "Badda",
    "Gulshan": "Gulshan", "Banani": "Gulshan", "Baridhara": "Gulshan", "Niketan": "Gulshan",
    "Mohakhali": "Gulshan", "Kalachandpur": "Gulshan", "Rampura": "Rampura", "Banasree": "Rampura",
    "Khilgaon": "Khilgaon", "Tejgaon": "Tejgaon", "Dhanmondi": "Dhanmondi", "Kalabagan": "Kalabagan",
    "Kathalbagan": "Kalabagan", "Hazaribag": "Hazaribag", "Maghbazar": "Ramna", "Eskaton": "Ramna",
    "Shiddheswari": "Ramna", "Motijheel": "Motijheel", "Shahjahanpur": "Motijheel",
    "North Shahjahanpur": "Motijheel", "Shantinagar": "Paltan", "Lalbagh": "Lalbagh", "Sutrapur": "Sutrapur",
    "Bashabo": "Sabujbagh",
}


def assign_units(homes: pd.DataFrame) -> pd.Series:
    """Map unit for each home. Areas that do not fit one thana, such as the DOHS, stay empty."""
    unit = homes["area"].map(AREAS)
    unit[homes["address"].str.contains(r"Sector 1[5-8],", regex=True) & (homes["area"] == "Uttara")] = "Turag"
    unit[homes["address"].str.contains("South Banasree")] = "Khilgaon"
    unit[homes["address"].str.contains("Vatara|Nurer Chala|Solmaid|Natun Bazar")] = "Bashundhara"
    unit[homes["address"].str.contains("Tejgaon Industrial")] = "Tejgaon Industrial"
    return unit


def build(gdb: str) -> None:
    parts = gpd.read_file(gdb, layer="BD_GEOG_ADM4_2011_uscb_202107")
    parts = parts[(parts["ADM2_NAME"] == "DHAKA") & parts["ADM3_NAME"].isin(THANAS)].copy()
    parts["unit"] = parts["ADM3_NAME"].map(THANAS)
    in_badda = (parts["ADM3_NAME"] == "BADDA") & parts["AREA_NAME"].isin(BASHUNDHARA)
    parts.loc[in_badda, "unit"] = "Bashundhara"
    parts.loc[parts["AREA_NAME"].isin(OUTER), "unit"] = "Outer unions"
    units = parts.to_crs(32646)[["unit", "geometry"]].dissolve("unit").reset_index()
    units["geometry"] = units.geometry.simplify_coverage(15)
    units.to_crs(4326).to_file(BOUNDARIES, driver="GeoJSON", COORDINATE_PRECISION=5)


if __name__ == "__main__":
    build(sys.argv[1])
