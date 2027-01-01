"""Split Dhaka's asking rent into the parts explained by the home and by location.

Fits hedonic, quantile, multilevel and machine learning models to the cleaned
listings, groups areas into submarkets, and measures affordability.
All tables are written to results/.
"""
import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.cluster import KMeans
from sklearn.compose import make_column_transformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from clean import ROOT, distinct_homes, load_listings
from map_units import assign_units

RESULTS = ROOT / "results"
SEED = 42
N_GROUPS = 3  # two groups score slightly higher, but three separate the middle tier
MIN_ADS = 30  # smallest area reported on its own
MIN_MAP_ADS = 15  # smallest thana coloured on the map
STANDARD = {"sqft": 1200, "beds": 3, "baths": 2}
INCOMES = [20_000, 30_000, 45_757, 60_000, 80_000, 100_000, 150_000]
HOME_TERMS = "log_sqft + beds + baths + duplex + furnished"
NUMERIC = ["log_sqft", "beds", "baths", "duplex", "furnished"]


def ols(formula, df):
    """OLS with standard errors clustered by area."""
    codes = df["area"].astype("category").cat.codes
    return smf.ols(formula, df).fit(cov_type="cluster", cov_kwds={"groups": codes})


def variance_shares(df):
    """R2 of each block alone and together, and its average (Shapley) share."""
    home = smf.ols(f"log_rent ~ {HOME_TERMS}", df).fit().rsquared
    area = smf.ols("log_rent ~ C(area)", df).fit().rsquared
    both = smf.ols(f"log_rent ~ {HOME_TERMS} + C(area)", df).fit().rsquared
    return {
        "r2_home_only": home,
        "r2_area_only": area,
        "r2_both": both,
        "area_adds_after_home": both - home,
        "home_adds_after_area": both - area,
        "shapley_home": (home + both - area) / 2,
        "shapley_area": (area + both - home) / 2,
    }


def area_premiums(df, min_ads=MIN_ADS):
    """Rent gap of each area from the average listing, for the same home."""
    data = df.copy()
    counts = data["area"].value_counts()
    data["zone"] = data["area"].where(data["area"].map(counts) >= min_ads, "Other areas")
    # Robust (HC1) errors: clustering by area cannot measure error in the area effects themselves.
    robust = smf.ols(f"log_rent ~ 0 + C(zone) + {HOME_TERMS}", data).fit(cov_type="HC1")
    names = [n for n in robust.params.index if n.startswith("C(zone)")]
    zones = [n[len("C(zone)["):-1] for n in names]
    share = data["zone"].value_counts(normalize=True).reindex(zones).to_numpy()
    beta = robust.params[names].to_numpy()
    cov = robust.cov_params().loc[names, names].to_numpy()
    contrast = np.eye(len(zones)) - share
    gap = contrast @ beta
    se = np.sqrt(np.diag(contrast @ cov @ contrast.T))
    x = {"log_sqft": np.log(STANDARD["sqft"]), "beds": STANDARD["beds"], "baths": STANDARD["baths"]}
    base = sum(robust.params[k] * v for k, v in x.items())
    out = pd.DataFrame(
        {
            "area": zones,
            "ads": data["zone"].value_counts().reindex(zones).to_numpy(),
            "median_rent": data.groupby("zone")["rent"].median().reindex(zones).to_numpy(),
            "median_sqft": data.groupby("zone")["sqft"].median().reindex(zones).to_numpy(),
            "median_rent_per_sqft": data.groupby("zone")["rent_per_sqft"].median().reindex(zones).to_numpy(),
            "log_gap": gap,
            "gap_pct": 100 * np.expm1(gap),
            "gap_low": 100 * np.expm1(gap - 1.96 * se),
            "gap_high": 100 * np.expm1(gap + 1.96 * se),
            "standard_home_rent": np.exp(beta + base),
        }
    )
    return out.sort_values("gap_pct", ascending=False).reset_index(drop=True)


def same_size_check(df):
    """Area gaps using only 1,000 to 1,600 sq ft homes, a size every area has."""
    mid = area_premiums(df[df["sqft"].between(1000, 1600)].assign(
        area=lambda d: d["area"].where(d.groupby("area")["area"].transform("size") >= 10, "Other areas")
    ), min_ads=10)
    return mid[["area", "ads", "median_rent", "gap_pct", "gap_low", "gap_high", "standard_home_rent"]]


def map_gaps(df):
    """The same rent gaps, by thana, for the map."""
    placed = df.assign(area=assign_units(df)).dropna(subset=["area"])
    return area_premiums(placed, min_ads=MIN_MAP_ADS), len(placed)


def quantile_effects(df):
    rows = []
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        fit = smf.quantreg(f"log_rent ~ {HOME_TERMS} + C(area)", df).fit(q=q, max_iter=5000)
        low, high = fit.conf_int().loc["log_sqft"]
        rows.append({"quantile": q, "size_elasticity": fit.params["log_sqft"], "low": low, "high": high})
    return pd.DataFrame(rows)


def multilevel(df):
    fit = smf.mixedlm(f"log_rent ~ {HOME_TERMS}", df, groups=df["area"]).fit(reml=True)
    between, within = float(fit.cov_re.iloc[0, 0]), float(fit.scale)
    return {"between_area_var": between, "within_area_var": within, "icc": between / (between + within)}


def models():
    onehot = make_column_transformer(
        (StandardScaler(), NUMERIC), (OneHotEncoder(handle_unknown="ignore"), ["area"])
    )
    ordinal = lambda: make_column_transformer(
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["area"]),
        remainder="passthrough",
    )
    return {
        "Linear (ridge)": make_pipeline(onehot, Ridge(alpha=1.0)),
        "Random forest": make_pipeline(
            ordinal(), RandomForestRegressor(300, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=SEED)
        ),
        "Gradient boosting": make_pipeline(
            ordinal(),
            HistGradientBoostingRegressor(
                learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=15,
                categorical_features=[0], random_state=SEED,
            ),
        ),
    }


def score(y, pred):
    rent, est = np.exp(y), np.exp(pred)
    return {
        "r2_log": 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "mae_taka": np.abs(rent - est).mean(),
        "median_ape_pct": 100 * np.median(np.abs(rent - est) / rent),
    }


def cross_validate(df, splits, test):
    x, y = df[NUMERIC + ["area"]], df["log_rent"].to_numpy()
    rows = []
    for name, model in models().items():
        pred = np.full(len(df), np.nan)
        for train, held in splits:
            pred[held] = model.fit(x.iloc[train], y[train]).predict(x.iloc[held])
        ok = ~np.isnan(pred)
        rows.append({"test": test, "model": name, "n_tested": int(ok.sum()), **score(y[ok], pred[ok])})
    return rows


def prediction_tests(listings, homes):
    """The same models under easier and harder tests."""
    kfold = KFold(5, shuffle=True, random_state=SEED)
    rows = cross_validate(listings, list(kfold.split(listings)), "Repeated adverts kept")
    rows += cross_validate(homes, list(kfold.split(homes)), "Distinct homes")
    # Homes in the same address with the same size and rooms stay in one fold.
    twins = homes.groupby(["address", "sqft", "beds", "baths"]).ngroup()
    rows += cross_validate(homes, list(GroupKFold(5).split(homes, groups=twins)), "Look-alike homes kept together")
    late = homes["updated"] >= "2023-01-01"
    split = [(np.flatnonzero(~late), np.flatnonzero(late))]
    rows += cross_validate(homes, split, "Newest adverts (2023)")
    rows += cross_validate(homes, list(GroupKFold(10).split(homes, groups=homes["area"])), "Areas never seen")
    return pd.DataFrame(rows)


def submarkets(premiums, homes):
    """PCA and k-means on area summaries. Descriptive only."""
    areas = premiums[premiums["area"] != "Other areas"].copy()
    grouped = homes.groupby("area")
    areas["share_large"] = areas["area"].map(grouped["sqft"].apply(lambda s: (s >= 2000).mean()))
    areas["rent_spread"] = areas["area"].map(grouped["log_rent"].std())
    areas["log_median_sqft"] = np.log(areas["median_sqft"])
    z = StandardScaler().fit_transform(areas[["log_gap", "log_median_sqft", "share_large", "rent_spread"]])
    pca = PCA().fit(z)
    areas[["pc1", "pc2"]] = pca.transform(z)[:, :2]
    fits = {k: KMeans(k, n_init=50, random_state=SEED).fit(z) for k in range(2, 7)}
    silhouettes = {k: float(silhouette_score(z, m.labels_)) for k, m in fits.items()}
    k = N_GROUPS
    order = areas.groupby(fits[k].labels_)["gap_pct"].mean().sort_values().index
    areas["submarket"] = pd.Series(fits[k].labels_, index=areas.index).map({c: i + 1 for i, c in enumerate(order)})
    return areas, {"k": k, "silhouette": silhouettes, "pca_variance": pca.explained_variance_ratio_.tolist()}


def affordability(homes, premiums):
    """Share of listed homes whose rent is at most 30% of a monthly income."""
    zones = premiums.loc[premiums["area"] != "Other areas", "area"]
    rows = []
    for income in INCOMES:
        ok = homes["rent"] <= 0.3 * income
        family = ok & (homes["beds"] >= 3)
        rows.append({"area": "All Dhaka", "income": income, "share_pct": 100 * ok.mean(),
                     "share_3bed_pct": 100 * family.sum() / (homes["beds"] >= 3).sum()})
        for z in zones:
            rows.append({"area": z, "income": income, "share_pct": 100 * ok[homes["area"] == z].mean()})
    return pd.DataFrame(rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    listings = load_listings()
    homes = distinct_homes(listings)
    recent = homes[homes["updated"] >= "2022-03-01"]

    steps = {
        "Size only": "log_rent ~ log_sqft",
        "Size and rooms": f"log_rent ~ {HOME_TERMS}",
        "Size, rooms and area": f"log_rent ~ {HOME_TERMS} + C(area)",
        "Plus quarter of last update": f"log_rent ~ {HOME_TERMS} + C(area) + C(quarter)",
    }
    homes["quarter"] = homes["updated"].dt.to_period("Q").astype(str)
    coefs = []
    for name, formula in steps.items():
        fit = ols(formula, homes)
        for term in NUMERIC:
            if term in fit.params:
                low, high = fit.conf_int().loc[term]
                coefs.append({"model": name, "term": term, "coef": fit.params[term], "low": low, "high": high,
                              "r2": fit.rsquared, "n": int(fit.nobs)})
    pd.DataFrame(coefs).to_csv(RESULTS / "hedonic_coefficients.csv", index=False)

    premiums = area_premiums(homes)
    premiums.to_csv(RESULTS / "area_premiums.csv", index=False)
    same_size_check(homes).to_csv(RESULTS / "area_premiums_same_size.csv", index=False)
    gaps, n_mapped = map_gaps(homes)
    gaps.to_csv(RESULTS / "map_gaps.csv", index=False)
    quantile_effects(homes).to_csv(RESULTS / "quantile_size_effect.csv", index=False)
    prediction_tests(listings, homes).to_csv(RESULTS / "prediction_tests.csv", index=False)
    areas, cluster_info = submarkets(premiums, homes)
    areas.to_csv(RESULTS / "submarkets.csv", index=False)
    affordability(homes, premiums).to_csv(RESULTS / "affordability.csv", index=False)

    check = {
        "all_adverts": variance_shares(listings),
        "last_12_months": variance_shares(recent),
        "without_diplomatic_zone": variance_shares(
            homes[~homes["area"].isin(["Gulshan", "Banani", "Baridhara"])]
        ),
    }
    summary = {
        "n_adverts": len(listings),
        "n_homes": len(homes),
        "n_areas": int(homes["area"].nunique()),
        "first_update": str(homes["updated"].min().date()),
        "last_update": str(homes["updated"].max().date()),
        "median_rent": float(homes["rent"].median()),
        "median_sqft": float(homes["sqft"].median()),
        "n_mapped": n_mapped,
        "variance": variance_shares(homes),
        "robustness": check,
        "multilevel": multilevel(homes),
        "submarkets": cluster_info,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
