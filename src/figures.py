"""Draw the README figures from the tables in results/."""
import json

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke

from clean import OUT, ROOT
from map_units import BOUNDARIES

RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
WINE, OLIVE, ROSE = "#9c2755", "#84931a", "#e07fa6"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NOTE = "Asking rents, Bproperty listings, 2020 to Feb 2023"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0,
})


def finish(fig, title, subtitle, name, top=0.86, note=NOTE):
    fig.text(0.02, 0.98, title, fontsize=13, fontweight="bold", va="top")
    fig.text(0.02, 0.98 - 0.32 / fig.get_figheight(), subtitle, color=MUTED, va="top")
    fig.text(0.02, 0.01, note, color=MUTED, fontsize=8, va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, top))
    fig.savefig(FIGURES / name, dpi=160, facecolor="white")
    plt.close(fig)


def variance():
    v = json.loads((RESULTS / "summary.json").read_text())["variance"]
    parts = [("The home itself\n(size, rooms)", v["shapley_home"], WINE, "white"),
             ("Area", v["shapley_area"], OLIVE, INK),
             ("Not\nexplained", 1 - v["r2_both"], "#e0e0e0", INK)]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    left = 0
    for label, share, color, ink in parts:
        ax.barh(0, share, left=left, color=color, edgecolor="white", linewidth=2, height=0.6)
        ax.text(left + share / 2, 0, f"{share:.0%}", ha="center", va="center", color=ink, fontsize=14, fontweight="bold")
        ax.text(left + share / 2, -0.42, label, ha="center", va="top", color=INK)
        left += share
    ax.set(xlim=(0, 1), ylim=(-0.95, 0.35))
    ax.axis("off")
    finish(fig, "Area explains about 40% of the differences in Dhaka rents",
           "Share of variation in log rent, averaged over the order in which each part is added", "variance.png", 0.74)


def premiums():
    d = pd.read_csv(RESULTS / "area_premiums.csv").query("area != 'Other areas'").sort_values("gap_pct")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 6.6))
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.hlines(y, d["gap_low"], d["gap_high"], color=WINE, linewidth=2)
    ax.scatter(d["gap_pct"], y, s=55, color=WINE, edgecolor="white", linewidth=1.5, zorder=3)
    for i, (g, hi) in enumerate(zip(d["gap_pct"], d["gap_high"])):
        ax.text(hi + 3, i, f"{g:+.0f}%", va="center", fontsize=9)
    ax.set_yticks(y, d["area"], color=INK)
    ax.set_xlabel("Rent compared with the average listing, for the same size and rooms")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:+.0f}%" if x else "0")
    ax.set_xlim(-45, 175)
    ax.grid(axis="y", visible=False)
    finish(fig, "Gulshan, Banani and Baridhara cost over twice the average",
           "Homes of the same size and rooms, areas with 30 or more listings. Lines show 95% confidence intervals", "area_premiums.png", 0.91)


def affordability():
    d = pd.read_csv(RESULTS / "affordability.csv").query("area == 'All Dhaka'")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = d["income"] / 1000
    for col, label, color in (("share_pct", "All homes", WINE), ("share_3bed_pct", "3 or more bedrooms", OLIVE)):
        ax.plot(x, d[col], color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white", label=label)
    ax.axvline(45.757, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(47.5, 97, "Average urban household\nincome, 2022 (Tk 45,757)", color=MUTED, fontsize=9, va="top")
    at = d[d["income"] == 45_757].iloc[0]
    ax.annotate(f"{at['share_pct']:.0f}%", (45.757, at["share_pct"]), xytext=(-8, 6), textcoords="offset points", ha="right")
    ax.annotate(f"{at['share_3bed_pct']:.0f}%", (45.757, at["share_3bed_pct"]), xytext=(9, -3), textcoords="offset points")
    ax.set(ylim=(0, 100), xlabel="Monthly household income (thousand taka)", ylabel="Listings within 30% of income")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.legend(loc="lower right")
    finish(fig, "An average urban income can afford about 1 in 8 listed homes",
           "Share of listings with rent at or below 30% of income", "affordability.png")


def prediction():
    d = pd.read_csv(RESULTS / "prediction_tests.csv")
    tests = ["Repeated adverts kept", "Distinct homes", "Look-alike homes kept together",
             "Newest adverts (2023)", "Areas never seen"][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for (model, color), shift in zip((("Linear (ridge)", WINE), ("Random forest", OLIVE), ("Gradient boosting", ROSE)), (0.22, 0, -0.22)):
        m = d[d["model"] == model].set_index("test").loc[tests]
        y = np.arange(len(tests)) + shift
        ax.scatter(m["median_ape_pct"], y, s=65, color=color, edgecolor="white", linewidth=1.5, label=model, zorder=3)
        for v, yy in zip(m["median_ape_pct"], y):
            ax.text(v + 0.5, yy, f"{v:.0f}%", va="center", fontsize=8.5)
    ax.set_yticks(range(len(tests)), tests, color=INK)
    ax.set(xlim=(0, 32), xlabel="Typical error (median, % of asking rent)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", ncols=1)
    finish(fig, "Prediction looks best when repeated adverts are left in",
           "Error of three models under five tests, from easiest to hardest", "prediction.png")


def submarkets():
    d = pd.read_csv(RESULTS / "submarkets.csv")
    fig, ax = plt.subplots(figsize=(8, 5.4))
    names = {1: "Mid-market", 2: "Upper-middle", 3: "Premium"}
    for (g, name), color in zip(names.items(), (OLIVE, ROSE, WINE)):
        m = d[d["submarket"] == g]
        ax.scatter(m["median_sqft"], m["gap_pct"], s=80, color=color, edgecolor="white", linewidth=1.5, label=name, zorder=3)
    named = {"Baridhara": (-8, 0, "right"), "Gulshan": (-8, -3, "right"), "Banani": (-8, 0, "right"),
             "Baridhara DOHS": (8, -3, "left"), "Dhanmondi": (8, -3, "left"), "Uttara": (8, -3, "left"),
             "Bashundhara R-A": (8, -3, "left"), "Cantonment": (8, -4, "left"), "Dakshin Khan": (-2, -14, "center"),
             "Mohammadpur": (-8, 2, "right"), "Khilgaon": (-2, 8, "center"), "Aftab Nagar": (8, -3, "left")}
    for r in d[d["area"].isin(named)].itertuples():
        dx, dy, ha = named[r.area]
        ax.annotate(r.area, (r.median_sqft, r.gap_pct), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=9)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set(xlabel="Median home size (sq ft)", ylabel="Rent gap for the same home", ylim=(-45, 155), xlim=(450, 2950))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0")
    ax.legend(loc="upper left")
    finish(fig, "Listed homes fall into three rough submarkets",
           "Areas grouped by k-means on price gap, home size and rent spread", "submarkets.png", 0.88)


def rent_map():
    units = gpd.read_file(BOUNDARIES).to_crs(32646)
    gaps = pd.read_csv(RESULTS / "map_gaps.csv").query("area != 'Other areas'")
    units = units.merge(gaps[["area", "gap_pct"]], left_on="unit", right_on="area", how="left")
    bins = [(-100, -20, "#5d6a0c", "More than 20% below"), (-20, -10, "#bcc667", "10% to 20% below"),
            (-10, 10, "#efefef", "Within 10% of average"), (10, 50, "#e9a9c2", "10% to 50% above"),
            (50, 1000, "#9c2755", "More than double")]
    fig, ax = plt.subplots(figsize=(8, 9.4))
    units[units["gap_pct"].isna()].plot(ax=ax, color="white", edgecolor=AXIS, linewidth=0.6, hatch="////")
    for low, high, color, _ in bins:
        part = units[(units["gap_pct"] >= low) & (units["gap_pct"] < high)]
        if len(part):
            part.plot(ax=ax, color=color, edgecolor="white", linewidth=1.2)
    units[units["gap_pct"].between(-10, 10)].boundary.plot(ax=ax, color=AXIS, linewidth=0.6)
    # Label offsets in metres, for thanas too small to hold their name.
    small = {"Hazaribag": (-5600, 900), "Dhanmondi": (-7000, -900), "Kalabagan": (-8600, -2900), "Lalbagh": (-4800, -2300),
             "Ramna": (7600, -1500), "Motijheel": (6200, -2300), "Rampura": (7600, 500)}
    nudge = {"Dakshin Khan": (2300, -1450), "Cantonment": (-500, 1900), "Tejgaon": (150, 250), "Mohammadpur": (0, 250)}
    for r in units.dropna(subset=["gap_pct"]).itertuples():
        at = r.geometry.representative_point()
        dark = r.gap_pct < -20 or r.gap_pct >= 50
        text = f"{r.unit}\n{r.gap_pct:+.0f}%"
        if r.unit in small:
            dx, dy = small[r.unit]
            ax.annotate(text, (at.x, at.y), xytext=(at.x + dx, at.y + dy), ha="center", va="center", fontsize=8.5,
                        arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.7})
        else:
            dx, dy = nudge.get(r.unit, (0, 0))
            fill = next(c for low, high, c, _ in bins if low <= r.gap_pct < high)
            ax.text(at.x + dx, at.y + dy, text, ha="center", va="center", fontsize=8.5, color="white" if dark else INK,
                    path_effects=[withStroke(linewidth=2.5, foreground=fill)])
    handles = [Patch(facecolor=c, edgecolor=AXIS, linewidth=0.6, label=label) for _, _, c, label in bins]
    handles.append(Patch(facecolor="white", edgecolor=AXIS, hatch="////", label="Too few listings"))
    ax.legend(handles=handles, loc="upper left", title="Rent gap, same size and rooms", alignment="left", fontsize=9)
    x0, y0, x1, y1 = units.total_bounds
    ax.set(xlim=(x0 - 5500, x1 + 800), ylim=(y0 - 300, y1 + 300))
    ax.set_aspect("equal")
    ax.axis("off")
    finish(fig, "Dhaka's rent premium sits in one part of the city",
           "Asking rent compared with the average listing, by thana (2011 boundaries)", "rent_map.png", 0.93,
           NOTE + ". Boundaries: U.S. Census Bureau (CC BY). Gulshan includes Banani and Baridhara.")


def affordability_heatmap():
    d = pd.read_csv(RESULTS / "affordability.csv").query("area != 'All Dhaka' and income >= 45000")
    t = d.pivot(index="area", columns="income", values="share_pct")
    t = t.loc[t.mean(axis=1).sort_values(ascending=False).index]
    ramp = LinearSegmentedColormap.from_list("wine", ["#fdf5f8", "#f6d5e1", "#e7a0bb", "#c95f88", "#9c2755", "#641236"])
    fig, ax = plt.subplots(figsize=(8, 7.6))
    ax.pcolormesh(t.to_numpy(), cmap=ramp, vmin=0, vmax=100, edgecolor="white", linewidth=2)
    for i, row in enumerate(t.to_numpy()):
        for j, v in enumerate(row):
            ax.text(j + 0.5, i + 0.5, f"{v:.0f}%", ha="center", va="center", fontsize=9, color="white" if v >= 60 else INK)
    ax.set_yticks(np.arange(len(t)) + 0.5, t.index, color=INK)
    ax.set_xticks(np.arange(len(t.columns)) + 0.5, [f"{c / 1000:.0f}k" for c in t.columns])
    ax.set_xlabel("Monthly household income (taka). 46k is the 2022 urban average")
    ax.invert_yaxis()
    ax.grid(False)
    ax.spines[:].set_visible(False)
    finish(fig, "Even Tk 150,000 a month opens almost nothing in Gulshan",
           "Share of each area's listings with rent at or below 30% of income", "affordability_heatmap.png", 0.92)


def size_and_rent():
    d = pd.read_csv(OUT)
    top = d["area"].isin(["Gulshan", "Banani", "Baridhara"])
    fig, ax = plt.subplots(figsize=(8, 5.6))
    for mask, color, label, ink in ((~top, OLIVE, "Other areas", "#4f590b"),
                                    (top, WINE, "Gulshan, Banani, Baridhara", "#6b1337")):
        g = d[mask]
        ax.scatter(g["sqft"], g["rent"], s=16, color=color, alpha=0.35, linewidth=0, label=label)
        slope, start = np.polyfit(g["log_sqft"], g["log_rent"], 1)
        x = np.geomspace(*g["sqft"].quantile([0.01, 0.99]), 50)
        ax.plot(x, np.exp(start + slope * np.log(x)), color=ink, linewidth=2)
    ax.set(xscale="log", yscale="log", xlabel="Home size (sq ft, log scale)", ylabel="Monthly asking rent (taka, log scale)")
    ax.set_xticks([500, 1000, 2000, 4000, 8000], ["500", "1,000", "2,000", "4,000", "8,000"])
    ax.set_yticks([10_000, 30_000, 100_000, 300_000, 1_000_000], ["10,000", "30,000", "1 lakh", "3 lakh", "10 lakh"])
    ax.minorticks_off()
    for h in ax.legend(loc="upper left").legend_handles:
        h.set_alpha(1)
        h.set_sizes([40])
    finish(fig, "Bigger homes cost more, but the area sets the level",
           f"Each dot is one of {len(d):,} listings. Lines show the trend in each group", "size_and_rent.png", 0.88)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    for draw in (variance, premiums, affordability, prediction, submarkets,
                 rent_map, affordability_heatmap, size_and_rent):
        draw()
