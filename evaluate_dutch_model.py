"""Measure the Dutch HouseLens estimator against the local sample.

Run:  python evaluate_dutch_model.py

Why this exists
---------------
The Ames model had a published holdout score; the Dutch estimator never had one.
This script supplies it, and compares the estimator HouseLens used before
(municipality average, unchanged) with the size-adjusted estimator it uses now.

The headline test is leave-one-postcode-out: the model is fitted on three
postcode areas and asked to price homes in a fourth it has never seen. That
mirrors the real job -- pricing a home in Heesch from a sample of Utrecht and
Amersfoort homes -- far better than a random split would.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent
SAMPLE = ROOT / "utrechthousingsmall.csv"
OUT = ROOT / "reports" / "dutch_model_evaluation.csv"

RF_FEATURES = ["lot-len", "lot-width", "lot-area", "house-area", "garden-size",
               "balcony", "buildyear", "bathrooms", "energy-eff", "monument"]
# Facts a BAG/BRK address lookup actually returns. Everything else is missing
# at prediction time, so scoring with all ten features flatters the model.
ADDRESS_FACTS = ["lot-area", "house-area", "buildyear"]


def load():
    frame = pd.read_csv(SAMPLE)
    frame.columns = [str(c).strip().strip('"').lower() for c in frame.columns]
    return frame.dropna(subset=["zipcode", "house-area", "retailvalue"])


def rf():
    return Pipeline([
        ("prepare", SimpleImputer(strategy="median", add_indicator=True)),
        ("model", RandomForestRegressor(n_estimators=250, max_depth=6,
                                        min_samples_leaf=3, random_state=42)),
    ])


def elasticity(frame):
    """Fit b in  price = k * area**b  by least squares on log-log."""
    slope, _ = np.polyfit(np.log(frame["house-area"]), np.log(frame["retailvalue"]), 1)
    return float(slope)


def within_postcode_elasticity(frame):
    """Average the exponent within each area, so differences in local price level
    do not leak into the size effect."""
    return float(np.mean([elasticity(g) for _, g in frame.groupby("zipcode") if len(g) > 2]))


def score(name, actual, predicted):
    err = np.abs(actual - predicted) / actual
    return {"model": name,
            "MAE_eur": round(mean_absolute_error(actual, predicted)),
            "MAPE_pct": round(float(np.mean(err) * 100), 2),
            "worst_pct": round(float(np.max(err) * 100), 2)}


def leave_one_postcode_out(d):
    """Each postcode area is held out in turn and priced as an unseen area.

    The held-out area's own mean price and mean floor area stand in for the two
    CBS figures the app reads at run time (83625NED and 82550NED).
    """
    actual = d["retailvalue"].values
    preds = {k: np.zeros(len(d)) for k in ("baseline", "size", "size_rf")}

    for zipcode in d["zipcode"].unique():
        train = d[d["zipcode"] != zipcode]
        idx = np.where(d["zipcode"].values == zipcode)[0]
        test = d.iloc[idx]

        anchor_price = test["retailvalue"].mean()     # stands in for CBS 83625NED
        anchor_area = test["house-area"].mean()       # stands in for CBS 82550NED
        beta = within_postcode_elasticity(train)

        preds["baseline"][idx] = anchor_price         # the old behaviour: no adjustment
        size = (test["house-area"].values / anchor_area) ** beta
        preds["size"][idx] = anchor_price * size

        # Does extra machine learning on top of size help?
        fitted = np.exp(np.polyval(
            np.polyfit(np.log(train["house-area"]), np.log(train["retailvalue"]), 1),
            np.log(train["house-area"])))
        residual = rf().fit(train[ADDRESS_FACTS], train["retailvalue"].values / fitted)
        preds["size_rf"][idx] = anchor_price * size * np.clip(
            residual.predict(test[ADDRESS_FACTS]), 0.75, 1.25)

    return [score("A. Municipality average only (HouseLens before)", actual, preds["baseline"]),
            score("B. + floor-area size adjustment (HouseLens now)", actual, preds["size"]),
            score("C. B + random forest on lot area and build year", actual, preds["size_rf"])]


def random_split_reference(d):
    """The in-sample view: 5-fold CV of the original postcode-relative forest.
    Kept for comparison -- it never faced an unseen postcode area."""
    actual = d["retailvalue"].values
    median = d.groupby("zipcode")["retailvalue"].transform("median")
    relative = d["retailvalue"] / median
    full, addr, flat = (np.zeros(len(d)) for _ in range(3))

    for tr, te in KFold(n_splits=5, shuffle=True, random_state=42).split(d):
        model = rf().fit(d.iloc[tr][RF_FEATURES], relative.iloc[tr])
        full[te] = model.predict(d.iloc[te][RF_FEATURES]) * median.iloc[te]
        partial = d.iloc[te][RF_FEATURES].copy()
        partial[[c for c in RF_FEATURES if c not in ADDRESS_FACTS]] = np.nan
        addr[te] = model.predict(partial) * median.iloc[te]
        flat[te] = median.iloc[te]

    return [score("Original forest, all 10 features known", actual, full),
            score("Original forest, only the 3 address facts", actual, addr),
            score("Postcode median, multiplier forced to 1.0", actual, flat)]


def anchor_sensitivity(d):
    """How much does the size adjustment rely on the CBS anchors being right?"""
    actual = d["retailvalue"].values
    rows = []
    for label, price_bias, area_bias in [("anchors exact", 1.0, 1.0),
                                         ("avg area 10% too low", 1.0, 0.9),
                                         ("avg area 10% too high", 1.0, 1.1),
                                         ("avg area 20% too low", 1.0, 0.8),
                                         ("avg area 20% too high", 1.0, 1.2),
                                         ("avg price 10% too low", 0.9, 1.0),
                                         ("avg price 10% too high", 1.1, 1.0)]:
        pred = np.zeros(len(d))
        for zipcode in d["zipcode"].unique():
            train = d[d["zipcode"] != zipcode]
            idx = np.where(d["zipcode"].values == zipcode)[0]
            test = d.iloc[idx]
            beta = within_postcode_elasticity(train)
            pred[idx] = (test["retailvalue"].mean() * price_bias) * (
                test["house-area"].values / (test["house-area"].mean() * area_bias)) ** beta
        rows.append(score(label, actual, pred))
    return rows


def main():
    d = load()
    print(f"Sample: {len(d)} homes, {d['zipcode'].nunique()} postcode areas "
          f"({', '.join(str(z) for z in sorted(d['zipcode'].unique()))})\n")

    print(f"Floor area vs sale price, correlation : {d['house-area'].corr(d['retailvalue']):.3f}")
    print(f"Floor area vs price per m2            : {d['house-area'].corr(d['retailvalue'] / d['house-area']):.3f}"
          "   (negative: small homes cost more per m2)")
    print(f"Size exponent, pooled                 : {elasticity(d):.3f}")
    print(f"Size exponent, averaged within areas  : {within_postcode_elasticity(d):.3f}   <- used by app.py\n")

    lopo = leave_one_postcode_out(d)
    print("Leave-one-postcode-out (priced as an area the model has never seen)")
    print(pd.DataFrame(lopo).to_string(index=False), "\n")

    print("For reference: random 5-fold split, no unseen area (flatters every model)")
    print(pd.DataFrame(random_split_reference(d)).to_string(index=False), "\n")

    print("How much the size adjustment depends on the CBS anchors being right")
    print(pd.DataFrame(anchor_sensitivity(d)).to_string(index=False), "\n")

    OUT.parent.mkdir(exist_ok=True)
    pd.DataFrame(lopo).to_csv(OUT, index=False)
    print(f"Wrote {OUT.relative_to(ROOT)}")
    print("\nThese scores describe 100 homes in Utrecht and Amersfoort. They are not")
    print("a measured accuracy for any other municipality.")


if __name__ == "__main__":
    main()
