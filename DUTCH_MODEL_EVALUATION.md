# Evaluating and retraining the Dutch estimator

**Date:** 6 December 2026
**Scope:** the Dutch address estimate only. The Ames, Iowa model is untouched.
**Reproduce:** `python evaluate_dutch_model.py`

---

## 1. What triggered this

Hoogstraat 38, 5384BK Heesch — a 93 m² home built in 1960 on a 347 m² parcel.

| | |
|---|---|
| Asking price | €450,000 |
| HouseLens estimate, condition 1/10 | €560,070 |
| Implied baseline before the condition discount | ≈ €622,300 |
| Error at the neutral condition setting | **+38%** |

The estimate was not slightly off. It was wrong by more than a third, and dragging
the condition slider to its minimum did not rescue it.

## 2. Diagnosis

The estimate was built as:

```
estimate = indexed CBS municipality average
           × feature multiplier (in-sample postcode areas only, otherwise 1.0)
           × condition adjustment
```

Postcode 5384 is in Bernheze. The training sample covers 3500, 3525, 3528 and 3800
— Utrecht and Amersfoort. So the multiplier was forced to 1.0, and the estimate
collapsed to *the average sale price of every home sold in the municipality*.

That average is dominated by larger rural homes. Applying it unchanged to a 93 m²
house is the entire error. **The home's floor area never entered the calculation.**

The 1.0 fallback was added deliberately, to avoid extrapolating Utrecht feature
effects into an unseen area. The intention was sound. The result was not: see §5.

## 3. What the sample actually says

From the 100 rows in `utrechthousingsmall.csv`:

| Measure | Value |
|---|---|
| Correlation, floor area vs sale price | **0.957** |
| Correlation, floor area vs price per m² | −0.543 |
| Size exponent *b* in `price = k · area^b`, pooled | 0.826 |
| Size exponent averaged within postcode areas | **0.894** |

Two findings follow.

**Floor area is the dominant feature.** It alone explains roughly 92% of the
variance in log price. The model was discarding its single best predictor in
exactly the cases where it had nothing else to go on.

**Price is sub-linear in area.** The exponent is below 1, so a home half the
average size is worth more than half the average price. Scaling price linearly
by m² underestimates small homes — and indeed a naive €/m² scaling put Heesch at
€357k, 21% *under* the asking price.

## 4. The change

```
estimate = indexed CBS municipality average
           × (home floor area ÷ average local dwelling area) ^ 0.894
           × condition adjustment
```

The average local dwelling area comes from **CBS table 82550NED**
(*Voorraad woningen; gemiddeld oppervlak*), CC BY 4.0, read from the same OData
service the app already uses for prices. The exponent 0.894 is fitted on the
sample and recorded in `app.py` as `DUTCH_SIZE_ELASTICITY`.

The adjustment now applies **everywhere**, not only to four postcode areas.

If CBS does not return a floor area for a municipality, the factor falls back to
1.0 and the interface says so — the app degrades to its previous behaviour rather
than failing.

## 5. Evaluation

The Dutch estimator previously had no measured accuracy at all. The published
$18,530 MAE belongs to the Ames model and says nothing about Dutch homes.

**Method: leave-one-postcode-out.** The model is fitted on three postcode areas
and asked to price homes in a fourth it has never seen, using only that area's own
average price and average floor area as anchors — standing in for the two CBS
figures the app reads at run time. This mirrors the real task (pricing a Heesch
home from Utrecht data) far better than a random split, which would leak
neighbouring homes into training.

| Estimator | MAE | MAPE | Worst case |
|---|---|---|---|
| A. Municipality average only — *HouseLens before* | €147,430 | 20.2% | 83.2% |
| **B. + floor-area size adjustment — *HouseLens now*** | **€31,494** | **4.1%** | **13.4%** |
| C. B + random forest on lot area and build year | €46,996 | 6.0% | 17.9% |

Two things worth stating plainly.

**The safeguard was costing about five times the error.** Refusing to extrapolate
left the estimator at 20.2% error when 4.1% was available. The quantity being
extrapolated matters: *how price scales with size* transfers between Dutch towns,
while *the local price level* does not. The original design withheld the
transferable part and kept the part that does not transfer.

**More machine learning made it worse.** Adding a random forest on top of the size
law (row C) raised the error from 4.1% to 6.0%. With 75 training rows the forest
fits noise. The simpler model is the better one here.

## 6. How much to trust the 4.1%

Not very much outside the sample. The number assumes the two CBS anchors describe
local homes well. They may not:

| Anchor error | MAPE |
|---|---|
| Anchors exact | 4.1% |
| Average area 10% off | 8.4 – 10.0% |
| Average area 20% off | 15.2 – 22.0% |
| Average price 10% off | ≈ 10.1% |

A 20% error in the assumed average floor area puts the model back where it started.
And there is a known population mismatch: **82550NED measures the whole housing
stock** (rentals and apartments included) while **83625NED measures existing
owner-occupied homes that were sold**. These are different sets of homes. The
ratio between them is an approximation, not an identity.

### The Heesch case after the change

| | |
|---|---|
| Before | €622,300 (+38% vs asking) |
| After | €378,893 (−16% vs asking) |
| Asking | €450,000 |

The error roughly halved and changed sign. This is an improvement, **not a fix**.
Residual causes: Bernheze's CBS stock average (162 m²) is probably larger than its
average *sold* home; asking price is not sale price; and an exponent fitted on
Utrecht city need not hold in a Brabant village.

One house cannot validate a model. The exponent was deliberately **not** tuned to
make Heesch come out right — *b* = 0.60 would land within 1% of the asking price,
but the data supports 0.83–0.94, and fitting to a single observation is how a model
is made to look good rather than made to work.

## 7. Data provenance

| Source | Table | Licence | Role |
|---|---|---|---|
| CBS | 83625NED | CBS open data | Municipality average sale price |
| CBS / Kadaster | municipal PBK | CBS open data | Quarterly index to the latest quarter |
| CBS | **82550NED** | **CC BY 4.0** | **Average dwelling floor area (new)** |
| Kadaster | BAG | public registry | This home's floor area |
| — | `utrechthousingsmall.csv` | local sample, 100 rows | Fits the size exponent only |

A data-quality note: Bernheze's average area jumps 145 → 160 m² between 2020 and
2021. The national series is flat at 119–120 m² across the same years, so this is a
local change rather than a definition break — but it is a reminder that a single
municipality figure can move sharply.

## 8. What was not tested

Stated so no one mistakes this for more than it is.

- **The live CBS call for 82550NED was never executed end to end.** The sandbox
  this work was done in cannot reach `opendata.cbs.nl`. The query, its response
  shape and the field name `GemiddeldeOppervlakte_2` were verified against the live
  API; the Python that calls it was not run against the live service. **Run the app
  and confirm a size adjustment appears before relying on it.**
- The size maths (`size_adjustment_factor`) *was* unit-tested: missing, zero,
  negative, non-numeric and NaN inputs all fall back to 1.0, output is monotonic in
  area, and absurd values clamp to 0.45–2.00.
- No Dutch home outside Utrecht and Amersfoort has a known sale price in this
  project, so the model has never been scored against real out-of-area outcomes.
  Heesch is one asking price, not a test set.

## 9. Next steps, in priority order

1. **Get real sale outcomes outside the sample.** Everything above rests on 100
   homes in two cities. Twenty verified sales in other municipalities would be
   worth more than any further modelling.
2. **Replace the stock-area anchor with a sold-home anchor.** The population
   mismatch in §6 is the largest known source of bias.
3. **Use the parcel.** BRK already returns plot area and the app displays it, but
   it does not reach the estimate. Lot width correlated 0.715 with price.
4. **Show an interval, not a point.** A single number implies a precision the
   evidence does not support.
5. Re-fit the exponent per region once more data exists.

## 10. Changes to the code

| File | Change |
|---|---|
| `app.py` | `load_cbs_municipality_dwelling_areas()`, `find_municipality_dwelling_area()`, `size_adjustment_factor()`; the address flow and the estimate tab now use the size factor; explanatory text and a CBS floor-area source link updated |
| `evaluate_dutch_model.py` | New. Reproduces every number in this document |
| `reports/dutch_model_evaluation.csv` | New. Leave-one-postcode-out scores |

`predict_address_value()`, `apply_feature_factor_only_in_sample()` and
`show_utrecht_prediction_reasons()` are left in `app.py` but are no longer called.
They are kept so the previous approach can be re-run for comparison; delete them
once that is no longer wanted.
