# Step 2: A home value model on real sales

**All data in this step are real.** They are 21,613 home sales in King County, Washington, from May 2014 to May 2015. The file is in the public domain (CC0) and is widely used for teaching. The code downloads one fixed version and checks that no byte has changed.

I drop 17 records that cannot be right: 16 homes with no bedroom or no bathroom, and one home with 33 bedrooms in 1,620 square feet. That leaves 21,596 sales.

## Design

The models train on 15,599 sales before February 2015 and are tested on 2,875 sales from April and May 2015. A random split would let a model learn from sales that happened after the homes it predicts. The 3,122 sales in February and March are used only to set the width of the prediction intervals.

I compare three models of the log price. The first is the median price per square foot in the zipcode. The second is a ridge regression with smooth curves in each home feature and zipcode dummies. The third is gradient boosting. The settings of the last two are chosen inside the training period, where each month is predicted from earlier months.

## Accuracy

| Model | Median absolute error | Within 10% of the price | Median error |
|---|---|---|---|
| Price per sqft by zipcode | 14.9% | 33.6% | -7.5% |
| Ridge regression | 10.9% | 45.8% | -7.7% |
| Gradient boosting | 9.9% | 50.6% | -6.1% |
| Gradient boosting, weekly refresh | 8.6% | 55.8% | -1.8% |

Gradient boosting has a median absolute error that is 1.0 percentage point lower than ridge regression (95% interval from 0.7 to 1.5). Both are more accurate than the price per square foot rule.

The last column shows that every model predicts prices that are too low in April and May. This is consistent with prices that rose in the spring of 2015. The data cover 13 months, so a trend cannot be separated from a season.

The weekly refresh corrects for this. Each week, it moves all predictions up or down by the median error on recent sales. It uses sales from a 28-day window that ends 7 days earlier, because a sale takes time to be reported. The model itself is not refit.

## Prediction intervals

A 90% interval keeps its promise when 90% of homes sell for a price inside it. The intervals come from conformal prediction: the errors on recent sales set the width for the next homes. A second model makes the interval wider for homes that are harder to price.

| Promised | Never updated | Weekly refresh |
|---|---|---|
| 50% | 44.3% | 49.2% |
| 80% | 76.0% | 80.0% |
| 90% | 89.1% | 90.6% |
| 95% | 94.6% | 94.7% |

![Left: weekly median error in April and May 2015. Right: promised and actual coverage.](../results/step2/intervals.png)

*Bars show 95% intervals. The left panel leaves out the last two weeks, which have one sale each.*

The intervals that are never updated cover fewer homes than promised at the 50% and 80% levels. With the weekly refresh, actual coverage is within 1 percentage point of the promise at every level. At the 90% level it is between 89.8% and 91.8% in all four price groups, from the lowest to the highest predicted price.

The intervals are wide. The 90% interval for the median home runs from about 22% below the predicted value to about 28% above it. A list price set from this model alone carries that much uncertainty.

## Limits

- The data have sale prices only. They have no list prices and no days on market, so they cannot be used to estimate the price elasticity.
- The error combines three things: quality that the data do not record, luck in each sale, and the mistakes of the model. These data cannot separate them.
- The refresh was tested on two months in one county.
- Some homes sold twice in the period, so a home in the test period can also appear in the training period.
