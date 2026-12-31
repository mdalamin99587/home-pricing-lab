# Step 5: The pricing A/B test

**All data in this step are simulated.**

Step 4 says that the optimizer earns more than the analysts. That claim rests on a model. A test does not need the model to be right.

## Design

- **Unit:** one home.
- **Control:** the analysts set the price, as before.
- **Treatment:** the optimizer sets the first price and the weekly cuts.
- **Assignment:** 50% of homes, chosen at random. The analyst proposes a price for every home before assignment.
- **Outcome:** profit per home in dollars, after the home sells or after 26 weeks.
- **Smallest effect of interest:** $2,500 per home.
- **Error rates:** 5% significance (two-sided) and 80% power.

These choices were written in `config/experiment.yaml` before the test was run.

## How many homes

Profit differs a lot from home to home. The standard deviation in past data is $38,141. The test then needs 7,308 homes.

CUPED reduces this number. Before the test, a model learns to predict profit from past homes. It uses the features of the home and the price that the analyst proposes. Both are fixed before assignment, so the treatment cannot change them. The forecast explains 40% of the variance in past profit. Removing that part leaves the effect unchanged and lowers the number of homes to 4,417.

I run the test with 7,308 homes, because the comparison of groups needs more homes than the average effect.

## Result

| Method | Effect per home | 95% interval |
|---|---|---|
| Difference in means | $7,668 | $5,878 to $9,457 |
| With CUPED | $6,985 | $5,550 to $8,419 |

The true effect in this simulation is $6,780. Both intervals contain it. The interval with CUPED is 20% narrower.

![Left: average effect with and without CUPED. Right: effect by group.](../results/step5/experiment.png)

## Who gains the most

I wrote down two questions before the test: does the effect differ by the usual pricing of the analyst, and does it differ by zone? The p-values are adjusted for asking two questions (Holm).

| Group | Homes | Effect with CUPED | 95% interval | True effect |
|---|---|---|---|---|
| Low-pricing analysts | 2,441 | $9,746 | $7,449 to $12,043 | $10,597 |
| Middle-pricing analysts | 2,607 | $8,062 | $5,711 to $10,413 | $5,524 |
| High-pricing analysts | 2,260 | $2,867 | $33 to $5,702 | $4,106 |
| Center zone | 1,461 | $8,062 | $4,002 to $12,123 | $7,346 |
| East zone | 1,397 | $4,797 | $1,668 to $7,927 | $6,702 |
| North zone | 1,863 | $8,522 | $5,504 to $11,539 | $7,000 |
| Outer zone | 1,106 | $4,915 | $2,372 to $7,458 | $6,318 |
| South zone | 1,481 | $7,597 | $4,892 to $10,302 | $6,364 |

The effect differs by analyst (p = 0.002). It is largest where analysts price low, because the optimizer raises those prices the most. The data do not show a difference between zones (p = 0.24), and the true effects by zone are close to each other. The estimates for single groups are noisy. For example, the middle group has an estimate of $8,062 and a true effect of $5,524.

## Does the test itself work?

I repeat the test 1,000 times with 4,417 homes and no treatment at all, and then again with an effect of exactly $2,500.

| Check | Goal | Difference in means | With CUPED |
|---|---|---|---|
| False alarms when there is no effect | 5% | 5.5% | 4.5% |
| Power to find $2,500 | 80% | 58.1% | 78.9% |

With the smaller sample, CUPED reaches the planned power, and the simple comparison does not.

## Limits

- Treated and control homes can compete for the same buyers. The simulation has no such competition. In a real market, assigning whole neighborhoods or weeks to one policy reduces the problem, at the cost of a larger sample.
- Profit is known only after a home sells. A test with a 26-week limit takes at least half a year after the last home is listed.
- The test looks at the result once, at the end. Looking earlier and stopping at a good result raises the number of false alarms.
