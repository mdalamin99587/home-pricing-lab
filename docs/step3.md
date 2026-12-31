# Step 3: The price elasticity

**All data in this step are simulated.** The true elasticity is -15.

How much do offers fall when the list price rises by 1%? The naive answer is far from the truth, because homes with better hidden quality have higher prices and more offers. This step compares five estimators and checks each one against the truth.

## The five estimators

1. **Naive Poisson.** Offers in the first week on the list price relative to the predicted value.
2. **Poisson with controls.** The same, with zone, size, age and season.
3. **Double ML.** Gradient boosting removes the effect of the visible features from both offers and price, with cross-fitting. The rest is a regression of one residual on the other.
4. **Double ML with the instrument.** Homes are assigned to analysts at random, and some analysts price higher than others. The instrument is the average pricing style of the analyst, measured on the analyst's other homes. It moves the price but has nothing to do with the quality of the home.
5. **Structural model.** Offers follow a Poisson distribution, and hidden quality enters the model directly. A first regression splits the list price into a part that features and the analyst explain and a part that they do not. The second part reveals hidden quality, with noise. The model averages over what remains unknown. It uses every week and every price cut, not only the first week.

For estimators 3 and 4, the slope of offers on price is divided by average offers to obtain an elasticity.

## Results on the main market

| Estimator | Elasticity | 95% interval |
|---|---|---|
| Naive Poisson | -6.8 | -7.3 to -6.2 |
| Poisson with controls | -6.8 | -7.4 to -6.3 |
| Double ML | -6.7 | -7.3 to -6.1 |
| Double ML with the instrument | -14.5 | -16.3 to -12.6 |
| Structural model | -15.3 | -15.8 to -14.8 |

![Left: five estimates of the elasticity and the true value. Right: demand curves.](../results/step3/elasticity.png)

The first three estimates are less than half of the true elasticity in absolute value. Double ML does not solve the problem, because it adjusts only for features in the data and hidden quality is not in the data. The two estimators that use the random assignment of analysts have intervals that contain the truth. The first-stage F statistic is 126.

## Results on 200 new markets

One market can be lucky. I simulate 200 new markets with the same parameters and run all five estimators on each.

| Estimator | Average estimate | Spread (SD) | 95% intervals that contain the truth |
|---|---|---|---|
| Naive Poisson | -6.12 | 0.40 | 0.0% |
| Poisson with controls | -6.18 | 0.41 | 0.0% |
| Double ML | -5.94 | 0.45 | 0.0% |
| Double ML with the instrument | -14.79 | 1.33 | 91.0% |
| Structural model | -15.00 | 0.27 | 94.5% |

The structural model is centered on the truth, and its intervals contain the truth about as often as promised. Its spread is about 5 times smaller than that of the instrument alone, because it uses all weeks. The double ML estimate with the instrument is off by 0.2 on average, and its intervals contain the truth 91% of the time, a little less than promised. The analysts are only 40 groups, and standard errors with few groups tend to be too small.

## When the methods fail

| Case | Naive | Double ML with the instrument | Structural model | Structural intervals that contain the truth |
|---|---|---|---|---|
| Main case | -6.1 | -14.8 | -15.0 | 94.5% |
| Hidden quality 10% | -2.6 | -14.9 | -14.9 | 95.0% |
| Hidden quality 15% | -0.6 | -14.9 | -15.0 | 94.0% |
| 10% of homes not assigned at random | -6.1 | -12.3 | -13.6 | 0.0% |

With more hidden quality, the naive estimate moves toward zero, and the structural model remains on target. The last row breaks the key assumption: 10% of homes go to analysts by quality and not by chance. Both methods that rely on the analysts are then biased toward zero, and none of the structural intervals contain the truth. Random assignment is therefore the assumption to protect in a real application. It can be checked in part by comparing the visible features of homes across analysts.

## Two details that matter

- **Noise in the analyst effects.** Each analyst's style is estimated from about 500 homes, so it contains noise, and the noise biases the elasticity toward the naive answer. I shrink each style toward the average by its reliability (empirical Bayes). The problem grows with the amount of hidden quality. With hidden quality of 15% and this correction, the average estimate is -15.0.
- **Standard errors in two stages.** The second stage uses a variable that the first stage estimates. The reported standard errors count both stages.

## The same analysis in Stata

```stata
poisson offers log_price if week == 1, vce(robust)

regress log_first_price i.zone c.log_size##c.log_size i.analyst_id if week == 1
predict v, residuals
mepoisson offers log_price v i.zone c.log_size##c.log_size cos sin || home_id:
```

The Stata version leaves out the shrinkage of analyst styles and the correction of the standard errors.
