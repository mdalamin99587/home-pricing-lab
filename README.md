# home-pricing-lab

At what price does a company list a home that it owns, and when does it cut the price? A high price earns more if the home sells, but the home sells later, and each week costs money.

This project answers the question from start to end: predict the value of a home, estimate how buyers respond to the price, choose the price, and test the result.

| Step | Question | Data |
|---|---|---|
| [1](docs/step1.md) | What does a market with known answers look like? | Simulated |
| [2](docs/step2.md) | What is a home worth, and how sure are we? | **Real** (21,613 home sales in King County, WA) |
| [3](docs/step3.md) | How much do offers fall when the price rises? | Simulated |
| [4](docs/step4.md) | Which price and which cuts earn the most? | Simulated |
| [5](docs/step5.md) | How do we prove it with an A/B test? | Simulated |

**Why simulate?** The King County data have no list prices and no days on market, so they cannot show how buyers respond to the list price. A simulation also has a known true answer, and each method can be checked against it. The parameters are my assumptions. The dollar results describe a made-up market and are not evidence about any company.

## Results in two pages

### Home values on real sales

The models train on sales before February 2015 and predict sales in April and May 2015. The typical (median) error is 14.9% for the price per square foot in the zipcode, 10.9% for ridge regression and 9.9% for gradient boosting.

All three predict prices that are too low, which is consistent with prices that rose that spring. A weekly refresh corrects the price level with recent sales and lowers the error to 8.6%. It also repairs the prediction intervals: the 90% interval contains the sale price for 90.6% of homes. The intervals are wide, from about 22% below to 28% above the prediction for the median home.

### The price elasticity

The true elasticity in the simulated market is -15. Analysts see hidden quality that the data do not record, and they price better homes higher. Better homes also get more offers. A simple regression therefore understates how much buyers care about price.

| Estimator | Elasticity | 95% interval |
|---|---|---|
| Naive Poisson | -6.8 | -7.3 to -6.2 |
| Poisson with controls | -6.8 | -7.4 to -6.3 |
| Double ML | -6.7 | -7.3 to -6.1 |
| Double ML with the instrument | -14.5 | -16.3 to -12.6 |
| Structural model | -15.3 | -15.8 to -14.8 |

Double machine learning alone does not help, because it adjusts only for what the data contain. Two fixes work. Both use the random assignment of homes to analysts, some of whom price higher than others. The structural model also uses every week on the market, so it is more precise.

![Left: five estimates of the elasticity and the true value. Right: demand curves.](results/step3/elasticity.png)

One result can be lucky. Over 200 new simulated markets, the structural model has an average estimate of -15.00, and 94.5% of its 95% intervals contain the truth. The methods have a limit: when 10% of homes are not assigned at random, the structural estimate is -13.6 on average, and its intervals miss the truth.

### The price and the cuts

The optimizer maximizes expected profit, net of holding cost and a charge for risk. For a typical home with a predicted value of $400,000, it lists at $432,053 and reaches $410,928 in week 9 if the home is still unsold. The price falls because the company learns: each week without a sale is a sign that the home is worth less than expected.

| Policy | Profit per home | Gain over analysts |
|---|---|---|
| Analysts | $3,350 |  |
| Optimizer, naive elasticity | -$7,876 | -$11,226 |
| Optimizer, structural model | $6,317 | $2,966 |
| Optimizer, structural model and analyst price, no cuts | $8,596 | $5,245 |
| Optimizer, structural model and analyst price | $10,266 | $6,916 |
| Optimizer that knows the true parameters | $10,386 | $7,036 |

A biased elasticity is worse than no optimizer. The naive estimate says that buyers care little about price, so the optimizer asks too much, and more than half of the homes do not sell. The best policy also learns from the price that the analyst proposes, which more than doubles the gain.

![Left: recommended prices by week in two zones. Right: gain of each policy over the analysts.](results/step4/optimizer.png)

### The A/B test

The test compares homes priced by the optimizer with homes priced by the analysts. To find a gain of $2,500 per home, it needs 7,308 homes. CUPED uses a forecast of profit made before the test and lowers the number to 4,417.

In the simulated test, the estimated gain is $6,985 per home (95% interval from $5,550 to $8,419). The true gain is $6,780. The gain is largest for homes of analysts who price low. Over 1,000 repeated tests with no effect, 4.5% raise a false alarm, close to the planned 5%.

### What I would check next with real data

- **Is assignment random?** The elasticity rests on it. Comparing the visible features of homes across analysts is a first check. A small price experiment is a stronger one.
- **Do homes compete with each other?** The model prices one home at a time. A company that owns several homes in one area takes buyers from itself.
- **How large is hidden quality?** The simulation uses 6%. The value model on real sales has larger errors, but part of them is model error and luck.

## Run it

Python 3.10 or later is needed. Open `scripts/setup_project.py` in IDLE and press F5, or run it in a terminal. It makes a private Python environment, installs the packages, runs all steps and runs the tests.

```powershell
py scripts\setup_project.py
```

To run one step, use the Python in `.venv`, for example `.venv\Scripts\python scripts\run_step3.py`. Add `--repeats` to Step 3 to repeat it on 500 new markets, which is slow. The files `scripts/step1_walkthrough.py` to `scripts/step5_walkthrough.py` explain each step one cell at a time in VS Code, with the matching Stata commands.

## The price service

```powershell
.venv\Scripts\python -m uvicorn home_pricing_lab.api:app
```

Open http://127.0.0.1:8000/docs and try `/recommend-price`. It takes the predicted value, zone, size and calendar week of a home, and the price of an analyst if there is one. It returns a list price, a price for each week, the expected profit and the chance of a sale. The demand model behind it was fitted on simulated data, and every answer says so.

With Docker: `docker build -t home-pricing-lab .` and `docker run -p 8000:8000 home-pricing-lab`.

## Project layout

| Folder | Content |
|---|---|
| `src/home_pricing_lab` | The package: simulator, value model, demand model, optimizer, A/B test, API |
| `config` | Every assumption and setting |
| `scripts` | One run script and one walkthrough per step |
| `tests` | Tests of the formulas, the rules, the estimators, the API and the numbers in this README |
| `results`, `models` | Saved tables, charts and the fitted demand model |
| `docs` | One page per step |

GitHub Actions runs the style check, the type check and all tests on Linux and Windows. It also builds the Docker image and asks it for a price.
