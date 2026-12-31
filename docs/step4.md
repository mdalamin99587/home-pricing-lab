# Step 4: The list price and the price cuts

**All data in this step are simulated.** The dollar assumptions are in `config/optimizer.yaml`. They are mine and do not describe any company.

A company owns a home and wants to sell it. A high list price earns more if the home sells, but the home sells later, and each week costs money. This step chooses the first price and the price in each later week.

## The problem

Profit is the sale price minus the selling cost (2%), the holding cost for each week, and the purchase price (93% of predicted value). A home that is unsold after 26 weeks goes to an investor at 10% below its true value. The optimizer maximizes

> expected profit - 0.1 x standard deviation of profit

The first price is free within limits. After that, the price can stay or fall by at most 5% per week.

The company does not know hidden quality. It has a best guess and a range. For any price plan, the model gives the exact chance of a sale in each week, averaged over that range. A search with exact derivatives then finds the best plan.

## Why the best plan cuts the price

Demand does not weaken with time on the market in this model. The price falls because the company learns. Each week without a sale is a sign that the home is worth less than the best guess. For a typical home, the best price falls by 4.9% by week 9. If quality were known exactly, it would fall by 1.6%. The season and the 26-week limit explain what is left.

![Left: recommended prices by week in two zones. Right: gain of each policy over the analysts.](../results/step4/optimizer.png)

## Which policy earns the most

Each policy prices the same 20,000 new homes. Each home is then sold 10 times in the true simulated market.

| Policy | Profit per home | Gain over analysts | Weeks on market | Unsold |
|---|---|---|---|---|
| Analysts | $3,350 |  | 9.3 | 2.9% |
| Optimizer, naive elasticity | -$7,876 | -$11,226 | 20.8 | 54.1% |
| Optimizer, structural model | $6,317 | $2,966 | 12.3 | 9.9% |
| Optimizer, structural model and analyst price, no cuts | $8,596 | $5,245 | 11.2 | 14.8% |
| Optimizer, structural model and analyst price | $10,266 | $6,916 | 12.1 | 9.1% |
| Optimizer that knows the true parameters | $10,386 | $7,036 | 12.2 | 9.3% |

- **A biased elasticity loses money.** The naive estimate says that buyers care little about price. The optimizer then asks for 18% above predicted value, and more than half of the homes do not sell.
- **The analyst's price contains information.** Analysts see hidden quality, and the data do not. The structural model learns how much to trust an analyst's price. Using it more than doubles the gain, from $2,966 to $6,916.
- **Weekly cuts are worth $1,671 per home** compared with the best constant price.
- **Estimation error costs little.** The optimizer that knows the true parameters earns only $120 more.

The gain over the analysts depends on how I made the analysts. In this market they price below the best price on average, and with noise. The gain is not evidence about any real company.

## Sensitivity

The table changes one input at a time for a typical home with a predicted value of $400,000 in the East zone. The last column is the cost of a mistake: what the company loses if it uses that input while the base case is true.

| Case | List price | Price in week 9 | Expected weeks | Expected profit | Cost of the mistake |
|---|---|---|---|---|---|
| Base case | $432,053 | $410,928 | 11.2 | $9,333 | $0 |
| Elasticity 20% weaker | $441,215 | $422,249 | 12.3 | $13,763 | $917 |
| Elasticity 20% stronger | $427,016 | $403,298 | 10.2 | $6,824 | $389 |
| Buyer demand 30% lower | $422,881 | $403,503 | 11.6 | $1,114 | $440 |
| Buyer demand 30% higher | $439,125 | $416,889 | 10.9 | $15,649 | $253 |
| Holding cost 50% lower | $440,188 | $419,698 | 12.8 | $16,833 | $490 |
| Holding cost 50% higher | $424,862 | $402,573 | 9.7 | $2,761 | $446 |
| Quality known exactly | $420,288 | $413,717 | 10.8 | $15,385 | $1,201 |
| Quality twice as uncertain | $463,245 | $407,239 | 11.7 | $2,002 | $2,386 |
| No charge for risk | $435,795 | $414,907 | 11.9 | $9,441 | $109 |
| Charge for risk 5 times higher | $414,944 | $396,850 | 8.4 | $6,907 | $1,608 |
| Liquidation discount 20% | $429,754 | $405,718 | 10.1 | $7,527 | $1,125 |

## The trade-offs in short

- **Price against time.** A higher holding cost lowers the price and shortens the time on market.
- **Uncertainty.** With twice the uncertainty about quality, the plan starts higher ($463,245 against $432,053) and cuts faster. It tests whether the home is a good one, and then learns.
- **Risk.** A charge for risk that is 5 times higher lowers the list price to $414,944. Expected profit falls by $2,426, and the standard deviation falls from $35,573 to $27,388.
- **Which errors are costly.** An elasticity that is 20% too weak costs $917 per home, more than one that is 20% too strong ($389). Asking too much costs more than asking too little.

## Limits

- The model has one home at a time. It ignores that two homes on the same street compete for the same buyers.
- Buyers do not react to a price cut itself. In a real market, a cut can bring attention or raise doubt.
- The market does not rise or fall while the home is listed.
