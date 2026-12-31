# Step 1: A simulated housing market

**All data in this step are simulated.** The parameters are assumptions that I chose. They are not estimates from real homes.

Real listings do not reveal the true price elasticity, so an estimate from real listings cannot be checked against the right answer. In a simulated market the elasticity is known. Step 3 uses this market to test which estimators recover it.

## How the market works

1. Each home has a true value. Size, age and zone explain most of it. The rest is hidden quality, which analysts and buyers see but the data do not record.
2. A pricing analyst sets the list price. Homes are assigned to analysts at random. Homes with better hidden quality receive higher list prices, and some analysts price higher than others.
3. Buyers visit each week. The number of visits depends on the zone, the season and the size of the home.
4. A visitor is willing to buy with a probability that falls as the list price rises relative to the true value. The elasticity of this probability is -15. That is, a list price that is 1% higher lowers the number of willing buyers by about 14%.
5. A home sells at its list price when at least one visitor is willing to buy. An unsold home stays listed and pays a holding cost. From week 4 on, it has a 30% chance each week of a 2.5% price cut.

The market has 20,000 homes and 185,698 home-week rows. The median home sells in 8 weeks. All parameters are in `config/simulation.yaml`.

## How the parameters were chosen

I chose the elasticity, the number of visits and the holding cost together. With a weak elasticity and a low holding cost, a seller earns the most by asking for a very high price and waiting. An early version of this market had an elasticity of -6, and the optimizer in Step 4 asked for the highest price it was allowed to choose, 28% above value. That is not believable. With the current parameters, the price that earns the most is a few percent above value.

## Why a simple comparison is misleading

An analyst can compute the list price relative to the predicted value, but not relative to the true value. The table sorts the simulated homes into five equal groups by each ratio and reports the share that sold in the first week.

| Group | Sorted by price relative to predicted value | Sorted by price relative to true value |
|---|---|---|
| 1 (lowest price) | 16.8% | 21.1% |
| 2 | 11.2% | 11.0% |
| 3 | 7.8% | 7.1% |
| 4 | 6.6% | 4.7% |
| 5 (highest price) | 4.1% | 2.5% |

The share sold falls by 13 percentage points across the groups in the first column and by 19 percentage points in the second. Homes with high list prices also have better hidden quality (the correlation is 0.68), and quality attracts buyers. Thus, the first column understates how demand responds to price.

## What this market leaves out

- Homes sell at the list price. There is no negotiation.
- Price cuts arrive at random. In a real market, sellers cut prices in response to low demand.
- The predicted value uses the true effects of size, age and zone. A model estimated on real sales makes larger errors, as Step 2 shows.
- Nearly all homes sell within 26 weeks (97%), so the data contain few failed listings.
- The elasticity is the same for every home.
