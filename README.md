# Power-law shocks and least-action paths for stock volatility

A model of how much stock prices move, and what the most likely route to a big gain or loss looks like.

Most days in the market are calm, and a few are violent. It is the same pattern as forest fires: small ones are common, huge ones are rare but real. A bell curve treats huge moves as almost impossible. This project gives normal days a bell curve and rare shock days a **power law**, then borrows the **least-action** idea from physics to find the cheapest path to any chosen return.

**Result in one line:** trained on 4 years and tested on a year it had never seen, the model beat a standard GARCH model on Nvidia, was about level with it on Google, and was far better than a bell curve on both.

![Possible futures, the least-action path and the real price](results/real_futures.png)

## The model

Let $v_t = e^{x_t}$ be the volatility on day $t$: the typical size of that day's move.

**Daily return**

$$r_t = \mu + v_t(m + w_t)$$

**Tomorrow's volatility**, pulled back to its normal level like a spring

$$x_{t+1} = x_t - \kappa(x_t - \bar{x}) + \sigma u_t$$

**The two kicks**

| | Volatility kick $u_t$ | Price kick $w_t$ |
|---|---|---|
| Normal day | $z_1$ | $z_2$ |
| Shock day (chance $\lambda$) | $z_1 + J$ | $z_2 + DgJ + s\varepsilon$ |

- $z_1, z_2, \varepsilon$ are bell-curve kicks. $z_1$ and $z_2$ are linked, because volatility tends to rise when prices fall.
- $D$ is the **direction** of the shock: $+1$ (price jumps up) or $-1$ (price drops). The model learns the chance of each.
- Volatility jumps **up** on every shock day, whichever way the price goes.
- $m$ keeps the average return equal to $\mu$. It is called `k0` in the code.

**The power law.** A shock multiplies volatility by $k = e^{\sigma J}$, where

$$P(k > K) = \left(\frac{k_{\min}}{K}\right)^{c}$$

Small shocks are common and giant ones are rare, but never impossible. There is no fixed line between a normal day and a shock day: the model works out the probability of each.

## Least action

Every path of kicks has a cost, called the action. Unlikely kicks cost more:

$$S = \sum_t -\ln \frac{p(u_t, w_t)}{p(0,0)}$$

The program finds the path with the smallest $S$ that ends at a chosen total return. It answers *"what is the most likely way to lose 40%?"*, which is close to what banks call reverse stress testing.

The power law matters here. With only a bell curve, a big kick costs its size squared, so the cheapest path usually spreads a move over many small steps. With a power law, one large shock costs much less, so a single jump can become the cheapest path.

This is *inspired by* Feynman's path integrals. The paths here are weighted by ordinary probabilities, not quantum amplitudes. **The least-action path is not a forecast.**

## Test on real prices

- **Data:** daily Google (GOOGL) and Nvidia (NVDA) prices from Nasdaq.com
- **Training:** 29 Dec 2021 to 23 Dec 2025
- **Test:** 24 Dec 2025 to 24 Dec 2026 (252 trading days)
- The test rules were fixed before the data was opened, and nothing was refitted during the test year.

**Average daily log score** (higher is better)

| | This model | GARCH-t | GARCH with daily range | Bell curve |
|---|---|---|---|---|
| Google | **2.511** | 2.504 | 2.505 | 2.392 |
| Nvidia | **2.209** | 2.175 | 2.191 | 1.979 |

This model also uses each day's high and low, which normal GARCH does not, so "GARCH with daily range" is the fairer rival.

| Lead of this model (± one standard error) | over GARCH-t | over GARCH with range |
|---|---|---|
| Google | 0.008 ± 0.011 | 0.007 ± 0.007 |
| Nvidia | 0.034 ± 0.014 | 0.018 ± 0.016 |

Only the Nvidia lead over GARCH-t is clearly bigger than its error.

**Other results**

- Real moves landed inside the model's 90% range on 88% (Google) and 89% (Nvidia) of days.
- On 23 November 2026 Nvidia rose 31.5% in one day. That morning, the model gave a jump that large a chance of about 1 in 560. GARCH-t said about 1 in 4,600, and the bell curve said it was practically impossible.
- There were 8 moves larger than 3 times the typical size. This model expected 6.2, GARCH-t 6.4 and the bell curve about 1.

![Daily moves and the model's 90% range](results/real_daily_moves.png)

## Test on made-up stocks

12 made-up stocks in each of three kinds of market, trained on 4 years and tested on the 5th:

| Market | This model | GARCH-t | Stocks won |
|---|---|---|---|
| Follows this model's rules | **1.760** | 1.739 | 12 of 12 |
| Follows neither model | **2.535** | 2.514 | 10 of 12 |
| Follows GARCH's rules | 2.495 | **2.502** | 1 of 12 |

## Limits

- Two stocks and one test year are too few to prove that the model is better.
- It estimates risk. It does not predict whether a price will go up or down, and its middle forecast for the test year was too high for both stocks.
- The power-law number $c$ is hard to measure, because big shocks are rare.
- Adding shock direction made sense, but improved the score on these two stocks by less than 0.001.
- The power law and GARCH-t were equally good at counting big days, because GARCH-t has fat tails too.
- The least-action part has not been shown to improve forecasts.

## Files

| File | What it does |
|---|---|
| `model.py` | The model: training, forecasts, possible futures and least action |
| `garch.py` | The rival GARCH models |
| `real_test.py` | Trains on 4 years of real prices and tests on the last year |
| `real_extra.py` | Looks at the biggest days and compares with the older model |
| `figures.py` | Draws the graphs |
| `made_up_test.py` | The test on made-up stocks |
| `checks.py` | Checks the formulas by brute force and simulation |
| `model_no_direction.py` | The older model, where shocks have no separate direction |

## Run it

Made with Python 3.15.

```bash
pip install -r requirements.txt
python checks.py
```

For the real test, download 5 years of history for [GOOGL](https://www.nasdaq.com/market-activity/stocks/googl/historical) and [NVDA](https://www.nasdaq.com/market-activity/stocks/nvda/historical), and save the files as `data/GOOGL.csv` and `data/NVDA.csv`. The price files are not included here because the data belongs to Nasdaq. A later download covers different dates, so the numbers will differ.

```bash
python real_test.py GOOGL data/GOOGL.csv
python real_test.py NVDA data/NVDA.csv
python real_extra.py GOOGL
python real_extra.py NVDA
python figures.py
```

`python made_up_test.py` repeats the made-up test. It took about 26 minutes on a laptop.

## Next steps

- Test 10 to 20 more stocks with the same rules
- Measure how uncertain each fitted number is

## About

By Siddhartha, a 2nd-year student at NIT Durgapur. The idea of combining power-law shocks with least action, and the choice of a stock return as the target, are mine. I used an AI assistant (Claude) to write much of the code and to check the maths.

This is a student research project, not investment advice.
