# Power-law shocks and least-action paths for stock volatility

A model of how much stock prices move, and what the most likely route to a big gain or loss looks like.

Most days in the market are calm, and a few are violent. It is the same pattern as forest fires: small ones are common, huge ones are rare but real. A bell curve treats huge moves as almost impossible. This project gives normal days a bell curve and rare shock days a **power law**, then borrows the **least-action** idea from physics to find the cheapest path to any chosen return.

**Main result:** trained on 2007 to 2022 and tested on 2023 to 2026, the model scored better than a standard GARCH model on 17 of 20 large US companies, and better than a bell curve on all 20. Against a stronger GARCH that also sees each day's high and low, it is about level. The rare shock days are what the model needs most. The data lean slightly towards a power law for their sizes, but do not prove it.

![How often big days happened, and what each model expected](results/long_big_days.png)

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

## Main test: 16 years of training, 4 years of prediction

- **Data:** daily prices of 20 large US companies, from an open [Yahoo Finance dataset](https://huggingface.co/datasets/defeatbeta/yahoo-finance-data) (licence ODC-BY). The closing prices match Nasdaq's own files on all but one of the shared days.
- **Training:** January 2007 to 30 December 2022, which includes the 2008 and 2020 crashes. Tesla starts in 2010 and Meta in 2012.
- **Test:** 3 January 2023 to 24 December 2026, 999 trading days. Each model was trained once and never refitted. Every forecast is for the next day and uses only earlier prices.
- The rules were fixed before any result of this test was seen. Parts of 2022 to 2026 had already been used in the smaller tests below, so these are not completely fresh years for the author, but the models never saw them in training.

| Average of all 20 | Daily log score (higher is better) | Lead of this model (± one standard error) | Companies where this model is better |
|---|---|---|---|
| **This model** | **2.6649** | | |
| GARCH with daily range | 2.6630 | 0.0019 ± 0.0019 | 14 of 20 |
| GARCH with daily range and a link between falls and volatility | 2.6621 | 0.0028 ± 0.0017 | 14 of 20 |
| GARCH-t | 2.6512 | 0.0137 ± 0.0029 | 17 of 20 |
| GARCH with that link | 2.6506 | 0.0143 ± 0.0024 | 18 of 20 |
| This model without shocks | 2.6425 | 0.0224 ± 0.0029 | 20 of 20 |
| Bell curve | 2.5075 | 0.157 ± 0.018 | 20 of 20 |

- The lead over GARCH-t is clear, and it appears in each of the 4 years.
- **The lead over GARCH with daily range is not clear.** It is no bigger than its error, and much of it comes from a few days, such as 4 April 2025.
- This model did worst on Intel, where every GARCH version beat it.
- Real moves landed inside the model's 90% range on 89.7% of days.

![Lead on each company](results/long_leads.png)

**How many big days did each model expect?** (19,980 company-days)

| Move larger than | Really happened | This model | Without shocks | GARCH-t | Bell curve |
|---|---|---|---|---|---|
| 5% | 611 | 543 | 477 | 640 | 540 |
| 10% | 81 | 67 | 28 | 82 | 7 |
| 15% | 20 | 16 | 2.7 | 20 | 0.0 |
| 20% | 8 | 5.0 | 0.4 | 6.7 | 0.0 |

GARCH-t counted the big days best. This model expected somewhat too few of them.

### Power law or bell curve for the shock sizes?

The same model was trained twice, once with power-law shock sizes and once with bell-curve sizes. Both have 14 numbers to fit.

| | Power law ahead by | Companies where the power law is better |
|---|---|---|
| 4 test years, per day | 0.0003 ± 0.0001 | 16 of 20 |
| 16 training years, total log-likelihood | 8.6 ± 6.2 | 13 of 20 |

To see what this test can detect, it was repeated on made-up stocks of the same length:

| | Power law ahead by, per stock |
|---|---|
| 6 made-up stocks with true power-law sizes | +0.8 ± 0.9 |
| 6 made-up stocks with true bell-curve sizes | −1.3 ± 0.4 |
| The 20 real stocks | +0.4 |

**Both results lean towards the power law, but the evidence is weak.** The gain in forecasts is very small, and the training result is only 1.4 times its error. An extra training step from every saved answer moved the 8.6 to 9.8 and left the 13 of 20 unchanged, so it does not come from one version being trained badly.

## Smaller test: 4 years of training, 1 year of prediction

The 20 companies come from technology, banking, health, energy, retail and industry. The list and the rules were fixed before the 18 new price files were opened, and every company is reported. Each was trained on 4 years and tested on 24 Dec 2025 to 24 Dec 2026.

| Average of all 20 | Daily log score (higher is better) | Lead of this model (± one standard error) | Companies where this model is better |
|---|---|---|---|
| **This model** | **2.535** | | |
| GARCH with daily range | 2.529 | 0.0066 ± 0.0022 | 14 of 20 |
| GARCH-t | 2.520 | 0.0148 ± 0.0029 | 17 of 20 |
| Bell curve | 2.433 | 0.103 ± 0.024 | 20 of 20 |

- GARCH-t was better on JPMorgan, NextEra and Coca-Cola.
- On the 18 new companies alone, the lead was 0.014 over GARCH-t and 0.006 over GARCH with range.
- Stocks move together, so the errors come from month-long blocks of the 20-company average, not from treating the companies as 20 separate experiments.

![Lead over GARCH on 20 companies](results/twenty_companies.png)

**How many big days did each model expect?**

| Move larger than | Really happened | This model | GARCH-t | Bell curve |
|---|---|---|---|---|
| 3 times the typical day | 89 | 72 | 72 | 14 |
| 4 times | 26 | 28 | 25 | 0.3 |
| 5 times | 12 | 12.5 | 10.6 | 0.0 |

This model and GARCH-t are about equally good at this. Both are far better than the bell curve. The numbers for each company are in [`results/twenty_companies.csv`](results/twenty_companies.csv).

## Which part gives the lead in the smaller test?

Each part was switched off in turn. Every version was retrained on the same 4 years and tested on the same unseen year. The rules were fixed before the results were seen.

| Version | Average score | Lead of the full model (± one standard error) | Full model better on |
|---|---|---|---|
| **Full model** | **2.5352** | | |
| Shock sizes follow a bell curve, not a power law | 2.5351 | 0.0001 ± 0.0001 | 12 of 20 |
| No link between falling prices and rising volatility | 2.5335 | 0.0017 ± 0.0012 | 17 of 20 |
| No shocks at all | 2.5171 | 0.0180 ± 0.0067 | 20 of 20 |
| *Stronger rival:* GARCH with that link | 2.5204 | 0.0148 ± 0.0025 | 17 of 20 |
| *Stronger rival:* GARCH with that link and the daily range | 2.5291 | 0.0060 ± 0.0019 | 14 of 20 |

- **Having shock days is what matters most.** Without them, the model expects about 1 move larger than 5 times the typical day. With them it expects 12.5, and 12 really happened. Without shocks, the model is no better than GARCH-t.
- **This test cannot tell a power law from a bell curve for the shock sizes.** The same was true on 8 made-up stocks where the power law was real by design, so 4 years of data is too short to show the difference. That is why the 20-year test above was done.
- The model still leads when GARCH also links falling prices to rising volatility.

## A closer look at Google and Nvidia

![Possible futures, the least-action path and the real price](results/real_futures.png)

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

- All 20 companies are large US ones that still exist today, so companies that failed are missing.
- The lead over plain GARCH-t is steady but small. Against GARCH with daily range there is no clear lead.
- The shock days are clearly needed. The evidence that their sizes follow a power law is weak.
- The model expected fewer very big days than really happened.
- It estimates risk. It does not predict whether a price will go up or down, and its middle forecast for 2026 was too high for both Google and Nvidia.
- The power-law number $c$ is hard to measure, because big shocks are rare.
- Adding shock direction made sense, but improved the average score on the 20 companies by less than 0.001.
- GARCH-t also has fat tails, and counted big days at least as well as this model.
- The least-action part has not been shown to improve forecasts.

## Files

| File | What it does |
|---|---|
| `model.py` | The model: training, forecasts, possible futures and least action |
| `garch.py` | The rival GARCH models |
| `real_test.py` | Trains on 4 years of real prices and tests on the last year |
| `real_extra.py` | Looks at the biggest days and compares with the older model |
| `figures.py` | Draws the Google and Nvidia graphs |
| `many_stocks.py` | The same test on 20 companies |
| `many_figure.py` | Draws the 20-company graph |
| `parts_test.py` | Switches off one part of the model at a time |
| `long_test.py` | The main test: 16 years of training, 4 years of prediction |
| `long_figure.py` | Draws the graphs of the main test |
| `get_long.py` | Downloads the 20 years of prices |
| `fast_filter.py` | A faster version of the training code, checked against the original |
| `fit_check.py` | Checks that both versions in the main test were fully trained |
| `power_check.py` | Makes the made-up stocks for the main test |
| `made_up_test.py` | The test on made-up stocks |
| `checks.py` | Checks the formulas by brute force and simulation |
| `model_no_direction.py` | The older model, where shocks have no separate direction |

## Run it

Made with Python 3.15.

```bash
pip install -r requirements.txt
python checks.py
```

**Main test.** The prices download by themselves. The training took about an hour on a laptop, using 9 cores, so stop the computer from sleeping.

```bash
pip install duckdb
python get_long.py
python long_test.py fit GOOGL NVDA AAPL MSFT AMZN META TSLA INTC JPM GS JNJ PFE XOM CVX NEE WMT KO BA CAT DIS power0 bell0 power1 bell1 power2 bell2 power3 bell3 power4 bell4 power5 bell5
python long_test.py summary
python long_figure.py
python fit_check.py
```

**Smaller tests.** For Google and Nvidia, download 5 years of history for [GOOGL](https://www.nasdaq.com/market-activity/stocks/googl/historical) and [NVDA](https://www.nasdaq.com/market-activity/stocks/nvda/historical), and save the files as `data/GOOGL.csv` and `data/NVDA.csv`. The price files are not included here because the data belongs to Nasdaq. A later download covers different dates, so the numbers will differ.

```bash
python real_test.py GOOGL data/GOOGL.csv
python real_test.py NVDA data/NVDA.csv
python real_extra.py GOOGL
python real_extra.py NVDA
python figures.py
```

For the 20-company test, save the other 18 files in `data/` in the same way (the list is at the top of `many_stocks.py`). Each company takes about 5 minutes, and 8 run at once.

```bash
python many_stocks.py fit GOOGL NVDA AAPL MSFT AMZN META TSLA INTC JPM GS JNJ PFE XOM CVX NEE WMT KO BA CAT DIS
python many_stocks.py summary
python many_figure.py
```

Then, to switch off one part at a time (this uses the results above):

```bash
python parts_test.py fit GOOGL NVDA AAPL MSFT AMZN META TSLA INTC JPM GS JNJ PFE XOM CVX NEE WMT KO BA CAT DIS fake0 fake1 fake2 fake3 fake4 fake5 fake6 fake7
python parts_test.py summary
```

`python made_up_test.py` repeats the made-up test. It took about 26 minutes on a laptop.

## Next steps

- Test the power law on many more companies, including ones that failed
- Find out why the model expects too few very big days
- Measure how uncertain each fitted number is

## About

By Siddhartha, a 2nd-year student at NIT Durgapur. The idea of combining power-law shocks with least action, and the choice of a stock return as the target, are mine. I used an AI assistant (Claude) to write much of the code and to check the maths.

This is a student research project, not investment advice.
