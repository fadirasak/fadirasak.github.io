# Email A/B Test

**Do marketing emails make people buy more, or was it luck?**

[Open the interactive app](https://fadirasak.github.io/ab-test/) · [Read the notebook](https://fadirasak.github.io/ab-test/notebook.html)

![The app, showing buyers per 1,000 customers for each email group](screenshot.png)

## The question

An online shop split 64,000 past customers into three random groups. One got an email about men's products, one got an email about women's products, and one got no email. The shop then recorded visits, purchases and spend for two weeks.

## What I found

| | Men's email | Women's email | No email |
|---|---|---|---|
| Visited the website | 18.3% | 15.1% | 10.6% |
| Purchased | 1.25% | 0.88% | 0.57% |
| Average spend per customer | $1.42 | $1.08 | $0.65 |

- **The men's email more than doubled purchases** compared with no email (z = 7.4), and added about $0.77 per customer.
- **Both emails beat no email** on visits, purchases and spend.
- **The men's email brought more visits and purchases than the women's**, but its lead in spend is not proven (score 2.16, below the cut-off of 2.39).
- **Checking results early is risky.** In 2,000 simulated tests with no real difference, checking 10 times raised false winners from 6% to 21%. Stricter cut-offs brought them back to 6%.

## How I tested it

1. **Data model:** a star schema with one customer table and four dimension tables.
2. **Fair split:** a chi-square test on the group sizes (p = 0.90) and a comparison of the groups before the email.
3. **Real or luck:** two-proportion z-tests for visits and purchases, and a two-sample test on means for spend. The cut-off is 2.39 instead of 1.96, because each metric has three comparisons (Bonferroni).
4. **Peeking:** simulated A/A tests, with O'Brien-Fleming cut-offs as the fix.
5. **CUPED:** tried, but past spend barely predicts spend here (correlation 0.02), so it removed less than 0.1% of the noise.

## Limits

- The data has no dates, so the order in which customers arrive in the peeking section is simulated.
- Results for smaller customer groups in the app are for ideas, not proof. The main test used everyone.
- Two weeks of results can't show whether the effect lasts.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/). The notebook lists its own libraries and downloads the data.

```bash
uvx marimo edit --sandbox ab_test.py
```

## Built with

Python (Polars, NumPy), SQL (DuckDB) and marimo for the analysis. The app is a marimo Studio view in React, built with the help of an AI coding agent.

## Data

[Kevin Hillstrom's MineThatData E-Mail Analytics and Data Mining Challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html), a public dataset.
