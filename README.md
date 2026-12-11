# Labor Market Elasticity Dashboard

How does U.S. employment move with real wages and aggregate demand, and does that differ across industries and states? This Streamlit app pulls labor-market data from FRED and BLS, estimates those relationships, and shows how they change over time.

The estimates are reduced-form associations, **not causal effects** (see [How to read the numbers](#how-to-read-the-numbers)).

## What it shows

| Tab | Contents |
|---|---|
| **Overview** | Unemployment, CPI inflation, real wage growth and payroll growth, each stamped with the month it refers to |
| **Elasticities** | Wage and demand elasticities for every industry or state with 95% intervals, a pooled panel estimate, and a plot showing which months drive any one estimate |
| **Over time** | The same elasticities re-estimated on a rolling window that ends at the newest data |
| **Data and methods** | Source, last observation, fetch time and status for each series, CSV downloads, and the model written out |

In the sidebar you can switch between industries and states, measure changes over 1, 3 or 12 months, choose the demand control, and include or exclude the pandemic.

## How it works

1. **Pull.** Series come from the FRED and BLS APIs; no data is stored in the repository. They are cached for a few hours, so a new release shows up without any code change.
2. **Prepare.** Hourly earnings are deflated by the CPI and every variable is turned into a log change over the chosen horizon.
3. **Estimate.** For each industry or state *i* and horizon of *h* months:

   ```
   Δh log(E_it) = α_i + η_i · Δh log(W_it / P_t) + γ_i · Δh log(Y_t) + ε_it
   ```

   `E` is employment, `W` average hourly earnings, `P` the CPI, and `Y` a demand proxy (real consumer spending or industrial production). **η** and **γ** are the wage and demand elasticities.
4. **Quantify uncertainty.** Standard errors are Newey-West, with lags that cover the overlap between *h*-month changes. Rolling estimates repeat the regression on trailing windows of 36 to 120 months.

The **pooled estimate** replaces the demand proxy with month fixed effects and adds unit fixed effects, with errors clustered by unit. It identifies η only from units whose real wages moved differently in the same month.

### Choices behind the estimates

- **Pandemic.** In spring 2020 low-wage workers were laid off first, so average earnings jumped as employment collapsed, which produces a large spurious negative elasticity. Changes overlapping March 2020 to June 2021 are dropped by default.
- **Seasonality.** Industry series are already seasonally adjusted. State earnings are not, so state models add month dummies at horizons under 12 months.
- **Missing months.** Series sit on a gap-free monthly index, so a gap removes observations instead of silently stretching a change. Short CPI gaps, such as October 2025, are bridged log-linearly.
- **Outages.** If a source is down, the app uses the last cached copy and marks the series as stale.

## How to read the numbers

Wages and employment are determined together, so one equation cannot separate labor demand from labor supply. A negative η means wage-side shocks dominated in that unit and period; a positive η means demand-side shocks did. Average earnings also move when the mix of workers changes, not only when pay does.

The demand proxy is not exogenous either. Consumer spending and industrial production both depend on employment, so γ is not the causal effect of demand, and any bias there can carry into η.

Newey-West intervals are too narrow with 12-month overlapping changes: a nominal 95% interval covered roughly 85% of the time in the test suite's simulation. Clustered errors are unreliable with only ten industries, so the pooled interval uses a *t* distribution with G − 1 degrees of freedom; the tests do not measure how well that works.

## Testing

The app only displays real data. The tests are the one place simulated data appears. They check that the estimator recovers a *known* elasticity, that rolling windows track a planted break, that month dummies remove planted seasonality, that the hand-written standard errors match `statsmodels`, and that the data clients handle missing values and outages.

## Code

```
app.py                     Streamlit front end
labordash/
  config.py                Every FRED and BLS series identifier
  sources.py               API clients, retries, cache
  pipeline.py              Panel construction, real wages, log changes
  elasticity.py            OLS, Newey-West, rolling windows, pooled fixed effects
  charts.py                Plotly figures
  refresh.py               Command-line snapshot of estimates to CSV
tests/                     pytest suite
```

<details>
<summary><b>Run it yourself</b></summary>

```bash
git clone https://github.com/economirtrics/labor-elasticity-dashboard
cd labor-elasticity-dashboard
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

No API keys are needed. Free [FRED](https://fred.stlouisfed.org/docs/api/api_key.html) and [BLS](https://data.bls.gov/registrationEngine/) keys raise the request limits; set `FRED_API_KEY` and `BLS_API_KEY` as environment variables or Streamlit secrets. Run the tests with `pip install -r requirements-dev.txt && pytest -q`.

</details>

## Next steps

- Study the effect of state minimum-wage changes, with a design suited to staggered increases of different sizes.
- Find an instrument or policy experiment that separates labor supply from labor demand.
- Add metro areas and three-digit industries.

## Data sources

U.S. Bureau of Labor Statistics (Current Employment Statistics, State and Area Employment, Current Population Survey, Consumer Price Index); U.S. Bureau of Economic Analysis (real personal consumption expenditures); Board of Governors of the Federal Reserve System (industrial production); retrieved through FRED, Federal Reserve Bank of St. Louis, and the BLS Public Data API. This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of St. Louis.
