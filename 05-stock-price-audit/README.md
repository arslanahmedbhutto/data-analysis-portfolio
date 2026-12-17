# ToffeeNut stock prices: an audit, then trend analysis

4,018 days of daily open, high, low, close and volume for a fictional ticker, labelled 2006–2021. The audit shows that the **last four years (999 rows) are a copy of 2006–2009 with the dates shifted 12 years**. Those rows are removed. The real 2006–2017 series is then analysed: moving averages, the 2008 crash and recovery, yearly returns and volatility, and how volume relates to price moves.

**→ [Open the notebook](analysis.ipynb)**

| | |
|---|---|
| ![Copied block](figures/copied_block.png) | ![Moving averages](figures/price_moving_averages.png) |
| ![Yearly returns](figures/yearly_returns.png) | ![Volume vs move](figures/volume_vs_move.png) |

Data: training dataset from a programming-for-data-analytics course (`data/toffeenut_prices.csv`).
