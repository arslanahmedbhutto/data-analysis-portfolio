# %% [markdown]
# # ToffeeNut stock prices: auditing 16 years of daily data before analysing it
#
# **Brief:** explore 16 years of daily prices (2006–2021) for a company with the fictional ticker "ToffeeNut": how the price and trading volume behave, and how they relate.
#
# **Data:** 4,018 trading days of open, high, low, close and volume.
#
# Before any trend analysis, the file is audited. The audit finds that **the last four years are not real**: they are a copy of 2006–2009 with the dates moved forward 12 years. All of the analysis therefore uses 2006–2017 only.

# %%
import sys
sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import style
from common.style import BLUE, ORANGE, MUTED, INK_2

style.apply()
PRICES = ["Open", "High", "Low", "Close"]
COLS = PRICES + ["Volume"]

raw = pd.read_csv("data/toffeenut_prices.csv")
raw["Date"] = pd.to_datetime(raw["Date"], format="%m/%d/%Y")
print(raw.shape, "|", raw["Date"].min().date(), "to", raw["Date"].max().date())
print("Ticker values:", raw["Name"].unique())
raw.head()

# %% [markdown]
# ## 1. Data quality checks

# %%
print("Missing values:", raw[COLS].isna().sum()[lambda s: s > 0].to_dict())
print("Duplicate dates:", raw["Date"].duplicated().sum())
print("Already in date order:", raw["Date"].is_monotonic_increasing)
bad_ohlc = raw[(raw["Open"] > raw["High"]) | (raw["Open"] < raw["Low"]) |
               (raw["Close"] > raw["High"]) | (raw["Close"] < raw["Low"])]
print("Rows where open/close fall outside the day's high-low range:", len(bad_ohlc))
bad_ohlc

# %% [markdown]
# No duplicate dates. But duplicate **values** tell a different story: almost a thousand rows have exactly the same open, high, low, close and volume as another row.

# %%
dup_values = raw.duplicated(subset=COLS, keep="first")
print("Rows whose five values repeat an earlier row:", dup_values.sum())
print("First repeated row:", raw.loc[dup_values, "Date"].min().date())

# %% [markdown]
# **Problem: 2018–2021 is a copy of 2006–2009.** Line the two periods up row by row: they match on every value, and each date is exactly 4,383 days (12 years) later. The only differences are cells blanked out in one copy and not the other.

# %%
early = raw[raw["Date"] < "2010-01-01"].reset_index(drop=True)
late = raw[raw["Date"] >= "2018-01-01"].reset_index(drop=True)
n = len(late)
same = (early[COLS].iloc[:n].fillna(-1).values == late[COLS].fillna(-1).values).all(axis=1)
both_complete = early[COLS].iloc[:n].notna().all(axis=1).values & late[COLS].notna().all(axis=1).values
offset = (late["Date"] - early["Date"].iloc[:n]).dt.days

print(f"2018+ rows: {n}")
print(f"Identical to the row 12 years earlier: {same.sum()} ({same.mean():.1%})")
print(f"Identical where neither copy has a blank: {same[both_complete].mean():.1%}")
print("Date offset (days):", offset.unique())
pd.concat([early.head(3).assign(period="2006"), late.head(3).assign(period="2018")])

# %%
fig, ax = plt.subplots(figsize=(11, 4.2))
real = raw[raw["Date"] < "2018-01-01"]
copy = raw[raw["Date"] >= "2018-01-01"]
ax.plot(real["Date"], real["Close"], color=BLUE, lw=1.4, label="2006–2017 (kept)")
ax.plot(copy["Date"], copy["Close"], color=ORANGE, lw=1.4, label="2018–2021: copy of 2006–2009 (removed)")
ax.axvspan(pd.Timestamp("2018-01-01"), raw["Date"].max(), color=ORANGE, alpha=0.08, lw=0)
ax.set_title("The last four years repeat the first four")
ax.set_ylabel("Close price")
ax.legend(loc="upper left")
style.save(fig, "copied_block")
plt.show()

# %% [markdown]
# ### Cleaning
#
# 1. Drop the copied 2018–2021 rows. Analysing them would invent a 42% crash on 2 January 2018 and repeat the 2008 crisis.
# 2. Fill the remaining gaps from the previous trading day (forward fill). The data is in date order, so no value comes from the future.
# 3. Fix the one row where the open is above the high, by raising the high to the open.

# %%
df = raw[raw["Date"] < "2018-01-01"].drop(columns="Name").sort_values("Date").set_index("Date")
print("Missing values left after dropping the copy:", int(df.isna().sum().sum()))
df = df.ffill()
df["High"] = df[["Open", "High"]].max(axis=1)
print(df.shape, "| missing:", int(df.isna().sum().sum()))
df.describe().round(2)

# %% [markdown]
# **One more thing to know:** on 1 February 2008 the price jumps 48% in one day, on the highest volume in the file (438M shares, 19× the median). Prices stay at the new level afterwards, so it is kept. It may be a real event or an error in the source, and it is flagged where it affects results.

# %%
ret = df["Close"].pct_change()
jump = ret.abs().idxmax()
print(f"Largest daily move: {ret[jump]:+.1%} on {jump.date()}, volume {df.loc[jump, 'Volume']/1e6:.0f}M "
      f"(median {df['Volume'].median()/1e6:.0f}M)")
df.loc[jump - pd.Timedelta(days=4): jump + pd.Timedelta(days=4)]

# %% [markdown]
# ## 2. Price over 2006–2017

# %%
df["MA50"] = df["Close"].rolling(50).mean()
df["MA200"] = df["Close"].rolling(200).mean()

fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(df.index, df["Close"], color=MUTED, lw=0.9, label="Daily close")
ax.plot(df.index, df["MA50"], color=BLUE, lw=1.6, label="50-day average")
ax.plot(df.index, df["MA200"], color=ORANGE, lw=1.6, label="200-day average")
ax.set_title("Close price with 50- and 200-day moving averages")
ax.set_ylabel("Close price")
ax.legend(loc="upper left")
style.save(fig, "price_moving_averages")
plt.show()

low_day = df["Close"].idxmin()
print(f"Low: {df['Close'].min():.2f} on {low_day.date()} | "
      f"start {df['Close'].iloc[0]:.2f} | end {df['Close'].iloc[-1]:.2f} | "
      f"high {df['Close'].max():.2f} on {df['Close'].idxmax().date()}")

# %%
peak = df["Close"].cummax()
drawdown = df["Close"] / peak - 1
print(f"Worst fall from a previous peak: {drawdown.min():.0%} (bottom on {drawdown.idxmin().date()})")
recovered = df.index[(df.index > drawdown.idxmin()) & (df["Close"] >= peak[drawdown.idxmin()])]
print("Back above the old peak on:", recovered[0].date() if len(recovered) else "not within the data")

years = (df.index[-1] - df.index[0]).days / 365.25
cagr = (df["Close"].iloc[-1] / df["Close"].iloc[0]) ** (1 / years) - 1
print(f"Compound annual growth of the price, 2006–2017: {cagr:.1%} a year")

# %% [markdown]
# ## 3. Year-by-year returns and volatility

# %%
yearly = df["Close"].resample("YE").last()
yearly_ret = yearly.pct_change()
yearly_ret.iloc[0] = yearly.iloc[0] / df["Close"].iloc[0] - 1  # 2006: from the first trading day
vol = ret.groupby(ret.index.year).std() * np.sqrt(252)

summary = pd.DataFrame({"return": yearly_ret.values, "volatility": vol.values}, index=vol.index)

fig, ax = plt.subplots(figsize=(11, 3.8))
colors = [BLUE if r >= 0 else ORANGE for r in summary["return"]]
ax.bar(summary.index, summary["return"] * 100, color=colors, width=0.7)
ax.axhline(0, color=INK_2, lw=0.8)
for x, r in zip(summary.index, summary["return"]):
    ax.text(x, r * 100 + (2 if r >= 0 else -2), f"{r:+.0%}", ha="center",
            va="bottom" if r >= 0 else "top", fontsize=9, color=INK_2)
ax.set_xticks(summary.index)
ax.set_title("Price change per calendar year")
ax.set_ylabel("Return (%)")
ax.margins(y=0.15)
style.save(fig, "yearly_returns")
plt.show()

summary.style.format("{:+.1%}")

# %% [markdown]
# ## 4. Does volume move with price?
#
# The original analysis correlated volume with the **level** of the price (r ≈ −0.15) and the open/high/low/close columns with each other (r > 0.999, which only says they are prices from the same day). A more useful question is whether **big moves** come with heavy trading.

# %%
moves = pd.DataFrame({"abs_move": ret.abs() * 100, "volume": df["Volume"] / 1e6}).dropna()
r_level = df["Close"].corr(df["Volume"])
r_move = moves["abs_move"].corr(moves["volume"], method="spearman")
print(f"Volume vs price level (Pearson): {r_level:+.2f}")
print(f"Volume vs size of the day's move (Spearman): {r_move:+.2f}")

moves["move_band"] = pd.qcut(moves["abs_move"], 5, labels=["smallest 20%", "2nd", "3rd", "4th", "largest 20%"])
by_band = moves.groupby("move_band", observed=True)["volume"].median()

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(by_band.index.astype(str), by_band.values, color=BLUE, width=0.65)
for i, v in enumerate(by_band.values):
    ax.text(i, v + 0.4, f"{v:.0f}M", ha="center", va="bottom", fontsize=9, color=INK_2)
ax.set_title("Bigger daily moves come with more trading")
ax.set_xlabel("Days grouped by size of the price move")
ax.set_ylabel("Median volume (millions of shares)")
ax.margins(y=0.12)
style.save(fig, "volume_vs_move")
plt.show()
by_band.round(1)

# %% [markdown]
# ## Findings
#
# - **The file contains four years of fake data.** 2018–2021 (999 rows) repeats 2006–2009 value for value, shifted forward 12 years. Analysing the full file as given would show a 42% crash at the start of 2018 and a second financial crisis.
# - **The real 2006–2017 series** falls from about 41 to 8.95 in November 2008 (−79% from its peak), only climbs back above its old peak in October 2014, and ends 2017 near 70: about 4.6% a year overall.
# - **2008 was the worst year (−48%) and the most volatile** (80% annualised, still 63% without the 1 February jump). The best years were 2013 (+103%) and 2017 (+81%).
# - **Volume tracks the size of the move, not the price level.** The days with the largest 20% of moves trade about 1.8× the volume of the quietest days (median 26.5M vs 14.6M shares).
# - **Open, high, low and close are almost perfectly correlated**, which is expected and says nothing about what drives the price.
