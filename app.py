import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from math import sqrt
from dataclasses import dataclass


# -------------------------
# Helpers
# -------------------------
def _norm_ppf(p: float) -> float:
    # Inverse CDF for standard normal using Acklam approximation (no SciPy dependency)
    # Source: Peter J. Acklam approximation (widely used)
    # Works for 0<p<1
    if not (0.0 < p < 1.0):
        raise ValueError("p must be between 0 and 1")

    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]

    plow = 0.02425
    phigh = 1 - plow

    if p < plow:
        q = sqrt(-2 * np.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    if p > phigh:
        q = sqrt(-2 * np.log(1 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)

    q = p - 0.5
    r = q*q
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5])*q / \
           (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)


def parse_tickers(ticker_text: str) -> list[str]:
    # Accept comma or space separated tickers
    raw = [t.strip().upper() for t in ticker_text.replace("\n", ",").replace(" ", ",").split(",")]
    return [t for t in raw if t]


def normalize_weights(w: np.ndarray) -> np.ndarray:
    w = np.array(w, dtype=float)
    if np.any(w < 0):
        raise ValueError("Weights must be non-negative.")
    s = w.sum()
    if s <= 0:
        raise ValueError("Sum of weights must be > 0.")
    return w / s


def download_adjclose(tickers: list[str], start: str) -> pd.DataFrame:
    df = yf.download(tickers, start=start, progress=False, auto_adjust=True)
    if df.empty:
        raise ValueError("No data downloaded. Check tickers or internet.")
    # yfinance returns different shapes for single vs multiple tickers
    if isinstance(df.columns, pd.MultiIndex):
        px = df["Close"].copy()
    else:
        px = df[["Close"]].copy()
        px.columns = tickers if len(tickers) == 1 else ["Close"]
    px = px.dropna(how="all")
    # Ensure columns are tickers
    if px.shape[1] == 1 and len(tickers) == 1:
        px.columns = tickers
    return px


def portfolio_returns(prices: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    rets = prices.pct_change().dropna()
    # Align columns to weights (assumes same ordering)
    port = rets.values @ weights
    return pd.Series(port, index=rets.index, name="port_ret")


def historical_var_es(returns: pd.Series, alpha: float) -> tuple[float, float]:
    """
    returns: daily returns (can be windowed)
    alpha: confidence level (e.g., 0.99). We compute left-tail quantile at (1-alpha).
    VaR reported as positive number (loss).
    """
    q = np.quantile(returns.values, 1 - alpha)
    var = -q
    tail = returns[returns <= q]
    es = -tail.mean() if len(tail) > 0 else np.nan
    return float(var), float(es)


def gaussian_var_es(returns: pd.Series, alpha: float) -> tuple[float, float]:
    """
    Parametric VaR/ES assuming normal returns.
    """
    mu = returns.mean()
    sigma = returns.std(ddof=1)
    z = _norm_ppf(1 - alpha)  # negative
    var = -(mu + sigma * z)
    # ES for Normal: ES = -(mu + sigma * phi(z)/(1-alpha)), with z = Phi^{-1}(1-alpha)
    phi = (1 / sqrt(2*np.pi)) * np.exp(-0.5 * z*z)
    es = -(mu + sigma * (phi / (1 - alpha)))
    return float(var), float(es)


def scale_horizon(x: float, horizon_days: int) -> float:
    # sqrt-time scaling for VaR/ES (common approximation)
    return float(x * sqrt(horizon_days))


def rolling_backtest(returns: pd.Series, alpha: float, method: str, window: int, horizon_days: int) -> pd.DataFrame:
    """
    Backtest 1-day VaR threshold rolling; for horizon>1, we still use sqrt scaling on VaR threshold.
    (Simple and interview-safe; avoids complex overlapping-horizon backtests.)
    """
    r = returns.copy().dropna()
    out = []
    for i in range(window, len(r)):
        train = r.iloc[i-window:i]
        if method == "Historical":
            var1, _ = historical_var_es(train, alpha)
        else:
            var1, _ = gaussian_var_es(train, alpha)

        varH = scale_horizon(var1, horizon_days)
        realized = -r.iloc[i]  # realized loss (positive if return negative)
        exception = 1 if realized > varH else 0
        out.append((r.index[i], varH, realized, exception))

    bt = pd.DataFrame(out, columns=["date", "VaR_threshold", "realized_loss", "exception"]).set_index("date")
    return bt


# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(layout="wide")
st.title("Value-at-Risk (VaR) & Expected Shortfall (ES) — Portfolio Market Risk Dashboard")

st.markdown("""
### What this model does

This tool estimates **downside risk** for a portfolio using two standard market-risk measures:

- **Value-at-Risk (VaR)**: the loss level that is exceeded with probability *(1 − confidence)* over a given horizon  
- **Expected Shortfall (ES / CVaR)**: the **average loss in the tail**, conditional on exceeding VaR

You can compare **Historical** and **Parametric (Gaussian)** approaches and run a simple **rolling backtest**
to count VaR exceptions.
""")

st.sidebar.header("Portfolio & Risk Settings")

tickers_text = st.sidebar.text_area("Tickers (comma or space separated)", value="SPY, AAPL, MSFT")
start = st.sidebar.text_input("Start date (YYYY-MM-DD)", value="2018-01-01")

alpha = st.sidebar.selectbox("Confidence level", options=[0.95, 0.99], index=1)
horizon_days = st.sidebar.slider("Horizon (days)", 1, 10, 1)
window = st.sidebar.slider("Lookback window (trading days)", 60, 756, 252, step=21)

method = st.sidebar.radio("Risk model", ["Historical", "Parametric (Gaussian)"], index=0)

st.sidebar.subheader("Weights")
st.sidebar.caption("Enter weights aligned with your ticker order. They will be normalized to sum to 1.")

tickers = parse_tickers(tickers_text)
default_w = [round(1/len(tickers), 3)] * len(tickers) if len(tickers) > 0 else []

weights_input = []
for i, t in enumerate(tickers):
    w = st.sidebar.number_input(f"Weight: {t}", min_value=0.0, max_value=1.0,
                                value=float(default_w[i]) if i < len(default_w) else 0.0,
                                step=0.01)
    weights_input.append(w)

run = st.sidebar.button("Compute VaR / ES")

if run:
    try:
        w = normalize_weights(np.array(weights_input, dtype=float))

        with st.spinner("Downloading prices and computing portfolio returns..."):
            prices = download_adjclose(tickers, start)
            # Ensure column order matches tickers
            prices = prices.loc[:, tickers]
            pret = portfolio_returns(prices, w)

        # Use last `window` observations for point estimate
        if len(pret) < window + 5:
            st.warning("Not enough data for the selected lookback window. Try an earlier start date or smaller window.")
            st.stop()

        sample = pret.iloc[-window:]

        if method == "Historical":
            var1, es1 = historical_var_es(sample, alpha)
        else:
            var1, es1 = gaussian_var_es(sample, alpha)

        varH = scale_horizon(var1, horizon_days)
        esH = scale_horizon(es1, horizon_days) if np.isfinite(es1) else np.nan

        # -------- Metrics --------
        st.subheader("Risk Estimates")
        st.write("VaR and ES are reported as **positive loss amounts** for the chosen horizon.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Method", method)
        c2.metric(f"VaR ({int(alpha*100)}%) — {horizon_days}d", f"{varH:.4f}")
        c3.metric(f"ES ({int(alpha*100)}%) — {horizon_days}d", f"{esH:.4f}" if np.isfinite(esH) else "N/A")
        c4.metric("Sample window (days)", f"{window}")

        # -------- Plot: Return distribution with VaR line --------
        st.subheader("Return Distribution and VaR Threshold")
        st.write(f"""
This histogram shows portfolio **daily returns** over the lookback window.  
The vertical line marks the estimated **VaR cutoff** (left-tail). Returns worse than this cutoff are VaR exceedances.
""")

        fig1 = plt.figure(figsize=(10, 4))
        plt.hist(sample.values, bins=40)
        # VaR cutoff in returns is negative of VaR (1-day)
        cutoff = -var1
        plt.axvline(cutoff, linestyle="--", label="VaR cutoff (1-day return)")
        plt.xlabel("Daily portfolio return")
        plt.ylabel("Frequency")
        plt.legend()
        st.pyplot(fig1)

        # -------- Plot: Cumulative P&L of $1 portfolio (context) --------
        st.subheader("Cumulative Portfolio Value (Context)")
        st.write("""
This chart shows how a $1 invested portfolio evolves over time (based on daily returns).  
It provides context for volatility and drawdowns that contribute to tail risk.
""")

        fig2 = plt.figure(figsize=(10, 4))
        port_value = (1 + pret).cumprod()
        plt.plot(port_value.index, port_value.values, label="Portfolio value ($1 initial)")
        plt.xlabel("Date")
        plt.ylabel("Portfolio value")
        plt.legend()
        st.pyplot(fig2)

        # -------- Backtest --------
        st.subheader("Rolling VaR Backtest")
        st.write("""
We compute a rolling VaR threshold using the lookback window and count how often
the **realized one-day loss** exceeds the VaR threshold (an “exception”).
For horizons > 1 day, VaR is scaled using the square-root-of-time approximation for the threshold display.
""")

        bt = rolling_backtest(pret, alpha, "Historical" if method == "Historical" else "Parametric", window, horizon_days)

        exc = int(bt["exception"].sum())
        total = int(len(bt))
        exc_rate = exc / total if total > 0 else np.nan
        expected_rate = 1 - alpha

        d1, d2, d3 = st.columns(3)
        d1.metric("Exceptions", f"{exc} / {total}")
        d2.metric("Exception rate", f"{exc_rate:.3%}" if np.isfinite(exc_rate) else "N/A")
        d3.metric("Expected rate", f"{expected_rate:.3%}")

        fig3 = plt.figure(figsize=(10, 4))
        plt.plot(bt.index, bt["realized_loss"].values, label="Realized 1-day loss")
        plt.plot(bt.index, bt["VaR_threshold"].values, label="VaR threshold")
        plt.xlabel("Date")
        plt.ylabel("Loss (positive)")
        plt.legend()
        st.pyplot(fig3)

        st.subheader("Recent Backtest Rows")
        st.dataframe(bt.tail(25))

        # -------- Notes --------
        st.caption("""
Notes: This is an educational risk dashboard. Parametric VaR assumes normally distributed returns.
Horizon scaling uses a square-root-of-time approximation. Real bank implementations consider
additional model risk controls and stress testing.
""")

    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("Set your tickers, weights, confidence level, and window, then click **Compute VaR / ES**.")
