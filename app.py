import os
import sys
import matplotlib.pyplot as plt
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from orderbook_engine import run_orderbook_analysis

st.set_page_config(
    page_title="Crypto Order Book Microstructure Engine", page_icon="📈", layout="wide"
)

st.title("📈 Crypto Limit Order Book (LOB) Microstructure & Alpha Engine")
st.markdown(
    "High-frequency market microstructure platform built with **Python**,"
    " **Scikit-Learn (Gradient Boosting)**, **Matplotlib**, and **Streamlit**"
    " to analyze **Order Book Imbalance (OBI)**, **Weighted Micro-Price**,"
    " **Execution Slippage**, and next-tick price direction."
)

with st.sidebar:
  st.header("L2 Order Book Controls")
  mid_px = st.number_input(
      "Reference Mid-Price — BTC/USDT ($)", min_value=1000.0, value=64500.0, step=500.0
  )
  spread_val = st.slider("Bid-Ask Spread (bps)", 0.5, 15.0, 2.5, 0.5)
  imb_bias = st.slider(
      "Order Book Liquidity Imbalance (-Sell / +Buy)", -0.75, 0.75, 0.30, 0.05
  )
  liq_btc = st.slider("Top-of-Book Depth Scale (BTC)", 1.0, 15.0, 4.5, 0.5)
  tfi_val = st.slider("Aggressive Trade Flow Imbalance", -0.90, 0.90, 0.25, 0.05)

res = run_orderbook_analysis(
    mid_price=mid_px,
    spread_bps=spread_val,
    imbalance_bias=imb_bias,
    base_liquidity_btc=liq_btc,
    trade_flow=tfi_val,
)
m = res["metrics"]

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Weighted Micro-Price",
    f"${m['micro_price']:,.2f}",
    f"{m['micro_edge_bps']:+.2f} bps vs. Mid",
)
c2.metric(
    "Order Book Imbalance (L1 / L5)",
    f"{m['obi_l1']:+.2f}",
    f"Top-5 Depth OBI: {m['obi_l5']:+.2f}",
)
c3.metric(
    "Next-Tick Up Probability",
    f"{res['prob_up']*100:.1f}%",
    res["signal"],
)
c4.metric(
    "Microstructure Classifier AUC",
    f"{res['model_auc']:.3f}",
    f"Spread: ${m['spread_usd']:.2f} ({m['spread_bps']:.1f} bps)",
)

st.divider()

col_left, col_right = st.columns([1.2, 1])

with col_left:
  st.subheader("1. L2 Cumulative Order Book Depth (Bids vs. Asks)")
  lob = res["lob_df"]
  fig1, ax1 = plt.subplots(figsize=(6.8, 4.3), dpi=150)

  ax1.step(
      lob["bid_price"],
      lob["cum_bid_btc"],
      where="pre",
      color="#16a34a",
      linewidth=2.3,
      label="Cumulative Bids (Buy Support)",
  )
  ax1.fill_between(lob["bid_price"], lob["cum_bid_btc"], step="pre", color="#16a34a", alpha=0.18)

  ax1.step(
      lob["ask_price"],
      lob["cum_ask_btc"],
      where="post",
      color="#dc2626",
      linewidth=2.3,
      label="Cumulative Asks (Sell Resistance)",
  )
  ax1.fill_between(lob["ask_price"], lob["cum_ask_btc"], step="post", color="#dc2626", alpha=0.18)

  ax1.axvline(
      m["micro_price"],
      color="#2563eb",
      linestyle="--",
      linewidth=1.7,
      label=f"Micro-Price (${m['micro_price']:,.2f})",
  )

  ax1.set_xlabel("Limit Price Level ($)")
  ax1.set_ylabel("Cumulative Liquidity (BTC)")
  ax1.set_title("L2 Depth Profile & Micro-Price Skew", fontsize=10.8, fontweight="bold")
  ax1.grid(True, linestyle="--", alpha=0.35)
  ax1.legend(fontsize=8.3)
  plt.tight_layout()
  st.pyplot(fig1)

with col_right:
  st.subheader("2. Market Order Execution Slippage Curve")
  slip = res["slip_df"]
  fig2, ax2 = plt.subplots(figsize=(6.0, 4.3), dpi=150)

  ax2.plot(
      slip["order_size_btc"],
      slip["slippage_bps"],
      color="#7c3aed",
      linewidth=2.3,
      label="Execution Slippage vs. Mid (bps)",
  )
  ax2.set_xlabel("Market Buy Order Size (BTC)")
  ax2.set_ylabel("Price Impact / Slippage (bps)")
  ax2.set_title("Liquidity Sweep & Kyle's Lambda Impact", fontsize=10.8, fontweight="bold")
  ax2.grid(True, linestyle="--", alpha=0.35)
  ax2.legend(fontsize=8.5)
  plt.tight_layout()
  st.pyplot(fig2)

st.divider()

st.subheader("3. Live Level-2 Order Book Ladder")
st.dataframe(lob, use_container_width=True, hide_index=True)
