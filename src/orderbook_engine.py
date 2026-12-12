import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


def generate_orderbook_snapshot(
    mid_price: float = 64500.0,
    spread_bps: float = 2.5,
    imbalance_bias: float = 0.25,
    depth_levels: int = 12,
    base_liquidity_btc: float = 4.5,
    seed: int = 42,
) -> pd.DataFrame:
  """Construye un libro de órdenes L2 (Bids & Asks) con profundidad acumulada."""
  rng = np.random.default_rng(seed)

  half_spread = mid_price * (spread_bps / 10000.0) / 2.0
  best_bid = mid_price - half_spread
  best_ask = mid_price + half_spread
  tick_step = max(mid_price * 0.00015, 0.5)

  levels = np.arange(1, depth_levels + 1)
  bid_prices = best_bid - (levels - 1) * tick_step
  ask_prices = best_ask + (levels - 1) * tick_step

  # Perfil de liquidez con sesgo de desequilibrio (OBI)
  decay = np.exp(-0.14 * (levels - 1))
  bid_factor = 1.0 + max(imbalance_bias, -0.8)
  ask_factor = 1.0 - min(imbalance_bias, 0.8)

  bid_sizes = np.round(
      base_liquidity_btc * bid_factor * decay * rng.uniform(0.75, 1.35, size=depth_levels),
      4,
  )
  ask_sizes = np.round(
      base_liquidity_btc * ask_factor * decay * rng.uniform(0.75, 1.35, size=depth_levels),
      4,
  )

  lob_df = pd.DataFrame({
      "level": levels,
      "bid_price": np.round(bid_prices, 2),
      "bid_size_btc": bid_sizes,
      "cum_bid_btc": np.round(np.cumsum(bid_sizes), 4),
      "ask_price": np.round(ask_prices, 2),
      "ask_size_btc": ask_sizes,
      "cum_ask_btc": np.round(np.cumsum(ask_sizes), 4),
  })
  return lob_df


def compute_microstructure_metrics(lob_df: pd.DataFrame) -> dict:
  """Calcula OBI de nivel 1 y top-5, Micro-Price ponderado y Spread efectivo."""
  best_bid = float(lob_df.loc[0, "bid_price"])
  best_ask = float(lob_df.loc[0, "ask_price"])
  q_bid_1 = float(lob_df.loc[0, "bid_size_btc"])
  q_ask_1 = float(lob_df.loc[0, "ask_size_btc"])

  mid_price = 0.5 * (best_bid + best_ask)
  spread_usd = best_ask - best_bid
  spread_bps = (spread_usd / mid_price) * 10000.0

  # Order Book Imbalance L1 y Top-5
  obi_l1 = (q_bid_1 - q_ask_1) / max(q_bid_1 + q_ask_1, 1e-8)
  q_bid_5 = float(lob_df.loc[:4, "bid_size_btc"].sum())
  q_ask_5 = float(lob_df.loc[:4, "ask_size_btc"].sum())
  obi_l5 = (q_bid_5 - q_ask_5) / max(q_bid_5 + q_ask_5, 1e-8)

  # Micro-Price (Stoikov / Gatheral weighted mid-price)
  micro_price = (best_bid * q_ask_1 + best_ask * q_bid_1) / max(q_bid_1 + q_ask_1, 1e-8)
  micro_edge_bps = ((micro_price - mid_price) / mid_price) * 10000.0

  return {
      "mid_price": mid_price,
      "micro_price": micro_price,
      "micro_edge_bps": micro_edge_bps,
      "spread_usd": spread_usd,
      "spread_bps": spread_bps,
      "obi_l1": obi_l1,
      "obi_l5": obi_l5,
  }


def simulate_market_order_slippage(lob_df: pd.DataFrame, max_order_btc: float = 25.0) -> pd.DataFrame:
  """Barra el lado Ask del libro de órdenes para calcular impacto y slippage en bps."""
  best_ask = float(lob_df.loc[0, "ask_price"])
  mid_price = 0.5 * (float(lob_df.loc[0, "bid_price"]) + best_ask)

  order_sizes = np.linspace(0.5, max_order_btc, 30)
  vwap_list = []
  slippage_bps_list = []

  for qty in order_sizes:
    remaining = qty
    total_cost = 0.0
    filled = 0.0
    for _, row in lob_df.iterrows():
      avail = float(row["ask_size_btc"])
      px = float(row["ask_price"])
      take = min(remaining, avail)
      total_cost += take * px
      filled += take
      remaining -= take
      if remaining <= 1e-9:
        break
    # Si la orden excede toda la profundidad visible, penalizar con el último nivel + impacto lineal
    if remaining > 1e-9:
      last_px = float(lob_df["ask_price"].iloc[-1]) * (1.0 + 0.0005 * remaining)
      total_cost += remaining * last_px
      filled += remaining

    vwap = total_cost / filled
    slip_bps = ((vwap - mid_price) / mid_price) * 10000.0
    vwap_list.append(vwap)
    slippage_bps_list.append(slip_bps)

  return pd.DataFrame({
      "order_size_btc": order_sizes,
      "execution_vwap": vwap_list,
      "slippage_bps": slippage_bps_list,
  })


def train_midprice_direction_model(n_ticks: int = 4500, seed: int = 42):
  """Entrena Gradient Boosting para predecir si el próximo tick del mid-price sube."""
  rng = np.random.default_rng(seed)

  obi_l1 = rng.uniform(-0.85, 0.85, size=n_ticks)
  obi_l5 = np.clip(0.75 * obi_l1 + rng.normal(0, 0.22, size=n_ticks), -0.95, 0.95)
  spread_bps = rng.lognormal(mean=0.9, sigma=0.45, size=n_ticks).clip(0.5, 18.0)
  trade_flow_imbalance = np.clip(0.55 * obi_l1 + rng.normal(0, 0.35, size=n_ticks), -1.0, 1.0)
  realized_vol_1m = rng.lognormal(mean=-0.4, sigma=0.4, size=n_ticks)

  logit = (
      2.35 * obi_l1
      + 1.65 * obi_l5
      + 1.40 * trade_flow_imbalance
      - 0.09 * spread_bps
      + rng.normal(0, 0.45, size=n_ticks)
  )
  prob_up = 1.0 / (1.0 + np.exp(-logit))
  y = rng.binomial(1, prob_up)

  X = pd.DataFrame({
      "obi_l1": obi_l1,
      "obi_l5": obi_l5,
      "spread_bps": spread_bps,
      "trade_flow_imbalance": trade_flow_imbalance,
      "realized_vol_1m": realized_vol_1m,
  })

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.25, stratify=y, random_state=seed
  )
  clf = GradientBoostingClassifier(
      n_estimators=140, learning_rate=0.06, max_depth=3, random_state=seed
  )
  clf.fit(X_train, y_train)
  auc = float(roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1]))
  return clf, auc


def run_orderbook_analysis(
    mid_price: float = 64500.0,
    spread_bps: float = 2.5,
    imbalance_bias: float = 0.25,
    base_liquidity_btc: float = 4.5,
    trade_flow: float = 0.20,
):
  """Pipeline completo de microestructura L2, impacto de ejecución y señal de alfa."""
  lob_df = generate_orderbook_snapshot(
      mid_price=mid_price,
      spread_bps=spread_bps,
      imbalance_bias=imbalance_bias,
      base_liquidity_btc=base_liquidity_btc,
  )
  metrics = compute_microstructure_metrics(lob_df)
  slip_df = simulate_market_order_slippage(lob_df)
  clf, model_auc = train_midprice_direction_model()

  X_live = pd.DataFrame([{
      "obi_l1": metrics["obi_l1"],
      "obi_l5": metrics["obi_l5"],
      "spread_bps": metrics["spread_bps"],
      "trade_flow_imbalance": trade_flow,
      "realized_vol_1m": 0.65,
  }])
  prob_up = float(clf.predict_proba(X_live)[0, 1])

  if prob_up >= 0.62:
    signal = "BULLISH TICK PRESSURE (BUY)"
  elif prob_up <= 0.38:
    signal = "BEARISH TICK PRESSURE (SELL)"
  else:
    signal = "NEUTRAL / SPREAD CAPTURE"

  return {
      "lob_df": lob_df,
      "metrics": metrics,
      "slip_df": slip_df,
      "prob_up": prob_up,
      "signal": signal,
      "model_auc": model_auc,
  }
