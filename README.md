# Crypto Limit Order Book (LOB) Microstructure & Alpha Engine

A high-frequency market microstructure analytics and short-term alpha engine built with **Python**, **Scikit-Learn (Gradient Boosting)**, **Matplotlib**, and **Streamlit** that models Level-2 Limit Order Book dynamics, computes **Order Book Imbalance (OBI)** and **Volume-Weighted Micro-Price**, simulates **Market Order Execution Slippage**, and predicts next-tick mid-price direction.

🚀 **Live Demo:** [Try the Order Book Microstructure Engine Here](https://oscar-crypto-orderbook.streamlit.app/)

## Market Microstructure Architecture
```mermaid
flowchart LR
    A["L2 Order Book Ladder<br/>Bid/Ask Depths & Spread (bps)"] --> B["Microstructure Signal Extractor<br/>L1/L5 OBI & Weighted Micro-Price"]
    A --> C["Liquidity Sweep Simulator<br/>VWAP & Execution Slippage (bps)"]
    B --> D["Gradient Boosting Classifier<br/>Next-Tick Mid-Price Direction"]
    C --> E["Streamlit Quant Console<br/>Depth Curve • Slippage • L2 Ladder"]
    D --> E
```

## Project Structure
* `src/orderbook_engine.py` — Generates multi-level L2 order book ladders with configurable liquidity skew, computes L1 and top-5 Order Book Imbalance (`OBI`), Stoikov/Gatheral weighted `Micro-Price`, order-book sweep execution slippage (`bps`), and trains a `GradientBoostingClassifier` for next-tick price pressure.
* `app.py` — Interactive Streamlit microstructure terminal visualizing cumulative bid/ask depth curves, market-order slippage impact, and live L2 order book ladders.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Volume-Weighted Micro-Price Skew:** Adjusts raw mid-price using top-of-book queue sizes to capture immediate directional pressure before quote revisions occur.
* **Liquidity Sweep & Slippage Modeling:** Walks across discrete ask levels to compute exact volume-weighted average execution prices (VWAP) and basis-point price impact for large market orders.
* **Short-Term Tick Alpha Classification:** Combines multi-level OBI, effective bid-ask spread, and aggressive trade flow imbalance to estimate short-horizon mid-price direction probabilities.

<img width="930" height="385" alt="image" src="https://github.com/user-attachments/assets/87b72700-edb5-426c-a297-88ac4dd8fae9" />
