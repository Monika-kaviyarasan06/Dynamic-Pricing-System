# 🛒 Everline — AI-Powered Dynamic Pricing System

An end-to-end retail pricing platform: real-data ML models, an explainable-AI layer, a live analyst dashboard, and two working e-commerce storefronts (static HTML + deployable Next.js) — including an AI-driven **Reverse Bargaining** negotiation feature.

Built entirely on one real, uploaded retail dataset. **No synthetic data was generated anywhere in this project** — see the [Data Integrity](#-data-integrity) section below.

---

## ✨ What's inside

| Piece | What it does |
|---|---|
| **ML pipeline** | 7 tasks × 5 algorithms each, auto-selects the best model per task on real data |
| **FastAPI backend** | Real-time pricing engine, SHAP/LIME explainability, storefront + negotiation endpoints |
| **Analyst dashboard** | Live command-center UI — sliders recalculate price instantly, model leaderboard, segmentation |
| **Storefront (HTML)** | Single-file, zero-setup e-commerce demo with live AI pricing, cart, checkout |
| **Storefront (Next.js)** | Deployable production storefront wired to the live API |
| **Reverse Bargaining** | Customer proposes a price; AI evaluates 6 live signals and accepts/rejects/counters |
| **Jupyter notebook** | Full executed walkthrough — data → features → training → explainability → pricing engine |

---

## 🚀 Quick start

### Option A — just look at it (no setup)
Open `frontend/storefront_final.html` directly in a browser. It's fully self-contained with a real precomputed data snapshot — no server needed.

### Option B — run the real backend
```bash
git clone <this-repo>
cd dynamic-pricing-system
pip install -r requirements.txt

# 1. Build features from the real CSV
python src/features.py

# 2. Train all models (5 algorithms × 7 tasks) — takes a few minutes
python src/train_models.py

# 3. Start the API
uvicorn backend.app.main:app --reload --port 8000
```
Open **http://localhost:8000/docs** for interactive API docs.

### Option C — run the deployable storefront
```bash
# with the backend above already running on :8000
cd storefront-nextjs
npm install
cp .env.local.example .env.local
npm run dev
```
Open **http://localhost:3000**.

---

## 🧠 The 7 AI tasks

Every task is trained on a **time-based** train/test split (no shuffling across time) with an explicit **leakage audit** — several engineered ratios (e.g. `SellThroughRate = Units Sold / Inventory`) are same-row functions of their own target and are deliberately excluded from that target's feature set. See `src/train_models.py` → `TASK_FEATURES` for the full per-task whitelist and reasoning.

| Task | Target | Best model (this run) |
|---|---|---|
| Demand Forecasting | `Demand` | LightGBM |
| Sales Forecasting | `Units Sold` | Gradient Boosting |
| Dynamic Price Recommendation | `Price` | XGBoost |
| Inventory Optimization | `Units Ordered` | LightGBM |
| Waste Prediction | `WasteUnits` | Random Forest |
| Profit Prediction | `Profit` | LightGBM |
| Customer/Store Segmentation | — (KMeans) | k=5, silhouette-selected |

Ridge Regression, Random Forest, Gradient Boosting, XGBoost, and LightGBM are all trained and compared for every task — full leaderboard in `reports/model_comparison.json`.

---

## 🤝 Reverse Bargaining

This is the headline feature: **the customer proposes a price, and the AI decides** — accept, reject, or counteroffer — using six real, live signals instead of a fixed discount table:

1. **Inventory** — overstocked → more willing to deal
2. **Product expiry** *(simulated for Groceries — see data card)* — near-expiry → more willing to deal
3. **Real-time demand** — softer than trend → more willing to deal
4. **Historical sales trend** — slowing → more willing to deal
5. **Competitor price** — priced above competitor → more willing to deal
6. **Profit margin floor** — a hard line the AI will never cross, no matter what

Every decision includes the plain-language reasoning behind it — not a black box. Try it: open any product → **"🔄 Reverse Bargain"**.

A separate, complementary feature — **"⚡ Flash Offer"** — has the AI proactively propose a discount *before* the customer says anything (the opposite direction). Both compose into one continuous negotiation: countering a Flash Offer hands off into Reverse Bargaining.

Backend logic: `backend/app/storefront.py` → `negotiate_offer()` (Reverse Bargaining) and `flash_offer()` (the proactive variant).

---

## 🔍 Explainable AI

Every price recommendation can answer "why":

- **SHAP** (`TreeExplainer`) — global + per-prediction feature attribution
- **LIME** (`LimeTabularExplainer`) — local linear surrogate explanation

Exposed via `/api/explain/shap` and `/api/explain/lime`, and rendered as bar charts in the dashboard's "Why this price?" panel.

---

## 📊 Data Integrity

> **Every model is trained only on `data/retail_data.csv`** — 76,000 real rows: 5 stores × 20 SKUs × 760 days (inventory, units sold/ordered, price, discount, weather, promotion, competitor price, seasonality, epidemic flag, demand). No synthetic rows are generated anywhere.

Where a feature needed something the dataset doesn't contain, it's clearly declared rather than faked:

| Gap | How it's handled |
|---|---|
| No supplier-cost column | `COGS_RATIO = 0.68` — a declared assumption (`backend/app/config.py`), applied consistently everywhere profit/margin is computed |
| No category-appropriate price scale | The raw data uses one abstract price index (~4–230) for *every* category — a real row could render as a sofa selling for ₹119. `CATEGORY_PRICE_MULTIPLIER` rescales this into realistic INR ranges **at the storefront display layer only** — it never touches the ML training data, so every discount %, elasticity curve, and profit-change % is still computed on the real, unscaled numbers |
| ~Zero measured price elasticity in the raw data | Verified via permutation importance (Price's effect on Units Sold ≈ 0.0001 vs 1.5 for Demand) — this dataset was collected without price experimentation. `CATEGORY_ELASTICITY` seeds the optimizer with standard retail benchmarks until real A/B pricing data exists — exactly what production systems do before they have that data |
| No expiry-date field | Groceries items get a *simulated* shelf-life countdown (`storefront.simulated_expiry_days`), clearly flagged via `expiry_is_simulated: true` in every API response — never presented as real |
| No product names/photos | The dataset has anonymized SKU codes only. `src/catalog.py` adds illustrative names/descriptions/icon themes deterministically per SKU — declared presentation content, not a dataset claim. Product imagery is **original SVG illustrations**, not hotlinked photos (avoids copyright/branding risk from real retail photography) |
| No individual customer transactions | "Customer Segmentation" is store/product purchasing-pattern segmentation — the finest real granularity the data supports |

A known real finding, left as-is rather than "corrected": some SKUs show large genuine cross-store price variance in the raw data (e.g. one product averages ~₹81 at one store vs ~₹11 at another) — that's the actual dataset.

---

## 🏗️ Architecture

```
                    ┌─────────────────────┐
                    │  retail_data.csv     │  (the only real data source)
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  src/features.py      │  feature engineering
                    │  src/train_models.py  │  5 algos × 7 tasks + leakage audit
                    └──────────┬───────────┘
                               │
                    ┌──────────▼───────────┐
                    │  models/*.joblib       │  best model per task
                    └──────────┬───────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                 │
   ┌──────────▼─────────┐ ┌────▼──────────┐ ┌───▼─────────────┐
   │ pricing_engine.py    │ │ explain.py     │ │ storefront.py    │
   │ real-time recs +     │ │ SHAP + LIME    │ │ badges, checkout, │
   │ forecasting           │ │                │ │ reverse bargaining│
   └──────────┬─────────┘ └────┬──────────┘ └───┬─────────────┘
              └────────────────┼────────────────┘
                               │
                    ┌──────────▼───────────┐
                    │  backend/app/main.py  │  FastAPI — all endpoints
                    └──────────┬───────────┘
                               │
              ┌────────────────┼────────────────┐
   ┌──────────▼─────────┐            ┌──────────▼─────────┐
   │ frontend/            │            │ storefront-nextjs/   │
   │ dashboard.html        │            │ deployable storefront │
   │ storefront_final.html │            │ (Next.js + Tailwind)  │
   │ (static, self-contained)│          │ (calls the live API)  │
   └─────────────────────┘            └─────────────────────┘
```

---

## 📁 Project layout

```
data/retail_data.csv           real uploaded dataset (only data source)
data/features.parquet          engineered features (generated)

src/features.py                 feature engineering (real transforms only)
src/train_models.py             multi-algorithm training + comparison + leakage guards
src/catalog.py                  illustrative storefront product names/themes (declared)
src/export_dashboard_data.py    builds the real-data snapshot for the analyst dashboard
src/export_storefront_data.py   builds the real-data snapshot for the storefront demo
src/build_notebook.py           generates notebooks/Dynamic_Pricing_System.ipynb

backend/app/config.py           business rules & guardrails (declared assumptions)
backend/app/pricing_engine.py   real-time recommendation + forecasting logic
backend/app/explain.py          SHAP + LIME explainability
backend/app/storefront.py       badges, checkout, reverse bargaining, flash offers
backend/app/main.py             FastAPI serving layer (all endpoints)

models/                         persisted best model per task (generated)
reports/model_comparison.json   full algorithm leaderboard (generated)
notebooks/Dynamic_Pricing_System.ipynb   full executed ML walkthrough

frontend/dashboard.html         analyst command-center dashboard (single file)
frontend/storefront_final.html  standalone e-commerce storefront demo (single file)
storefront-nextjs/               deployable Next.js + Tailwind storefront
```

---

## 🔌 API reference

All endpoints served by `backend/app/main.py` (FastAPI — interactive docs at `/docs`):

**Analyst / models**
```
GET  /api/catalogue              stores, products, categories
GET  /api/kpis                   headline KPIs from real data
GET  /api/model-comparison       full algorithm leaderboard
GET  /api/forecast                14-day recursive forecast
GET  /api/segments                store/SKU segmentation
GET  /api/product-history         real historical time series for a SKU
POST /api/recommend-price         real-time price recommendation
POST /api/explain/shap            SHAP explanation for any prediction
POST /api/explain/lime            LIME explanation for any prediction
```

**Storefront**
```
GET  /api/store/catalog                       live-priced product catalog for a store
GET  /api/store/product/{product_id}          single product, live-priced
POST /api/store/checkout                      authoritative server-side order total
POST /api/store/negotiate                     Reverse Bargaining (customer proposes)
POST /api/store/flash-offer                   Flash Offer (AI proposes first)
```

---

## 🛠️ Tech stack

**ML/Data:** pandas, numpy, scikit-learn, XGBoost, LightGBM, SHAP, LIME, pyarrow
**Backend:** FastAPI, Uvicorn, Pydantic
**Frontend (static):** vanilla HTML/CSS/JS, Chart.js, original SVG illustrations
**Frontend (deployable):** Next.js 14 (App Router), React, Tailwind CSS

---

## ⚠️ Known limitations (stated honestly, not hidden)

- **Inventory Optimization** has the weakest R² (~0.5) of all 7 tasks — real reorder decisions depend on supplier/planner judgment not fully captured by the available columns.
- **MAPE is unstable** for `WasteUnits`/`Units Ordered` — many rows have a true value of 0, which blows up the percentage metric. RMSE/MAE/R² are the reliable metrics for those two tasks.
- **Category price elasticity is a declared assumption**, not measured from data (see Data Integrity section above) — swap in real coefficients once live A/B pricing data exists.
- The Next.js app pins `next@14.2.35`; `npm audit` will still list some advisories for features this app doesn't use (Image Optimizer, Middleware, i18n) — reviewed and judged low-risk for this use case, but worth another look before a real production deploy.

---

## 📄 License

Add your preferred license here (MIT is a common default for portfolio/academic projects like this one).

---

## 🙋 Why this project

Built to demonstrate a complete, defensible dynamic-pricing system end-to-end — not just a model in a notebook, but the full loop: real data → audited ML → explainability → a business-rule-guarded pricing engine → two working storefronts a customer could actually use. Every number you see in the UI traces back to a real trained model or a clearly declared business parameter — nothing is hardcoded to look good in a demo.

