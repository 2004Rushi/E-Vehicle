# BharatEV Pulse v2 — India EV Adoption Analytics & Lifestyle Solution Platform

End-to-end deployable analytics and lifestyle decision platform covering **India's Electric Vehicle adoption** across 36 States & Union Territories, 30 major City/RTO hubs, OEM brand competition, charging infrastructure gaps, and practical solutions for Indian households, gig riders, and apartment RWAs.

## Major Capabilities (v2.0)

- **Multi-Tier Warehouse & Automated Connectors (`src/etl/`)**:
  - **VAHAN 4.0 Registrations (2020–2025)**: Reconciled monthly state × segment data (`1,22,607` in 2020 to `22,70,425` in 2025) matching the canonical Kaggle *Electric Vehicle Sales by State in India* schema.
  - **29,277 MoP / BEE Public Charging Stations + 30 City RTO Hubs + Charging Hub Directory**: Measures state-level EV-to-charger deficits, metro-vs-district skew, and searchable PIN-code / connector (`CCS2 DC`, `Type-2 AC`, `Bharat DC/AC`, `LECCS`) charging hubs.
  - **Live Ingestion & Persistence**: CSV uploader, automated Kaggle REST API downloader (`KAGGLE_USERNAME`/`KAGGLE_KEY`), Open Government Data (`data.gov.in`) connector, and SQLite persistence for saved lifestyle scenarios and RWA proposals.

- **Indian Lifestyle, Financing & Tariff Solutions (`src/lifestyle/`)**:
  - **Month-1 EMI Cashflow vs Petrol**: Models reducing-balance auto loan EMIs + monthly energy vs ICE EMI + fuel so buyers see Month-1 cashflow impact.
  - **DISCOM Telescopic Slab-Jump & Dedicated EV Meter Analyzer**: Detects when home EV charging crosses free-unit limits (e.g. Delhi `200` units, Karnataka `Gruha Jyothi`) or pushes bills into top domestic slabs, comparing standard slabs vs **dedicated LT EV meters** (`₹4.10–₹7.10/kWh`) and **PM Surya Ghar Rooftop Solar** (`₹1.50/kWh`).
  - **Summer/Monsoon Real Range, Battery Chemistry & Resale TCO**: Evaluates range against 42°C+ AC/monsoon reality, includes LFP/NMC warranties, 5-year resale value, and **BaaS / Battery Swapping** (Battery Smart, SUN Mobility, Yuma) for gig riders and apartment dwellers without parking sockets.
  - **RWA Society Charging Blueprint**: Sizes shared 15A / Bharat AC-001 / 7.4 kW hubs using a `0.55` diversity factor, transformer headroom checks, per-flat capex, and MoP Right-to-Charge checklists.

## Quickstart

```bash
pip install -r requirements.txt
python -m src.etl.pipeline

# Streamlit UI only
streamlit run streamlit_app.py

# Full ASGI app (Streamlit UI + /api/v1/* REST API)
uvicorn asgi_app:app --host 0.0.0.0 --port 8501

# Docker
docker compose up --build
```

## REST API Endpoints (`asgi_app.py`)

- `GET /api/v1/health`
- `GET /api/v1/kpis`
- `GET /api/v1/states?region=&tier=`
- `GET /api/v1/cities?state=`
- `GET /api/v1/charging-hubs?state=&city=&pin=&min_kw=`
- `GET /api/v1/brands?segment=2W&year=2025&state=All+India`
- `GET /api/v1/forecast?state=All+India&segment=All+Segments&horizon=5`
- `POST /api/v1/lifestyle/recommend`
- `GET /api/v1/scenarios` & `POST /api/v1/scenarios`

## Testing

```bash
pytest -v
```
