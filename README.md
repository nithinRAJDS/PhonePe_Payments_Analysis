# PhonePe Payments Dashboard · India

A Streamlit analytics dashboard for the six supplied transaction and user CSVs. It uses a PhonePe-inspired purple accent on a black background, with high-contrast light text, interactive geography/year/quarter/payment-type filters, eight dashboard charts, and a separate full-size India map page. It analyzes the supplied records; it does not initiate or process payments.

## Project files

```text
india_payments_dashboard/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── pages/
│   └── 2_India_Map.py
└── data/
    ├── aggregated_transaction.csv
    ├── aggregated_user.csv
    ├── map_transaction.csv
    ├── map_user.csv
    ├── top_transaction.csv
    └── top_user.csv
```

Keep the `data/` directory with the app when you push the project. The app loads the CSVs relative to `app.py`, so it does not depend on a machine-specific path.

## Charts

1. Transaction value by quarter
2. Transaction volume by quarter
3. Transaction value by payment type
4. Average transaction value by type
5. Top states by transaction value
6. District transaction activity compared with registered users
7. Top locations: transaction amount and registered users
8. Device brand usage by state across India

All transaction values are displayed in Indian rupees (₹), with Indian digit grouping and lakh/crore labels on chart axes. The dashboard filters by geography, year, quarter, and payment type. Users can download filtered transaction rows, district comparisons, nationwide brand summaries, and map state totals as CSV files. The separate India map page shows all states and union territories in a larger view, with state-centre bubbles sized and colored by transaction value or volume. The brand-by-state chart shows all states for the latest quarter in the selected period. District user counts represent the latest selected quarter, while transaction totals cover the selected period. The brand chart uses the source's user counts and shares by device brand; the transaction CSVs do not include a handset brand field, so the data cannot attribute an individual payment to a brand.

Open **India Map** from the sidebar or use the map link on the dashboard. The map page uses the full wide layout and supports scroll zoom.

## How the CSVs are related

- `aggregated_transaction.csv` and `aggregated_user.csv` share `states`, `year`, and `quarter`. They describe different dimensions (payment type and device brand), so those dimensions are not joined to each other.
- `map_transaction.csv` and `map_user.csv` join on state, year, quarter, and district.
- `top_transaction.csv` and `top_user.csv` use the same location key but contain separately ranked subsets. The dashboard normalizes district names (including an optional `district` suffix) and compares only matching rows.
- The unnamed saved row-number column is dropped while loading the source files.

## Run locally

Python 3.11 or later is recommended.

```bash
python -m venv .venv
```

Activate the virtual environment, then install the dependencies and start the app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

On Windows PowerShell, activate with:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Upload to GitHub and deploy

1. Create a GitHub repository and upload the contents of this project folder, including `data/`.
2. Open Streamlit Community Cloud and choose **Create app**.
3. Select the repository and branch, and set the app file to `app.py`.
4. Deploy. Community Cloud reads `requirements.txt` and the app's local data files from the repository.

The pinned Streamlit version helps keep deployments predictable. To change dependencies later, edit `requirements.txt` and push the commit to GitHub.
