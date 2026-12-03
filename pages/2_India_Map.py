from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="India Map | PhonePe Analytics", page_icon="🗺️", layout="wide")

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "aggregated_transaction.csv"
STATE_CENTROIDS = {
    "andaman-&-nicobar-islands": (11.7, 92.7),
    "andhra-pradesh": (16.3, 80.4),
    "arunachal-pradesh": (28.2, 94.7),
    "assam": (26.2, 92.9),
    "bihar": (25.9, 85.2),
    "chandigarh": (30.7, 76.8),
    "chhattisgarh": (21.3, 81.9),
    "dadra-&-nagar-haveli-&-daman-&-diu": (20.2, 73.0),
    "delhi": (28.6, 77.2),
    "goa": (15.3, 74.1),
    "gujarat": (22.4, 71.5),
    "haryana": (29.2, 76.1),
    "himachal-pradesh": (31.8, 77.3),
    "jammu-&-kashmir": (33.8, 75.1),
    "jharkhand": (23.6, 85.4),
    "karnataka": (15.3, 75.7),
    "kerala": (10.5, 76.3),
    "ladakh": (34.2, 77.6),
    "lakshadweep": (10.5, 72.6),
    "madhya-pradesh": (23.5, 78.3),
    "maharashtra": (19.7, 75.7),
    "manipur": (24.7, 93.9),
    "meghalaya": (25.5, 91.3),
    "mizoram": (23.2, 92.8),
    "nagaland": (26.1, 94.5),
    "odisha": (20.9, 84.1),
    "puducherry": (11.9, 79.8),
    "punjab": (31.0, 75.3),
    "rajasthan": (26.8, 73.8),
    "sikkim": (27.5, 88.5),
    "tamil-nadu": (11.0, 78.4),
    "telangana": (17.9, 79.0),
    "tripura": (23.8, 91.4),
    "uttar-pradesh": (26.8, 80.9),
    "uttarakhand": (30.1, 79.0),
    "west-bengal": (22.8, 87.7),
}


def indian_number(value: float | int, decimals: int = 0) -> str:
    value = float(value or 0)
    sign = "-" if value < 0 else ""
    rendered = f"{abs(value):.{decimals}f}"
    whole, dot, fraction = rendered.partition(".")
    if len(whole) > 3:
        groups = [whole[-3:]]
        prefix = whole[:-3]
        while prefix:
            groups.insert(0, prefix[-2:])
            prefix = prefix[:-2]
        whole = ",".join(groups)
    return f"{sign}{whole}{dot}{fraction if dot else ''}"


def rupees(value: float | int, decimals: int = 0) -> str:
    return f"₹{indian_number(value, decimals)}"


def axis_label(value: float | int) -> str:
    value = float(value or 0)
    magnitude = abs(value)
    if magnitude >= 1_000_000_000_000:
        return f"₹{value / 1_000_000_000_000:,.2f} lakh crore"
    if magnitude >= 10_000_000:
        return f"₹{value / 10_000_000:,.2f} crore"
    if magnitude >= 100_000:
        return f"₹{value / 100_000:,.2f} lakh"
    return rupees(value)


@st.cache_data(show_spinner="Loading transaction data…")
def load_transactions() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Couldn't find {DATA_FILE.name} in the project's data/ folder.")
    frame = pd.read_csv(DATA_FILE)
    frame = frame.loc[:, ~frame.columns.astype(str).str.lower().str.startswith("unnamed:")]
    frame = frame.drop(columns=[column for column in frame.columns if column == "H1"], errors="ignore")
    frame["state_key"] = frame["states"].astype("string").str.strip().str.lower()
    frame["state_label"] = frame["state_key"].map(
        lambda value: re.sub(r"\s+", " ", value.replace("&", "and").replace("-", " ")).strip().title()
    )
    for column in ["year", "quarter", "trans_counts", "amount"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=["state_key", "year", "quarter", "trans_counts", "amount"])


st.markdown(
    """
    <style>
      .block-container {max-width: 1800px; padding-top: 1.3rem; padding-bottom: 2rem;}
      [data-testid="stAppViewContainer"] {background: #0b0910;}
      [data-testid="stSidebar"] {background: #15111b; border-right: 1px solid #30243a;}
      h1, h2, h3, p, label {color: #f4eef9;}
      [data-testid="stMetric"] {background: #17131d; border: 1px solid #352840;
        border-top: 3px solid #a875d3; padding: .85rem 1rem; border-radius: 14px;}
      [data-testid="stMetricLabel"] {color: #d9cce5;}
      [data-testid="stMetricValue"] {color: #e3c8ff;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.page_link("app.py", label="Back to the dashboard", icon="📊")
st.title("India Transaction Map")
st.caption("Explore state and union territory activity across India. Use the controls to compare periods and transaction measures.")

try:
    source = load_transactions()
except (FileNotFoundError, pd.errors.ParserError) as exc:
    st.error(f"The map could not load its data: {exc}")
    st.stop()

min_year = int(source["year"].min())
max_year = int(source["year"].max())
payment_types = sorted(source["trans_type"].dropna().unique().tolist())
with st.sidebar:
    st.markdown("## Map filters")
    year_range = st.slider("Year range", min_value=min_year, max_value=max_year, value=(min_year, max_year))
    quarters = st.multiselect("Quarters", [1, 2, 3, 4], default=[1, 2, 3, 4], format_func=lambda value: f"Q{value}")
    selected_types = st.multiselect("Payment types", payment_types, default=payment_types)
    measure_label = st.radio("Bubble size and color", ["Transaction value", "Transaction volume"])
    if not quarters or not selected_types:
        st.info("Choose at least one quarter and payment type to show the map.")
        st.stop()

period = source.loc[
    source["year"].between(*year_range)
    & source["quarter"].isin(quarters)
    & source["trans_type"].isin(selected_types)
]
state_totals = period.groupby(["state_key", "state_label"], as_index=False).agg(
    amount=("amount", "sum"), trans_counts=("trans_counts", "sum")
)
state_totals["lat"] = state_totals["state_key"].map(lambda key: STATE_CENTROIDS.get(key, (None, None))[0])
state_totals["lon"] = state_totals["state_key"].map(lambda key: STATE_CENTROIDS.get(key, (None, None))[1])
state_totals = state_totals.dropna(subset=["lat", "lon"])
total_amount = period["amount"].sum()
total_transactions = period["trans_counts"].sum()

metric_cols = st.columns(4)
metric_cols[0].metric("Transaction value", rupees(total_amount))
metric_cols[1].metric("Transaction volume", indian_number(total_transactions))
metric_cols[2].metric("States / union territories", f"{state_totals['state_key'].nunique():,}")
metric_cols[3].metric("Average transaction", rupees(total_amount / total_transactions if total_transactions else 0, 2))

value_column = "amount" if measure_label == "Transaction value" else "trans_counts"
value_title = "Transaction value (₹)" if value_column == "amount" else "Transaction volume"
display = axis_label if value_column == "amount" else indian_number
state_totals["amount_display"] = state_totals["amount"].map(rupees)
state_totals["volume_display"] = state_totals["trans_counts"].map(indian_number)

if state_totals.empty:
    st.warning("No state data matches these filters.")
else:
    fig = px.scatter_geo(
        state_totals,
        lat="lat",
        lon="lon",
        size=value_column,
        color=value_column,
        hover_name="state_label",
        custom_data=["amount_display", "volume_display"],
        size_max=54,
        color_continuous_scale=["#e7d9f4", "#bd91df", "#8a54bb", "#4a187d"],
    )
    fig.update_traces(
        marker=dict(line=dict(color="#ffffff", width=1.5), opacity=0.93),
        hovertemplate="<b>%{hovertext}</b><br>Transaction value: %{customdata[0]}<br>Transactions: %{customdata[1]}<extra></extra>",
    )
    fig.update_geos(
        scope="asia",
        projection_type="mercator",
        projection_scale=3.9,
        center={"lat": 22.5, "lon": 82.0},
        lonaxis_range=[67, 99],
        lataxis_range=[5, 38],
        showland=True,
        landcolor="#211a29",
        showocean=True,
        oceancolor="#0b0910",
        showcountries=True,
        countrycolor="#665573",
        showsubunits=True,
        subunitcolor="#493b55",
        showcoastlines=True,
        coastlinecolor="#74617f",
        showframe=False,
        bgcolor="rgba(0,0,0,0)",
    )
    maximum = float(state_totals[value_column].max())
    color_ticks = [maximum * index / 4 for index in range(5)]
    fig.update_layout(
        template="plotly_dark",
        height=900,
        margin=dict(l=8, r=8, t=12, b=12),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#f4eef9", size=14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        coloraxis_colorbar=dict(
            title=dict(text=value_title, font=dict(color="#f4eef9")),
            tickmode="array",
            tickvals=color_ticks,
            ticktext=[display(value) for value in color_ticks],
            tickfont=dict(color="#f4eef9", size=12),
        ),
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": True, "scrollZoom": True})
    st.caption("Bubbles are positioned near state and union territory centres. Bubble size and color represent the selected measure; hover over a bubble for rupee value and transaction count.")
    export = state_totals[["state_label", "amount", "trans_counts"]].sort_values("amount", ascending=False)
    st.download_button(
        "Download state totals (CSV)",
        data=export.to_csv(index=False).encode("utf-8-sig"),
        file_name="india_state_transaction_totals.csv",
        mime="text/csv",
    )
