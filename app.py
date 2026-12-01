from __future__ import annotations

from pathlib import Path
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


st.set_page_config(
    page_title="PhonePe Payments | India Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).resolve().parent / "data"
JOIN_KEYS = ["state_key", "year", "quarter", "district_key"]
TIME_KEYS = ["state_key", "year", "quarter"]
FILES = {
    "aggregated_transaction": "aggregated_transaction.csv",
    "aggregated_user": "aggregated_user.csv",
    "map_transaction": "map_transaction.csv",
    "map_user": "map_user.csv",
    "top_transaction": "top_transaction.csv",
    "top_user": "top_user.csv",
}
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
REQUIRED_COLUMNS = {
    "aggregated_transaction": ["states", "year", "quarter", "trans_type", "trans_counts", "amount"],
    "aggregated_user": ["states", "year", "quarter", "brand", "user_counts", "percentage"],
    "map_transaction": ["states", "year", "quarter", "district", "trans_counts", "amount"],
    "map_user": ["states", "year", "quarter", "district", "registered_user_counts"],
    "top_transaction": ["states", "year", "quarter", "district", "trans_counts", "amount"],
    "top_user": ["states", "year", "quarter", "district", "registered_user_counts"],
}


def state_label(value: str) -> str:
    """Turn the source's lowercase slug into a readable label."""
    return re.sub(r"\s+", " ", value.replace("&", "and").replace("-", " ")).strip().title()


def add_join_keys(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["states"] = frame["states"].astype("string").str.strip()
    frame["state_key"] = frame["states"].str.lower()
    frame["state_label"] = frame["state_key"].map(state_label)
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce").astype("Int64")
    frame["quarter"] = pd.to_numeric(frame["quarter"], errors="coerce").astype("Int64")

    if "district" in frame.columns:
        frame["district"] = frame["district"].astype("string").str.strip()
        frame["district_key"] = (
            frame["district"].str.lower()
            .str.replace(r"\s+district$", "", regex=True)
            .str.replace(r"[-_]+", " ", regex=True)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )
        frame["district_label"] = frame["district_key"].str.title()

    for column in ["trans_counts", "amount", "user_counts", "registered_user_counts", "percentage"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    return frame.dropna(subset=["states", "year", "quarter"])


@st.cache_data(show_spinner="Loading the six source files…")
def load_data() -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    for name, filename in FILES.items():
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing {filename} in the project's data/ folder.")
        frame = pd.read_csv(path)
        # The source CSVs contain a saved row-number column with a blank header.
        frame = frame.loc[:, ~frame.columns.astype(str).str.lower().str.startswith("unnamed:")]
        frame = frame.drop(columns=[col for col in frame.columns if col == "H1"], errors="ignore")
        missing = [col for col in REQUIRED_COLUMNS[name] if col not in frame.columns]
        if missing:
            raise ValueError(f"{filename} is missing required columns: {', '.join(missing)}")
        result[name] = add_join_keys(frame)
    return result


def filtered(frame: pd.DataFrame, year_range: tuple[int, int], quarters: list[int], state: str | None = None) -> pd.DataFrame:
    mask = frame["year"].between(year_range[0], year_range[1]) & frame["quarter"].isin(quarters)
    if state:
        mask &= frame["state_key"].eq(state)
    return frame.loc[mask].copy()


def compact_number(value: float | int) -> str:
    value = float(value or 0)
    magnitude = abs(value)
    if magnitude >= 1_000_000_000_000:
        return f"{value / 1_000_000_000_000:,.2f}T"
    if magnitude >= 1_000_000_000:
        return f"{value / 1_000_000_000:,.2f}B"
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:,.2f}M"
    if magnitude >= 1_000:
        return f"{value / 1_000:,.1f}K"
    return f"{value:,.0f}"


def rupees(value: float | int) -> str:
    return f"₹{compact_number(value)}"


def set_chart_style(fig: go.Figure, height: int = 350) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=12, r=12, t=24, b=12),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#35105D", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hoverlabel=dict(bgcolor="#17243a", font_color="white"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#e9edf3", zeroline=False)
    return fig


def render_chart(container, title: str, fig: go.Figure | None, empty_message: str = "No rows match these filters.") -> None:
    with container:
        st.markdown(f"#### {title}")
        if fig is None:
            st.info(empty_message)
        else:
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


try:
    data = load_data()
except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"The dashboard could not load its data: {exc}")
    st.stop()

all_states = sorted(data["aggregated_transaction"]["state_key"].dropna().unique().tolist())
state_names = {key: state_label(key) for key in all_states}
state_options = ["All India"] + [state_names[key] for key in all_states]
label_to_key = {label: key for key, label in state_names.items()}
min_year = int(min(frame["year"].min() for frame in data.values()))
max_year = int(max(frame["year"].max() for frame in data.values()))

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.8rem; padding-bottom: 2.8rem; max-width: 1500px;}
      [data-testid="stSidebar"] {background: #f5effa; border-right: 1px solid #e5d8f0;}
      .hero {padding: 1.35rem 1.6rem; border-radius: 18px; color: #ffffff;
        background: linear-gradient(115deg, #35105d 0%, #5f259f 58%, #7841b2 100%);
        margin-bottom: 1.2rem;}
      .hero h1 {font-size: 2rem; margin: 0 0 .35rem 0; color: white;}
      .hero p {margin: 0; color: #f2eafb; font-size: 1rem;}
      h2, h3, h4 {color: #43166f;}
      [data-testid="stMetric"] {background: #ffffff; border: 1px solid #e7ddf1;
        border-top: 3px solid #5f259f; padding: 1rem 1.1rem; border-radius: 14px;
        box-shadow: 0 2px 12px rgba(53,16,93,.06);}
      [data-testid="stMetricLabel"] {color: #604979;}
      [data-testid="stMetricValue"] {color: #5f259f;}
      h4 {margin-bottom: .2rem;}
    </style>
    <div class="hero">
      <h1>PhonePe Payments | India</h1>
      <p>Transaction activity, user adoption, device mix, and district patterns across the country.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Dashboard filters")
    selected_state_label = st.selectbox("Geography", state_options, index=0)
    selected_state = label_to_key.get(selected_state_label)
    year_range = st.slider("Year range", min_value=min_year, max_value=max_year, value=(min_year, max_year))
    quarters = st.multiselect("Quarters", options=[1, 2, 3, 4], default=[1, 2, 3, 4], format_func=lambda q: f"Q{q}")
    if not quarters:
        st.info("Choose at least one quarter to display the charts.")
        st.stop()
    st.markdown("---")
    st.caption("The bundled CSV files are read from the project's `data/` folder.")

time_txn = filtered(data["aggregated_transaction"], year_range, quarters)
scope_txn = filtered(data["aggregated_transaction"], year_range, quarters, selected_state)
scope_map_txn = filtered(data["map_transaction"], year_range, quarters, selected_state)
scope_map_users = filtered(data["map_user"], year_range, quarters, selected_state)
scope_top_txn = filtered(data["top_transaction"], year_range, quarters, selected_state)
scope_top_users = filtered(data["top_user"], year_range, quarters, selected_state)

available_periods = sorted(
    set(zip(scope_map_users["year"].astype(int), scope_map_users["quarter"].astype(int)))
)
latest_period = available_periods[-1] if available_periods else None
latest_label = f"{latest_period[0]} Q{latest_period[1]}" if latest_period else "selected period"

if latest_period:
    users_latest = scope_map_users.loc[
        scope_map_users["year"].eq(latest_period[0]) & scope_map_users["quarter"].eq(latest_period[1])
    ]
    registered_latest = users_latest["registered_user_counts"].sum()
else:
    registered_latest = 0

txn_count = scope_txn["trans_counts"].sum()
txn_amount = scope_txn["amount"].sum()
avg_ticket = txn_amount / txn_count if txn_count else 0

metric_cols = st.columns(4)
metric_cols[0].metric("Transactions", compact_number(txn_count))
metric_cols[1].metric("Transaction value", rupees(txn_amount))
metric_cols[2].metric("Registered users", compact_number(registered_latest), help=f"District registrations in {latest_label}.")
metric_cols[3].metric("Average transaction", rupees(avg_ticket))
st.caption(f"Current view: **{selected_state_label}** · {year_range[0]}–{year_range[1]} · {', '.join(f'Q{q}' for q in quarters)}")

st.markdown("### Transaction trends")
left, right = st.columns(2)

if not scope_txn.empty:
    trend = scope_txn.groupby(["year", "quarter"], as_index=False).agg(
        amount=("amount", "sum"), trans_counts=("trans_counts", "sum")
    ).sort_values(["year", "quarter"])
    trend["period"] = trend["year"].astype(str) + " Q" + trend["quarter"].astype(str)
    fig1 = px.line(trend, x="period", y="amount", markers=True, labels={"period": "Quarter", "amount": "Transaction value (₹)"})
    fig1.update_traces(line=dict(color="#5f259f", width=3), marker=dict(size=7))
    fig1.update_yaxes(tickformat="~s", title="Transaction value (₹)")
    fig1.update_xaxes(title=None)
    render_chart(left, "1. Transaction value by quarter", set_chart_style(fig1))

    fig2 = px.bar(trend, x="period", y="trans_counts", labels={"period": "Quarter", "trans_counts": "Transactions"}, color_discrete_sequence=["#8b5ab5"])
    fig2.update_yaxes(tickformat="~s", title="Transactions")
    fig2.update_xaxes(title=None)
    render_chart(right, "2. Transaction volume by quarter", set_chart_style(fig2))
else:
    render_chart(left, "1. Transaction value by quarter", None)
    render_chart(right, "2. Transaction volume by quarter", None)

st.markdown("### Payment mix")
left, right = st.columns(2)
if not scope_txn.empty:
    by_type = scope_txn.groupby("trans_type", as_index=False).agg(
        amount=("amount", "sum"), trans_counts=("trans_counts", "sum")
    ).sort_values("amount", ascending=False)
    fig3 = px.bar(by_type, x="amount", y="trans_type", orientation="h", labels={"amount": "Transaction value (₹)", "trans_type": "Payment type"}, color_discrete_sequence=["#5f259f"])
    fig3.update_yaxes(autorange="reversed", title=None)
    fig3.update_xaxes(tickformat="~s", title="Transaction value (₹)")
    render_chart(left, "3. Transaction value by payment type", set_chart_style(fig3))

    safe_counts = by_type["trans_counts"].where(by_type["trans_counts"] != 0)
    by_type["average_ticket"] = by_type["amount"] / safe_counts
    by_type = by_type.sort_values("average_ticket", ascending=False)
    fig4 = px.bar(by_type, x="average_ticket", y="trans_type", orientation="h", labels={"average_ticket": "Average amount per transaction (₹)", "trans_type": "Payment type"}, color_discrete_sequence=["#e79a3b"])
    fig4.update_yaxes(autorange="reversed", title=None)
    fig4.update_xaxes(tickformat="~s", title="Average amount per transaction (₹)")
    render_chart(right, "4. Average transaction value by type", set_chart_style(fig4))
else:
    render_chart(left, "3. Transaction value by payment type", None)
    render_chart(right, "4. Average transaction value by type", None)

st.markdown("### State comparison and India map")
left, right = st.columns(2)

if not time_txn.empty:
    state_map = time_txn.groupby(["state_key", "state_label"], as_index=False).agg(
        amount=("amount", "sum"), trans_counts=("trans_counts", "sum")
    )
    states_ranked = state_map.nlargest(10, "amount").sort_values("amount")
    fig5 = px.bar(
        states_ranked,
        x="amount",
        y="state_label",
        orientation="h",
        labels={"amount": "Transaction value (₹)", "state_label": "State / territory"},
        color_discrete_sequence=["#5f259f"],
    )
    fig5.update_xaxes(tickformat="~s", title="Transaction value (₹)")
    fig5.update_yaxes(title=None)
    render_chart(left, "5. Top states by transaction value", set_chart_style(fig5), "No state totals are available for this period.")

    state_map["lat"] = state_map["state_key"].map(lambda key: STATE_CENTROIDS.get(key, (None, None))[0])
    state_map["lon"] = state_map["state_key"].map(lambda key: STATE_CENTROIDS.get(key, (None, None))[1])
    state_map = state_map.dropna(subset=["lat", "lon"])
    fig5 = px.scatter_geo(
        state_map,
        lat="lat",
        lon="lon",
        size="amount",
        color="amount",
        hover_name="state_label",
        hover_data={"amount": ":,.0f", "trans_counts": ":,", "lat": False, "lon": False},
        size_max=36,
        color_continuous_scale=["#e7d9f4", "#b28bd5", "#7b42b4", "#4a187d"],
        labels={"amount": "Transaction value (₹)", "trans_counts": "Transactions"},
    )
    fig5.update_traces(marker=dict(line=dict(color="#ffffff", width=1.2), opacity=0.9))
    fig5.update_geos(
        scope="asia",
        projection_type="mercator",
        projection_scale=3.6,
        center={"lat": 22.5, "lon": 82.0},
        lonaxis_range=[67, 99],
        lataxis_range=[5, 38],
        showland=True,
        landcolor="#f4eff8",
        showocean=True,
        oceancolor="#ffffff",
        showcountries=True,
        countrycolor="#b7a4c6",
        showsubunits=True,
        subunitcolor="#d8cce2",
        showcoastlines=True,
        coastlinecolor="#baa8c9",
        showframe=False,
        bgcolor="rgba(0,0,0,0)",
    )
    fig5.update_layout(coloraxis_colorbar=dict(title="Value (₹)", tickformat="~s"))
    render_chart(right, "6. India transaction map", set_chart_style(fig5, height=420), "No state totals are available for this period.")
else:
    render_chart(left, "5. Top states by transaction value", None)
    render_chart(right, "6. India transaction map", None)
st.caption("Map bubbles sit near state and union territory centres; size and shade show transaction value. Hover for state totals.")

st.markdown("### District-level transaction and user relationship")
if latest_period and not scope_map_txn.empty:
    tx_by_district = scope_map_txn.groupby(["state_key", "state_label", "district_key", "district_label"], as_index=False).agg(
        amount=("amount", "sum"), trans_counts=("trans_counts", "sum")
    )
    latest_map_users = scope_map_users.loc[
        scope_map_users["year"].eq(latest_period[0]) & scope_map_users["quarter"].eq(latest_period[1])
    ]
    users_by_district = latest_map_users.groupby(["state_key", "district_key"], as_index=False).agg(
        registered_user_counts=("registered_user_counts", "sum")
    )
    district_join = tx_by_district.merge(users_by_district, on=["state_key", "district_key"], how="inner")
    district_join["location"] = district_join["state_label"] + " · " + district_join["district_label"]
    district_join = district_join.nlargest(40, "amount")
    if not district_join.empty:
        fig7 = px.scatter(
            district_join,
            x="registered_user_counts",
            y="amount",
            size="trans_counts",
            color="state_label" if selected_state is None else None,
            hover_name="location",
            hover_data={"registered_user_counts": ":,", "amount": ":,.0f", "trans_counts": ":,"},
            size_max=28,
            labels={"registered_user_counts": f"Registered users ({latest_label})", "amount": "Transaction value (₹)", "state_label": "State"},
        )
        fig7.update_xaxes(type="log", tickformat="~s", title=f"Registered users ({latest_label})")
        fig7.update_yaxes(type="log", tickformat="~s", title="Transaction value across selected period (₹)")
        render_chart(st.container(), "7. District activity and user adoption", set_chart_style(fig7), "No district records match the filters.")
    else:
        render_chart(st.container(), "7. District activity and user adoption", None)
else:
    render_chart(st.container(), "7. District activity and user adoption", None, "No district records match the filters.")

st.markdown("### Top locations and nationwide device usage")

if latest_period and not scope_top_txn.empty:
    top_txn_period = scope_top_txn.groupby(["state_key", "state_label", "district_key", "district_label"], as_index=False).agg(
        amount=("amount", "sum"), trans_counts=("trans_counts", "sum")
    )
    latest_top_users = scope_top_users.loc[
        scope_top_users["year"].eq(latest_period[0]) & scope_top_users["quarter"].eq(latest_period[1])
    ].groupby(["state_key", "district_key"], as_index=False).agg(
        registered_user_counts=("registered_user_counts", "sum")
    )
    top_join = top_txn_period.merge(latest_top_users, on=["state_key", "district_key"], how="inner")
    top_join["location"] = top_join["state_label"] + " · " + top_join["district_label"]
    top_join = top_join.nlargest(10, "amount").sort_values("amount", ascending=False)
    if not top_join.empty:
        fig7 = make_subplots(specs=[[{"secondary_y": True}]])
        fig7.add_trace(go.Bar(x=top_join["location"], y=top_join["amount"], name="Transaction amount"), secondary_y=False)
        fig7.add_trace(go.Scatter(x=top_join["location"], y=top_join["registered_user_counts"], name="Registered users", mode="lines+markers", line=dict(color="#d18a24", width=3)), secondary_y=True)
        fig7.update_xaxes(title=None, tickangle=-35)
        fig7.update_yaxes(title_text="Transaction amount (₹)", tickformat="~s", secondary_y=False)
        fig7.update_yaxes(title_text=f"Registered users ({latest_label})", tickformat="~s", secondary_y=True)
        render_chart(st.container(), "8. Top locations: transactions and users", set_chart_style(fig7, height=410), "No matching top-location pairs are available.")
    else:
        render_chart(st.container(), "8. Top locations: transactions and users", None, "The top files have no matched locations for this selection.")
else:
    render_chart(st.container(), "8. Top locations: transactions and users", None, "No matching top-location pairs are available.")

country_brand_scope = filtered(data["aggregated_user"], year_range, quarters)
country_brand_periods = sorted(
    set(zip(country_brand_scope["year"].astype(int), country_brand_scope["quarter"].astype(int)))
)
if country_brand_periods:
    brand_period = country_brand_periods[-1]
    brand_label = f"{brand_period[0]} Q{brand_period[1]}"
    brand_rows = country_brand_scope.loc[
        country_brand_scope["year"].eq(brand_period[0]) & country_brand_scope["quarter"].eq(brand_period[1])
    ].copy()
    share_table = brand_rows.pivot_table(index="state_label", columns="brand", values="percentage", aggfunc="mean")
    user_table = brand_rows.pivot_table(index="state_label", columns="brand", values="user_counts", aggfunc="sum")
    state_order = sorted(brand_rows["state_label"].dropna().unique().tolist())
    brand_order = (
        brand_rows.groupby("brand")["user_counts"].sum().sort_values(ascending=False).index.tolist()
    )
    share_table = share_table.reindex(index=state_order, columns=brand_order).fillna(0)
    user_table = user_table.reindex(index=state_order, columns=brand_order).fillna(0)
    fig8 = go.Figure(
        data=go.Heatmap(
            z=share_table.to_numpy(),
            x=share_table.columns.tolist(),
            y=share_table.index.tolist(),
            customdata=user_table.to_numpy(),
            zmin=0,
            zmax=0.5,
            colorscale=[[0, "#fbf8fe"], [0.35, "#d9c2eb"], [0.72, "#9a6bc1"], [1, "#4a187d"]],
            colorbar=dict(title="Brand share", tickformat=".0%"),
            hovertemplate="%{y}<br>Brand: %{x}<br>Brand share: %{z:.1%}<br>Users: %{customdata:,.0f}<extra></extra>",
        )
    )
    fig8.update_xaxes(side="top", tickangle=-35, title="Device brand")
    fig8.update_yaxes(autorange="reversed", title="State / union territory")
    render_chart(st.container(), f"9. Device brand usage by state · {brand_label}", set_chart_style(fig8, height=780))
    st.caption("This nationwide view uses `aggregated_user.csv` brand counts and shares. Transaction rows do not include a device-brand field, so the source supports state-level brand usage comparison rather than matching a brand to an individual transaction.")
else:
    render_chart(st.container(), "9. Device brand usage by state", None, "No device brand records match these filters.")

with st.expander("How the six CSV files connect", expanded=False):
    st.markdown(
        """
        The shared time and geography fields connect each dataset. A saved row-number column in the source files is discarded during loading.

        - **Aggregated files:** `aggregated_transaction` and `aggregated_user` share `state + year + quarter`; transaction type and device brand are separate dimensions.
        - **District map files:** `map_transaction` and `map_user` join on `state + year + quarter + district` after removing the optional `district` suffix and normalizing spaces.
        - **Top-location files:** `top_transaction` and `top_user` use that same normalized district key. Their ranked subsets do not contain exactly the same districts, so comparisons use only matched locations.
        - The district activity chart sums transaction measures across the selected period and compares them with registrations in the latest selected quarter.
        - Device-brand rows share state, year, and quarter with transaction summaries. The supplied files do not link device brands to individual transactions.
        """
    )
    map_matches = data["map_transaction"][JOIN_KEYS].drop_duplicates().merge(
        data["map_user"][JOIN_KEYS].drop_duplicates(), on=JOIN_KEYS, how="inner"
    )
    top_tx_keys = data["top_transaction"][JOIN_KEYS].drop_duplicates()
    top_user_keys = data["top_user"][JOIN_KEYS].drop_duplicates()
    top_matches = top_tx_keys.merge(top_user_keys, on=JOIN_KEYS, how="inner")
    rel_cols = st.columns(3)
    rel_cols[0].metric("District map matches", f"{len(map_matches):,} / {len(data['map_transaction']):,}")
    rel_cols[1].metric("Top-location matches", f"{len(top_matches):,} / {len(top_tx_keys):,}")
    rel_cols[2].metric("Loaded source files", f"{len(data)}")

st.caption("Source data covers the years and locations represented in the six supplied CSV files. Figures update when the sidebar filters change.")
