from __future__ import annotations

# Written with AI assistance.
# AI helped generate the first code structure, improve the Streamlit layout,
# debug display issues, and explain how to prepare the presentation.
# I provided the project idea and assignment direction, tested the app,
# requested changes, checked the output, and iterated on the debugging process.

from html import escape
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# Main file paths used by the app.
APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "covid_csse_source" / "csse_covid_19_data" / "csse_covid_19_time_series"
LOOKUP_PATH = APP_DIR / "covid_csse_source" / "csse_covid_19_data" / "UID_ISO_FIPS_LookUp_Table.csv"
COUNTY_GEOJSON_PATH = APP_DIR / "assets" / "us-counties.geojson"

# CSV files from the Johns Hopkins CSSE dataset.
GLOBAL_FILES = {
    "confirmed": "time_series_covid19_confirmed_global.csv",
    "deaths": "time_series_covid19_deaths_global.csv",
    "recovered": "time_series_covid19_recovered_global.csv",
}

US_FILES = {
    "confirmed": "time_series_covid19_confirmed_US.csv",
    "deaths": "time_series_covid19_deaths_US.csv",
}

# Display labels used in charts, tables, and controls.
METRIC_LABELS = {
    "confirmed": "Confirmed",
    "deaths": "Deaths",
    "recovered": "Recovered",
}

# Plotly needs state abbreviations for the US state map.
STATE_ABBREVIATIONS = {
    "Alabama": "AL",
    "Alaska": "AK",
    "Arizona": "AZ",
    "Arkansas": "AR",
    "California": "CA",
    "Colorado": "CO",
    "Connecticut": "CT",
    "Delaware": "DE",
    "District of Columbia": "DC",
    "Florida": "FL",
    "Georgia": "GA",
    "Hawaii": "HI",
    "Idaho": "ID",
    "Illinois": "IL",
    "Indiana": "IN",
    "Iowa": "IA",
    "Kansas": "KS",
    "Kentucky": "KY",
    "Louisiana": "LA",
    "Maine": "ME",
    "Maryland": "MD",
    "Massachusetts": "MA",
    "Michigan": "MI",
    "Minnesota": "MN",
    "Mississippi": "MS",
    "Missouri": "MO",
    "Montana": "MT",
    "Nebraska": "NE",
    "Nevada": "NV",
    "New Hampshire": "NH",
    "New Jersey": "NJ",
    "New Mexico": "NM",
    "New York": "NY",
    "North Carolina": "NC",
    "North Dakota": "ND",
    "Ohio": "OH",
    "Oklahoma": "OK",
    "Oregon": "OR",
    "Pennsylvania": "PA",
    "Rhode Island": "RI",
    "South Carolina": "SC",
    "South Dakota": "SD",
    "Tennessee": "TN",
    "Texas": "TX",
    "Utah": "UT",
    "Vermont": "VT",
    "Virginia": "VA",
    "Washington": "WA",
    "West Virginia": "WV",
    "Wisconsin": "WI",
    "Wyoming": "WY",
    "American Samoa": "AS",
    "Guam": "GU",
    "Northern Mariana Islands": "MP",
    "Puerto Rico": "PR",
    "Virgin Islands": "VI",
}

# These columns control the map color scale for each metric.
COLOR_COLUMNS = {
    "confirmed": "confirmed_cumulative",
    "deaths": "deaths_cumulative",
    "recovered": "recovered_cumulative",
}


st.set_page_config(
    page_title="COVID-19 Country Lookup",
    page_icon="",
    layout="wide",
)

# Small CSS layer for cleaner cards and better spacing in Streamlit.
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 12px 14px;
        color: #0f172a;
    }
    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] p,
    div[data-testid="stMetric"] span {
        color: #334155 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #0f172a !important;
        font-size: 1.45rem;
        font-weight: 700;
    }
    div[data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600;
    }
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
        gap: 14px;
        margin: 14px 0 22px;
    }
    .metric-card {
        min-height: 118px;
        background: #f8fafc;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 18px 20px;
        color: #0f172a;
    }
    .metric-card-label {
        color: #334155;
        font-size: 1.02rem;
        font-weight: 650;
        line-height: 1.25;
        overflow-wrap: normal;
        white-space: normal;
    }
    .metric-card-value {
        color: #0f172a;
        font-size: 1.75rem;
        font-weight: 750;
        line-height: 1.15;
        margin-top: 18px;
        overflow-wrap: anywhere;
    }
    .small-note { color: #64748b; font-size: 0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_int(value: object) -> str:
    # Format numbers for display and keep missing values readable.
    if pd.isna(value):
        return "N/A"
    return f"{int(round(float(value))):,}"


def format_pct(value: object) -> str:
    # Format ratios like case fatality and recovery rate.
    if pd.isna(value):
        return "N/A"
    return f"{float(value):.2%}"


def metric_grid(metrics: list[tuple[str, str]]) -> None:
    # Custom metric cards avoid Streamlit truncating long labels and numbers.
    cards = "\n".join(
        (
            "<div class='metric-card'>"
            f"<div class='metric-card-label'>{escape(label)}</div>"
            f"<div class='metric-card-value'>{escape(value)}</div>"
            "</div>"
        )
        for label, value in metrics
    )
    st.markdown(f"<div class='metric-grid'>{cards}</div>", unsafe_allow_html=True)


def find_date_columns(columns: list[str]) -> list[str]:
    # CSSE date columns are named like 1/22/20, so parseable columns are dates.
    date_cols: list[str] = []
    for column in columns:
        try:
            pd.to_datetime(column, format="%m/%d/%y")
        except (TypeError, ValueError):
            continue
        date_cols.append(column)
    return date_cols


@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame:
    # Load local CSV files so the app works even without internet access.
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_lookup_table() -> pd.DataFrame:
    # Lookup table provides ISO codes used by the global choropleth map.
    if not LOOKUP_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(LOOKUP_PATH)


@st.cache_data(show_spinner=False)
def load_county_geojson() -> dict:
    # County boundaries are used for the US county-level map.
    if not COUNTY_GEOJSON_PATH.exists():
        return {"type": "FeatureCollection", "features": []}
    with COUNTY_GEOJSON_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data(show_spinner="Preparing global country data...")
def build_global_dataset() -> tuple[pd.DataFrame, pd.DataFrame, list[pd.Timestamp]]:
    # Build one clean country-date table from the global CSSE files.
    metric_frames: list[pd.DataFrame] = []
    country_meta: pd.DataFrame | None = None

    for metric, filename in GLOBAL_FILES.items():
        raw = load_csv(filename)
        date_cols = find_date_columns(list(raw.columns))

        # Combine province/state rows so each country has one value per date.
        aggregated = raw.groupby("Country/Region", as_index=False)[date_cols].sum()
        long_df = aggregated.melt(
            id_vars=["Country/Region"],
            value_vars=date_cols,
            var_name="date",
            value_name=f"{metric}_cumulative",
        )
        long_df = long_df.rename(columns={"Country/Region": "country"})
        long_df["date"] = pd.to_datetime(long_df["date"], format="%m/%d/%y")
        long_df = long_df.sort_values(["country", "date"])
        # Daily values are calculated from cumulative values.
        daily_raw = long_df.groupby("country")[f"{metric}_cumulative"].diff()
        daily_raw = daily_raw.fillna(long_df[f"{metric}_cumulative"])
        long_df[f"{metric}_daily_raw"] = daily_raw
        # Negative days usually come from data corrections, so the display uses zero.
        long_df[f"{metric}_daily"] = daily_raw.clip(lower=0)
        long_df[f"{metric}_7day_avg"] = (
            long_df.groupby("country")[f"{metric}_daily"]
            .transform(lambda series: series.rolling(7, min_periods=1).mean())
        )
        long_df[f"{metric}_available"] = True

        if metric == "recovered":
            # Recovered data was stopped later in the dataset, so show those periods as N/A.
            long_df["recovered_available"] = True
            for _, group in long_df.groupby("country", sort=False):
                cumulative = group["recovered_cumulative"]
                stopped = group[(cumulative.shift(1) > 0) & (cumulative == 0)]
                if stopped.empty:
                    continue
                stop_date = stopped["date"].iloc[0]
                mask = (long_df["country"] == group["country"].iloc[0]) & (long_df["date"] >= stop_date)
                long_df.loc[mask, "recovered_available"] = False
                for column in [
                    "recovered_cumulative",
                    "recovered_daily_raw",
                    "recovered_daily",
                    "recovered_7day_avg",
                ]:
                    long_df.loc[mask, column] = pd.NA
        metric_frames.append(long_df)

        if country_meta is None:
            # Average coordinates give each country a marker location on the globe.
            meta = raw.groupby("Country/Region", as_index=False).agg({"Lat": "mean", "Long": "mean"})
            country_meta = meta.rename(columns={"Country/Region": "country", "Long": "lon", "Lat": "lat"})

    merged = metric_frames[0]
    for frame in metric_frames[1:]:
        merged = merged.merge(frame, on=["country", "date"], how="outer")

    merged = merged.sort_values(["country", "date"]).reset_index(drop=True)
    # Extra ratios help summarize severity and recovery where data is available.
    merged["case_fatality_ratio"] = merged["deaths_cumulative"] / merged["confirmed_cumulative"].replace(0, pd.NA)
    merged["recovery_ratio"] = merged["recovered_cumulative"] / merged["confirmed_cumulative"].replace(0, pd.NA)

    map_meta = add_iso3_codes(country_meta if country_meta is not None else pd.DataFrame())
    dates = sorted(merged["date"].dropna().unique())
    dates = [pd.Timestamp(date) for date in dates]
    return merged, map_meta, dates


def add_iso3_codes(country_meta: pd.DataFrame) -> pd.DataFrame:
    # Add ISO-3 country codes because Plotly choropleth maps use them.
    lookup = load_lookup_table()
    if lookup.empty or country_meta.empty:
        country_meta = country_meta.copy()
        country_meta["iso3"] = pd.NA
        return country_meta

    if "Country_Region" not in lookup.columns or "iso3" not in lookup.columns:
        country_meta = country_meta.copy()
        country_meta["iso3"] = pd.NA
        return country_meta

    iso_lookup = (
        lookup[["Country_Region", "iso3"]]
        .dropna()
        .drop_duplicates()
        .rename(columns={"Country_Region": "country"})
    )
    iso_lookup = iso_lookup.groupby("country", as_index=False).first()

    manual_iso = pd.DataFrame(
        # A few CSSE names need manual mapping to standard ISO-3 codes.
        [
            {"country": "Antarctica", "iso3": "ATA"},
            {"country": "Congo (Brazzaville)", "iso3": "COG"},
            {"country": "Congo (Kinshasa)", "iso3": "COD"},
            {"country": "Cote d'Ivoire", "iso3": "CIV"},
            {"country": "Czechia", "iso3": "CZE"},
            {"country": "Diamond Princess", "iso3": pd.NA},
            {"country": "Holy See", "iso3": "VAT"},
            {"country": "Kosovo", "iso3": "XKX"},
            {"country": "MS Zaandam", "iso3": pd.NA},
            {"country": "Taiwan*", "iso3": "TWN"},
            {"country": "US", "iso3": "USA"},
            {"country": "West Bank and Gaza", "iso3": "PSE"},
        ]
    )

    iso_lookup = pd.concat([iso_lookup, manual_iso], ignore_index=True).drop_duplicates("country", keep="last")
    return country_meta.merge(iso_lookup, on="country", how="left")


@st.cache_data(show_spinner="Preparing United States detail data...")
def build_us_dataset() -> tuple[pd.DataFrame, list[pd.Timestamp]]:
    # Build a county-date table from the US confirmed and deaths files.
    confirmed = load_csv(US_FILES["confirmed"])
    deaths = load_csv(US_FILES["deaths"])
    confirmed_dates = find_date_columns(list(confirmed.columns))
    death_dates = find_date_columns(list(deaths.columns))

    confirmed_long = confirmed.melt(
        # Convert the wide date columns into rows for easier filtering.
        id_vars=["Province_State", "Admin2", "Combined_Key", "FIPS", "Lat", "Long_"],
        value_vars=confirmed_dates,
        var_name="date",
        value_name="confirmed_cumulative",
    )
    confirmed_long["date"] = pd.to_datetime(confirmed_long["date"], format="%m/%d/%y")

    death_id_cols = ["Province_State", "Admin2", "Combined_Key", "FIPS", "Lat", "Long_", "Population"]
    deaths_long = deaths.melt(
        # Deaths data also includes population, which is used for per-100k rates.
        id_vars=death_id_cols,
        value_vars=death_dates,
        var_name="date",
        value_name="deaths_cumulative",
    )
    deaths_long["date"] = pd.to_datetime(deaths_long["date"], format="%m/%d/%y")

    merged = confirmed_long.merge(
        # Join confirmed and death values for the same county and date.
        deaths_long[
            ["Province_State", "Admin2", "Combined_Key", "FIPS", "date", "Population", "deaths_cumulative"]
        ],
        on=["Province_State", "Admin2", "Combined_Key", "FIPS", "date"],
        how="outer",
    )
    merged = merged.rename(
        columns={
            "Province_State": "state",
            "Admin2": "county",
            "Combined_Key": "location",
            "Long_": "lon",
            "Population": "population",
        }
    )
    merged["fips"] = pd.to_numeric(merged["FIPS"], errors="coerce").astype("Int64").astype(str).str.zfill(5)
    merged.loc[merged["FIPS"].isna(), "fips"] = pd.NA
    merged["county"] = merged["county"].fillna("Unassigned")
    merged["location"] = merged["location"].fillna(merged["county"] + ", " + merged["state"])
    merged = merged.sort_values(["state", "county", "date"])

    for metric in ["confirmed", "deaths"]:
        # Calculate daily values and 7-day averages for each county.
        cumulative = f"{metric}_cumulative"
        daily = f"{metric}_daily"
        raw_daily = merged.groupby(["state", "county"])[cumulative].diff()
        raw_daily = raw_daily.fillna(merged[cumulative])
        merged[f"{metric}_daily_raw"] = raw_daily
        merged[daily] = raw_daily.clip(lower=0)
        merged[f"{metric}_7day_avg"] = (
            merged.groupby(["state", "county"])[daily]
            .transform(lambda series: series.rolling(7, min_periods=1).mean())
        )

    # Per-100k rates make counties with different population sizes easier to compare.
    merged["confirmed_per_100k"] = merged["confirmed_cumulative"] / merged["population"].replace(0, pd.NA) * 100000
    merged["deaths_per_100k"] = merged["deaths_cumulative"] / merged["population"].replace(0, pd.NA) * 100000

    dates = sorted(merged["date"].dropna().unique())
    dates = [pd.Timestamp(date) for date in dates]
    return merged.reset_index(drop=True), dates


def aggregate_us_state(us_df: pd.DataFrame) -> pd.DataFrame:
    # Aggregate county rows to state-level totals for the state map.
    value_cols = ["confirmed_cumulative", "deaths_cumulative", "population"]
    grouped = us_df.groupby(["state", "date"], as_index=False)[value_cols].sum()
    grouped = grouped.sort_values(["state", "date"])
    for metric in ["confirmed", "deaths"]:
        grouped[f"{metric}_daily_raw"] = grouped.groupby("state")[f"{metric}_cumulative"].diff()
        grouped[f"{metric}_daily_raw"] = grouped[f"{metric}_daily_raw"].fillna(grouped[f"{metric}_cumulative"])
        grouped[f"{metric}_daily"] = grouped[f"{metric}_daily_raw"].clip(lower=0)
        grouped[f"{metric}_7day_avg"] = (
            grouped.groupby("state")[f"{metric}_daily"]
            .transform(lambda series: series.rolling(7, min_periods=1).mean())
        )
    grouped["confirmed_per_100k"] = grouped["confirmed_cumulative"] / grouped["population"].replace(0, pd.NA) * 100000
    grouped["deaths_per_100k"] = grouped["deaths_cumulative"] / grouped["population"].replace(0, pd.NA) * 100000
    return grouped


def build_globe(
    lookup: pd.DataFrame,
    map_meta: pd.DataFrame,
    selected_date: pd.Timestamp,
    metric: str,
    selected_country: str,
) -> go.Figure:
    # Build the interactive global map for the selected date and metric.
    color_column = COLOR_COLUMNS.get(metric, "confirmed_cumulative")
    map_df = lookup[lookup["date"] == selected_date].merge(map_meta, on="country", how="left")
    map_df = map_df.dropna(subset=["iso3"])

    fig = go.Figure(
        go.Choropleth(
            locations=map_df["iso3"],
            z=map_df[color_column].fillna(0),
            text=map_df["country"],
            colorscale="YlOrRd",
            marker_line_color="rgba(255,255,255,0.55)",
            marker_line_width=0.35,
            colorbar_title=METRIC_LABELS[metric],
            customdata=map_df[
                [
                    "country",
                    "confirmed_daily",
                    "confirmed_cumulative",
                    "deaths_daily",
                    "deaths_cumulative",
                    "recovered_daily",
                    "recovered_cumulative",
                ]
            ],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "New confirmed: %{customdata[1]:,.0f}<br>"
                "Cumulative confirmed: %{customdata[2]:,.0f}<br>"
                "New deaths: %{customdata[3]:,.0f}<br>"
                "Cumulative deaths: %{customdata[4]:,.0f}<br>"
                "New recovered: %{customdata[5]:,.0f}<br>"
                "Cumulative recovered: %{customdata[6]:,.0f}<extra></extra>"
            ),
        )
    )

    selected = map_df[map_df["country"] == selected_country]
    projection_rotation = {"lon": 0, "lat": 0, "roll": 0}
    if not selected.empty:
        # Center the globe on the selected country after a click or sidebar change.
        selected_lon = pd.to_numeric(selected["lon"], errors="coerce").dropna()
        selected_lat = pd.to_numeric(selected["lat"], errors="coerce").dropna()
        if not selected_lon.empty and not selected_lat.empty:
            projection_rotation = {
                "lon": float(selected_lon.iloc[0]),
                "lat": max(min(float(selected_lat.iloc[0]), 60), -60),
                "roll": 0,
            }
        fig.add_trace(
            go.Scattergeo(
                lon=selected["lon"],
                lat=selected["lat"],
                mode="markers",
                marker=dict(size=10, color="#0f172a", line=dict(width=2, color="#ffffff")),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.update_geos(
        projection_type="orthographic",
        projection_rotation=projection_rotation,
        showland=True,
        landcolor="#e5e7eb",
        showocean=True,
        oceancolor="#dbeafe",
        showcountries=True,
        countrycolor="rgba(15,23,42,0.35)",
        showcoastlines=False,
        showframe=False,
        lataxis_showgrid=False,
        lonaxis_showgrid=False,
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=520,
        paper_bgcolor="rgba(0,0,0,0)",
        geo_bgcolor="rgba(0,0,0,0)",
        uirevision=f"global-globe-{selected_country}",
    )
    return fig


def build_us_state_map(state_df: pd.DataFrame, selected_date: pd.Timestamp, metric: str, selected_state: str) -> go.Figure:
    # Build a clickable US state map.
    day = state_df[state_df["date"] == selected_date].copy()
    day["state_code"] = day["state"].map(STATE_ABBREVIATIONS)
    day = day.dropna(subset=["state_code"])
    value_col = f"{metric}_cumulative"

    fig = go.Figure(
        go.Choropleth(
            locations=day["state_code"],
            z=day[value_col].fillna(0),
            locationmode="USA-states",
            colorscale="Reds",
            marker_line_color="white",
            marker_line_width=0.7,
            text=day["state"],
            customdata=day[["state", f"{metric}_daily", f"{metric}_cumulative", "population"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Daily: %{customdata[1]:,.0f}<br>"
                "Cumulative: %{customdata[2]:,.0f}<br>"
                "Population: %{customdata[3]:,.0f}<extra></extra>"
            ),
            colorbar_title=METRIC_LABELS[metric],
        )
    )

    selected_code = STATE_ABBREVIATIONS.get(selected_state)
    if selected_code:
        # Draw a dark outline around the selected state.
        selected = day[day["state_code"] == selected_code]
        if not selected.empty:
            fig.add_trace(
                go.Choropleth(
                    locations=selected["state_code"],
                    z=[0],
                    locationmode="USA-states",
                    colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]],
                    showscale=False,
                    marker_line_color="#111827",
                    marker_line_width=2.4,
                    hoverinfo="skip",
                )
            )

    fig.update_geos(scope="usa", showlakes=True, lakecolor="#dbeafe")
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0))
    return fig


def build_us_county_map(
    us_df: pd.DataFrame,
    selected_state: str,
    selected_county: str | None,
    selected_date: pd.Timestamp,
    metric: str,
) -> go.Figure:
    # Build a county-level map for the selected state.
    day = us_df[(us_df["state"] == selected_state) & (us_df["date"] == selected_date)].copy()
    day = day.dropna(subset=["fips"])
    day = day[day["fips"].str.match(r"^\d{5}$", na=False)]
    value_col = f"{metric}_cumulative"
    daily_col = f"{metric}_daily"
    day["selected"] = day["county"].eq(selected_county).map({True: "Selected", False: "Other"})

    county_geojson = load_county_geojson()
    state_fips = sorted({fips[:2] for fips in day["fips"].dropna()})
    if state_fips:
        # Keep only the selected state's county shapes to make the map faster.
        state_features = [
            feature
            for feature in county_geojson.get("features", [])
            if str(feature.get("id", ""))[:2] in state_fips
        ]
        county_geojson = {"type": "FeatureCollection", "features": state_features}

    fig = px.choropleth(
        day,
        geojson=county_geojson,
        locations="fips",
        color=value_col,
        color_continuous_scale="Reds",
        hover_name="county",
        hover_data={
            "fips": False,
            daily_col: ":,.0f",
            value_col: ":,.0f",
            "population": ":,.0f",
        },
        labels={
            daily_col: f"Daily {METRIC_LABELS[metric]}",
            value_col: f"Cumulative {METRIC_LABELS[metric]}",
            "population": "Population",
        },
        custom_data=["county"],
    )

    fig.update_geos(
        fitbounds="locations",
        visible=False,
        projection_type="mercator",
    )
    fig.update_traces(marker_line_width=0.25, marker_line_color="white")
    fig.update_layout(height=650, margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar_title=METRIC_LABELS[metric])
    return fig


def build_global_curve(country_df: pd.DataFrame, metric: str, mode: str, selected_date: pd.Timestamp) -> go.Figure:
    # Build the time-series chart for one selected country.
    label = METRIC_LABELS[metric]
    fig = go.Figure()

    if mode in ["Daily", "Both"]:
        fig.add_trace(
            go.Bar(
                x=country_df["date"],
                y=country_df[f"{metric}_daily"],
                name=f"Daily {label.lower()}",
                marker_color="#fb923c",
                opacity=0.55,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=country_df["date"],
                y=country_df[f"{metric}_7day_avg"],
                name="7-day average",
                line=dict(color="#dc2626", width=2.5),
            )
        )

    if mode in ["Cumulative", "Both"]:
        fig.add_trace(
            go.Scatter(
                x=country_df["date"],
                y=country_df[f"{metric}_cumulative"],
                name=f"Cumulative {label.lower()}",
                line=dict(color="#2563eb", width=2.5),
            )
        )

    fig.add_vline(x=selected_date, line_dash="dash", line_color="#111827")
    fig.update_layout(
        height=430,
        margin=dict(l=0, r=0, t=10, b=0),
        hovermode="x unified",
        yaxis_title=label,
        legend_orientation="h",
    )
    return fig


def build_us_curve(location_df: pd.DataFrame, metric: str, mode: str, selected_date: pd.Timestamp) -> go.Figure:
    # Build the time-series chart for one selected US state or county.
    label = METRIC_LABELS[metric]
    fig = go.Figure()

    if mode in ["Daily", "Both"]:
        fig.add_trace(
            go.Bar(
                x=location_df["date"],
                y=location_df[f"{metric}_daily"],
                name=f"Daily {label.lower()}",
                marker_color="#38bdf8",
                opacity=0.55,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=location_df["date"],
                y=location_df[f"{metric}_7day_avg"],
                name="7-day average",
                line=dict(color="#0369a1", width=2.5),
            )
        )

    if mode in ["Cumulative", "Both"]:
        fig.add_trace(
            go.Scatter(
                x=location_df["date"],
                y=location_df[f"{metric}_cumulative"],
                name=f"Cumulative {label.lower()}",
                line=dict(color="#7c3aed", width=2.5),
            )
        )

    fig.add_vline(x=selected_date, line_dash="dash", line_color="#111827")
    fig.update_layout(
        height=430,
        margin=dict(l=0, r=0, t=10, b=0),
        hovermode="x unified",
        yaxis_title=label,
        legend_orientation="h",
    )
    return fig


def selected_plotly_point(event: object) -> dict | None:
    # Streamlit returns Plotly click data in a nested event object.
    if not event:
        return None
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if selection is None:
        return None
    points = getattr(selection, "points", None)
    if points is None and isinstance(selection, dict):
        points = selection.get("points")
    if not points:
        return None
    point = points[0]
    return dict(point) if not isinstance(point, dict) else point


def first_custom_value(point: dict | None) -> object | None:
    # Extract the clicked country, state, or county name from Plotly event data.
    if not point:
        return None
    customdata = point.get("customdata")
    if isinstance(customdata, (list, tuple)) and customdata:
        return customdata[0]
    if customdata is not None:
        return customdata
    return point.get("text") or point.get("location")


def show_global_dashboard() -> None:
    # Main assignment view: country/date lookup with cards, map, and charts.
    global_df, map_meta, dates = build_global_dataset()
    countries = sorted(global_df["country"].dropna().unique())
    min_date, max_date = min(dates), max(dates)
    if "selected_country" not in st.session_state or st.session_state.selected_country not in countries:
        st.session_state.selected_country = "US" if "US" in countries else countries[0]

    with st.sidebar:
        # Sidebar controls drive the selected country, date, metric, and chart style.
        st.header("Global query")
        country = st.selectbox("Country or region", countries, index=countries.index(st.session_state.selected_country))
        st.session_state.selected_country = country
        selected_date = pd.Timestamp(
            st.slider("Date", min_value=min_date.date(), max_value=max_date.date(), value=max_date.date())
        )
        metric = st.radio("Metric", ["confirmed", "deaths", "recovered"], format_func=lambda x: METRIC_LABELS[x])
        chart_mode = st.radio("Curve", ["Daily", "Cumulative", "Both"], horizontal=True)
        compare_countries = st.multiselect(
            "Comparison countries",
            countries,
            default=[country],
            help="Add countries here to compare the selected metric over time.",
        )

    current = global_df[(global_df["country"] == country) & (global_df["date"] == selected_date)]
    if current.empty:
        # This should be rare, but keeps the app from crashing on missing data.
        st.error("No data is available for that country/date selection.")
        return
    row = current.iloc[0]

    st.subheader(f"{country} on {selected_date:%B %d, %Y}")
    st.markdown(
        f"<div class='small-note'>Dataset range: {min_date:%Y-%m-%d} to {max_date:%Y-%m-%d}. "
        "Daily values are calculated from cumulative CSSE columns.</div>",
        unsafe_allow_html=True,
    )

    metric_grid(
        [
            ("New Confirmed", format_int(row["confirmed_daily"])),
            ("Cumulative Confirmed", format_int(row["confirmed_cumulative"])),
            ("New Deaths", format_int(row["deaths_daily"])),
            ("Cumulative Deaths", format_int(row["deaths_cumulative"])),
            ("New Recovered", format_int(row["recovered_daily"])),
            ("Cumulative Recovered", format_int(row["recovered_cumulative"])),
        ]
    )

    left, right = st.columns([1.1, 1])
    with left:
        # Clicking the globe updates the selected country and reruns the dashboard.
        globe_event = st.plotly_chart(
            build_globe(global_df, map_meta, selected_date, metric, country),
            width="stretch",
            key="global_globe",
            on_select="rerun",
            selection_mode="points",
            config={"scrollZoom": True},
        )
        clicked_country = first_custom_value(selected_plotly_point(globe_event))
        if clicked_country in countries and clicked_country != st.session_state.selected_country:
            st.session_state.selected_country = clicked_country
            st.rerun()
    with right:
        # Table view shows the same metrics with 7-day averages.
        metric_table = pd.DataFrame(
            [
                {
                    "Metric": "Confirmed",
                    "Daily": format_int(row["confirmed_daily"]),
                    "Cumulative": format_int(row["confirmed_cumulative"]),
                    "7-day average": format_int(row["confirmed_7day_avg"]),
                },
                {
                    "Metric": "Deaths",
                    "Daily": format_int(row["deaths_daily"]),
                    "Cumulative": format_int(row["deaths_cumulative"]),
                    "7-day average": format_int(row["deaths_7day_avg"]),
                },
                {
                    "Metric": "Recovered",
                    "Daily": format_int(row["recovered_daily"]),
                    "Cumulative": format_int(row["recovered_cumulative"]),
                    "7-day average": format_int(row["recovered_7day_avg"]),
                },
            ]
        )
        st.dataframe(metric_table, hide_index=True, width="stretch")

        derived_cols = st.columns(2)
        derived_cols[0].metric("Case Fatality Ratio", format_pct(row["case_fatality_ratio"]))
        derived_cols[1].metric("Recovery Ratio", format_pct(row["recovery_ratio"]))

        if row.get("recovered_available", True) is False:
            st.info(
                "Recovered data is unavailable for this country/date because the CSSE dataset stopped "
                "maintaining recovered cases and reset this country's recovered series to 0."
            )

        map_day = global_df[global_df["date"] == selected_date].copy()
        # Show a quick ranking for context on the selected date.
        top = map_day.nlargest(10, COLOR_COLUMNS[metric])[["country", COLOR_COLUMNS[metric]]]
        top = top.rename(columns={COLOR_COLUMNS[metric]: f"Cumulative {METRIC_LABELS[metric]}"})
        st.caption(f"Top countries by cumulative {METRIC_LABELS[metric].lower()} on selected date")
        st.dataframe(top, hide_index=True, width="stretch")

    st.subheader("Country curve")
    country_df = global_df[global_df["country"] == country].sort_values("date")
    st.plotly_chart(build_global_curve(country_df, metric, chart_mode, selected_date), width="stretch")

    if compare_countries:
        # Comparison chart supports the assignment requirement to add countries.
        st.subheader("Comparison")
        compare_df = global_df[global_df["country"].isin(compare_countries)].copy()
        y_col = f"{metric}_cumulative" if chart_mode == "Cumulative" else f"{metric}_daily"
        if chart_mode == "Both":
            y_col = f"{metric}_7day_avg"
        fig = px.line(
            compare_df,
            x="date",
            y=y_col,
            color="country",
            labels={y_col: f"{chart_mode} {METRIC_LABELS[metric]}"},
            height=430,
        )
        fig.add_vline(x=selected_date, line_dash="dash", line_color="#111827")
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified")
        st.plotly_chart(fig, width="stretch")


def show_us_dashboard() -> None:
    # Extra view for detailed US state and county exploration.
    us_df, dates = build_us_dataset()
    state_df = aggregate_us_state(us_df)
    states = sorted(us_df["state"].dropna().unique())
    min_date, max_date = min(dates), max(dates)
    if "selected_us_state" not in st.session_state or st.session_state.selected_us_state not in states:
        st.session_state.selected_us_state = states[0]
    if "us_level" not in st.session_state:
        st.session_state.us_level = "State"

    with st.sidebar:
        # US controls switch between state-level and county-level views.
        st.header("United States detail")
        level_options = ["State", "County"]
        level = st.radio("Level", level_options, index=level_options.index(st.session_state.us_level), horizontal=True)
        st.session_state.us_level = level
        selected_state = st.selectbox("State", states, index=states.index(st.session_state.selected_us_state))
        st.session_state.selected_us_state = selected_state
        selected_date = pd.Timestamp(
            st.slider(
                "US date",
                min_value=min_date.date(),
                max_value=max_date.date(),
                value=max_date.date(),
                key="us_date",
            )
        )
        metric = st.radio("US metric", ["confirmed", "deaths"], format_func=lambda x: METRIC_LABELS[x])
        chart_mode = st.radio("US curve", ["Daily", "Cumulative", "Both"], horizontal=True)

        selected_county = None
        if level == "County":
            counties = sorted(us_df.loc[us_df["state"] == selected_state, "county"].dropna().unique())
            if (
                "selected_us_county" not in st.session_state
                or st.session_state.selected_us_county not in counties
            ):
                st.session_state.selected_us_county = counties[0]
            selected_county = st.selectbox(
                "County",
                counties,
                index=counties.index(st.session_state.selected_us_county),
            )
            st.session_state.selected_us_county = selected_county

    if level == "State":
        # State mode uses aggregated county totals.
        location_df = state_df[state_df["state"] == selected_state].copy()
        current = location_df[location_df["date"] == selected_date]
        title = selected_state
    else:
        # County mode filters to one county inside the selected state.
        location_df = us_df[(us_df["state"] == selected_state) & (us_df["county"] == selected_county)].copy()
        current = location_df[location_df["date"] == selected_date]
        title = f"{selected_county}, {selected_state}"

    if current.empty:
        st.error("No US data is available for that selection.")
        return

    row = current.iloc[0]
    st.subheader(f"{title} on {selected_date:%B %d, %Y}")
    st.markdown(
        f"<div class='small-note'>US detail files include confirmed and deaths. "
        f"Dataset range: {min_date:%Y-%m-%d} to {max_date:%Y-%m-%d}.</div>",
        unsafe_allow_html=True,
    )

    metric_grid(
        [
            ("New Confirmed", format_int(row["confirmed_daily"])),
            ("Cumulative Confirmed", format_int(row["confirmed_cumulative"])),
            ("New Deaths", format_int(row["deaths_daily"])),
            ("Cumulative Deaths", format_int(row["deaths_cumulative"])),
            ("Population", format_int(row["population"])),
            ("Deaths / 100k", "N/A" if pd.isna(row["deaths_per_100k"]) else f"{row['deaths_per_100k']:.1f}"),
        ]
    )

    st.subheader("State map")
    st.caption("Full US state map. Click a state to make it the selected state in the sidebar.")
    # State map click events update the sidebar selection.
    state_event = st.plotly_chart(
        build_us_state_map(state_df, selected_date, metric, selected_state),
        width="stretch",
        key="us_state_map",
        on_select="rerun",
        selection_mode="points",
    )
    clicked_state = first_custom_value(selected_plotly_point(state_event))
    if clicked_state in states and clicked_state != st.session_state.selected_us_state:
        st.session_state.selected_us_state = clicked_state
        state_counties = sorted(us_df.loc[us_df["state"] == clicked_state, "county"].dropna().unique())
        if state_counties:
            st.session_state.selected_us_county = state_counties[0]
        st.rerun()

    st.subheader(f"{selected_state} county map")
    st.caption(
        "Independent county-level map for the selected state. Hover over any county area to see daily, "
        "cumulative, and population values. Click a county to make it the selected county in the sidebar."
    )
    # County map click events switch the app into county mode.
    county_event = st.plotly_chart(
        build_us_county_map(us_df, selected_state, selected_county, selected_date, metric),
        width="stretch",
        key="us_county_map",
        on_select="rerun",
        selection_mode="points",
    )
    clicked_county = first_custom_value(selected_plotly_point(county_event))
    if clicked_county:
        counties = sorted(us_df.loc[us_df["state"] == selected_state, "county"].dropna().unique())
        if clicked_county in counties and (
            clicked_county != st.session_state.get("selected_us_county") or st.session_state.us_level != "County"
        ):
            st.session_state.us_level = "County"
            st.session_state.selected_us_county = clicked_county
            st.rerun()

    st.subheader("Selected location curve")
    st.plotly_chart(build_us_curve(location_df.sort_values("date"), metric, chart_mode, selected_date), width="stretch")

    table = pd.DataFrame(
        [
            {
                "Metric": "Confirmed",
                "Daily": format_int(row["confirmed_daily"]),
                "Cumulative": format_int(row["confirmed_cumulative"]),
                "7-day average": format_int(row["confirmed_7day_avg"]),
                "Per 100k": "N/A" if pd.isna(row["confirmed_per_100k"]) else f"{row['confirmed_per_100k']:.1f}",
            },
            {
                "Metric": "Deaths",
                "Daily": format_int(row["deaths_daily"]),
                "Cumulative": format_int(row["deaths_cumulative"]),
                "7-day average": format_int(row["deaths_7day_avg"]),
                "Per 100k": "N/A" if pd.isna(row["deaths_per_100k"]) else f"{row['deaths_per_100k']:.1f}",
            },
        ]
    )
    st.dataframe(table, hide_index=True, width="stretch")

    if level == "State":
        # In state mode, show the largest counties for quick comparison.
        day_counties = us_df[(us_df["state"] == selected_state) & (us_df["date"] == selected_date)]
        top_counties = day_counties.nlargest(20, f"{metric}_cumulative")[
            ["county", f"{metric}_daily", f"{metric}_cumulative", "population"]
        ]
        st.subheader(f"Top counties in {selected_state}")
        st.dataframe(top_counties, hide_index=True, width="stretch")


def show_data_browser() -> None:
    # Simple raw data viewer for checking the source CSV files.
    st.subheader("Data browser")
    csv_files = sorted([path.name for path in DATA_DIR.glob("*.csv")])
    if LOOKUP_PATH.exists():
        csv_files.append(str(LOOKUP_PATH.relative_to(APP_DIR)))

    selected = st.selectbox("File", csv_files)
    if selected.endswith("UID_ISO_FIPS_LookUp_Table.csv"):
        df = load_lookup_table()
    else:
        df = load_csv(selected)

    st.write(f"Rows: {len(df):,} | Columns: {len(df.columns):,}")
    search = st.text_input("Search text in this file")
    filtered = df
    if search:
        # Search across the displayed CSV rows as plain text.
        text = df.astype(str).agg(" ".join, axis=1)
        filtered = df[text.str.contains(search, case=False, na=False)]
        st.write(f"Matches: {len(filtered):,}")

    st.dataframe(filtered.head(500), width="stretch")

    date_cols = find_date_columns(list(df.columns))
    metadata_cols = [col for col in df.columns if col not in date_cols]
    with st.expander("File structure"):
        # Show metadata columns and the detected date range.
        st.write("Metadata columns")
        st.code(", ".join(metadata_cols) if metadata_cols else "None")
        if date_cols:
            st.write(f"Date range: {date_cols[0]} to {date_cols[-1]} ({len(date_cols)} date columns)")


def show_notes() -> None:
    # Notes explain data assumptions and limitations to the user.
    st.subheader("Data notes")
    st.markdown(
        """
        - Source: Johns Hopkins CSSE COVID-19 time-series CSV files.
        - The local data directory is used first, so the app works consistently after the data has been downloaded.
        - Global files contain cumulative confirmed, deaths, and recovered values by country/region.
        - US files contain county-level confirmed and deaths data; the deaths file also includes population.
        - Daily values are calculated by subtracting the previous cumulative value from the selected date's cumulative value.
        - Some daily values may be negative in the raw data because public health datasets sometimes include corrections. The dashboard clips negative daily values to zero in the main display.
        - Recovered data is not reliable for the full period. The CSSE README says recovered cases stopped being maintained. In the raw recovered CSV, US resets to 0 after December 13, 2020, and many countries, including India, reset to 0 after August 4, 2021. The dashboard shows those stopped periods as `N/A` instead of treating them as real zero recoveries.
        - The downloaded CSSE time-series data ends on March 9, 2023.
        """
    )


def main() -> None:
    # Route between the app pages from the sidebar.
    st.title("COVID-19 Country Lookup")
    st.caption("Historical Johns Hopkins CSSE time-series data with country/date lookup, curves, globe view, and US detail.")

    if not DATA_DIR.exists():
        st.error(f"Data directory not found: {DATA_DIR}")
        st.stop()

    with st.sidebar:
        page = st.radio(
            "View",
            ["Global country lookup", "US state/county lookup", "Data browser", "Notes"],
        )

    if page == "Global country lookup":
        show_global_dashboard()
    elif page == "US state/county lookup":
        show_us_dashboard()
    elif page == "Data browser":
        show_data_browser()
    else:
        show_notes()


if __name__ == "__main__":
    main()
