import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from feature_engine.outliers import Winsorizer
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import recordlinkage
import missingno as msng
import great_expectations as gx
from splink import DuckDBAPI, Linker, SettingsCreator, block_on
import splink.comparison_library as cl

# --- Drop-in PyJanitor Helpers (works with any pandas version) ---
def clean_names(df: pd.DataFrame, remove_special: bool = True) -> pd.DataFrame:
    df = df.copy()
    cols = df.columns.astype(str).str.strip().str.lower()
    if remove_special:
        cols = cols.str.replace(r"[^a-z0-9_]", "_", regex=True)
    df.columns = cols.str.replace(r"_+", "_", regex=True).str.strip("_")
    return df

def remove_empty(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(how="all", axis=0).dropna(how="all", axis=1)

def coalesce_cols(df: pd.DataFrame, target: str, fallback: str, new_col: str) -> pd.DataFrame:
    df = df.copy()
    df[new_col] = df[target].fillna(df[fallback]).fillna("Unspecified")
    return df

st.query_params.lang="en_us"

# --- Page Config & Custom Styling ---
def set_language() -> None:
    if "selected_language" in st.session_state:
        st.query_params(
            lang=languages.get(st.session_state["selected_language"])
        )
#Language preconf
languages = {"English": "en_us", "Spanish": "es_mx"}
query_parameters = st.query_params["lang"]
if "lang" not in query_parameters:
    st.query_params.lang="en_us"
    #st.rerun()


st.set_page_config(page_title="Food Inspections Data Studio", page_icon="./assets/favicon.svg", layout="wide")
# Renders in the top-left of the sidebar (and main header when collapsed)
st.logo(
    "assets/logo.png",               # wide horizontal logo for sidebar
    icon_image="assets/favicon.ico", # compact square icon when sidebar is closed
    size="large",                    # "small" (20px), "medium" (24px), or "large" (32px)
    link="https://cv.borregs.qzz.io/",
)
st.sidebar.caption("Built by Borregs • v1.0")
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        padding: 1rem 1.25rem;
        border-radius: 12px;
        color: #f8fafc;
    }
    div[data-testid="stMetric"] label { color: #94a3b8 !important; font-weight: 600; }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] { color: #38bdf8 !important; }
</style>
""", unsafe_allow_html=True)

CSV_PATH = "./food-inspections.csv"  # update filename if different


# --- 1. Data Loading, PyJanitor Cleanup, Winsorizer & StandardScaler ---
@st.cache_data(show_spinner="Loading & cleaning Food Inspections data...")
def load_and_clean(path: str, sample_rows: int | None) -> tuple[pd.DataFrame, pd.DataFrame, float, list[str]]:
    raw = pd.read_csv(path, nrows=sample_rows, low_memory=False)
    raw_named = raw.pipe(clean_names, remove_special=True)

    # Keep a lightweight raw snapshot before remove_empty() for the Missingno audit tab
    raw_audit_sample = raw_named.head(1000).copy()
    cols_before = set(raw_named.columns)

    df = raw_named.pipe(remove_empty)
    dropped_empty_cols = sorted(cols_before - set(df.columns))

    df = df.pipe(coalesce_cols, "aka_name", "dba_name", "business_name")

    # Parse dates safely
    df["inspection_date"] = pd.to_datetime(df["inspection_date"], errors="coerce")
    df = df.dropna(subset=["inspection_date"]).copy()
    df["solo_fecha"] = df["inspection_date"].dt.date

    # Normalize text & identifiers (fix float ZIPs like 60613.0 -> '60613')
    df["facility_clean"] = df["facility_type"].fillna("Unspecified").astype(str).str.strip().str.title()
    df["risk_clean"] = df["risk"].fillna("Unspecified").astype(str).str.strip()
    df["city_clean"] = df["city"].fillna("Unspecified").astype(str).str.strip().str.upper()
    df["address_clean"] = df["address"].fillna("").astype(str).str.strip().str.upper()
    df["zip_clean"] = (
        pd.to_numeric(df["zip"], errors="coerce")
        .round()
        .astype("Int64")
        .astype("string")
        .str.zfill(5)
        .fillna("00000")
    )
    df["license_num"] = pd.to_numeric(df["license"], errors="coerce")
    df["license_str"] = df["license_num"].round().astype("Int64").astype("string").fillna("NONE")

    # Feature engineering: count pipe-separated violations per inspection
    has_viol = df["violations"].notna() & (df["violations"].astype(str).str.strip() != "")
    df["violation_count"] = np.where(has_viol, df["violations"].astype(str).str.count(r"\|") + 1, 0).astype(float)
    df["is_fail"] = (df["results"].astype(str).str.strip() == "Fail").astype(int)

    # Winsorizer (Feature-engine) on violation_count using Gaussian 3σ cap
    df["violation_winsor"] = df["violation_count"].copy()
    if df["violation_winsor"].nunique() > 1:
        winsor = Winsorizer(
            capping_method="gaussian",
            tail="right",
            fold=3,
            variables=["violation_winsor"],
            missing_values="ignore",
        )
        df["violation_winsor"] = winsor.fit_transform(df[["violation_winsor"]])["violation_winsor"]
        cap_val = float(winsor.right_tail_caps_["violation_winsor"])
    else:
        cap_val = float(df["violation_winsor"].max())

    # StandardScaler (escaleno) on violation_count for Z-score outlier flagging
    escaleno = StandardScaler()
    df["viol_zscore"] = escaleno.fit_transform(df[["violation_count"]])

    return df, raw_audit_sample, cap_val, dropped_empty_cols


# --- 2. Great Expectations Validation Suite (GX 1.x Ephemeral Context) ---
@st.cache_data(show_spinner="Running Great Expectations quality suite...")
def run_gx_checks(df: pd.DataFrame) -> pd.DataFrame:
    # Convert extension dtypes to plain numpy/object for smooth GX compatibility
    gx_df = pd.DataFrame({
        "inspection_id": df["inspection_id"].values,
        "dba_name": df["dba_name"].astype(object).values,
        "license_num": df["license_num"].astype(float).values,
        "zip_clean": df["zip_clean"].astype(object).values,
        "latitude": df["latitude"].astype(float).values,
        "longitude": df["longitude"].astype(float).values,
        "results": df["results"].astype(object).values,
    })

    context = gx.get_context(mode="ephemeral")
    ds = context.data_sources.add_pandas(name="food_pandas")
    asset = ds.add_dataframe_asset(name="food_asset")
    batch_def = asset.add_batch_definition_whole_dataframe("food_batch")
    batch = batch_def.get_batch(batch_parameters={"dataframe": gx_df})

    suite = gx.ExpectationSuite(name="food_inspections_quality_suite")
    expectations = [
        gx.expectations.ExpectColumnValuesToBeUnique(column="inspection_id"),
        gx.expectations.ExpectColumnValuesToNotBeNull(column="dba_name"),
        gx.expectations.ExpectColumnValuesToBeBetween(column="license_num", min_value=1, max_value=9999998, mostly=0.99),
        gx.expectations.ExpectColumnValuesToMatchRegex(column="zip_clean", regex=r"^60\d{3}$", mostly=0.99),
        gx.expectations.ExpectColumnValuesToBeBetween(column="latitude", min_value=41.60, max_value=42.10, mostly=0.99),
        gx.expectations.ExpectColumnValuesToBeBetween(column="longitude", min_value=-88.00, max_value=-87.50, mostly=0.99),
    ]
    for exp in expectations:
        suite.add_expectation(exp)

    res = batch.validate(suite)
    rows = []
    for r in res.results:
        cfg = r.expectation_config
        rows.append({
            "Rule": cfg.type,
            "Column": cfg.kwargs.get("column", "-"),
            "Status": "✅ Pass" if r.success else "❌ Fail",
            "Unexpected %": round(r.result.get("unexpected_percent", 0.0) or 0.0, 3),
        })
    return pd.DataFrame(rows)


# --- 3. Scikit-Learn Pipeline (Question 1: Drivers of Inspection Failures) ---
@st.cache_data(show_spinner="Fitting scikit-learn failure driver model...")
def fit_fail_drivers(df: pd.DataFrame) -> pd.DataFrame:
    # Restrict to substantive inspection outcomes (exclude Out of Business / No Entry / Not Ready)
    valid_outcomes = {"Pass", "Pass w/ Conditions", "Fail"}
    sub = df[df["results"].isin(valid_outcomes)].copy()

    cat_cols = ["risk_clean", "inspection_type", "facility_clean"]
    num_cols = ["violation_winsor"]
    model_df = sub[cat_cols + num_cols + ["is_fail"]].copy()

    if model_df["is_fail"].nunique() < 2 or len(model_df) < 40:
        return pd.DataFrame()

    pre = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Unspecified")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01)),
        ]), cat_cols),
    ])

    pipe = Pipeline([
        ("prep", pre),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
    ])
    pipe.fit(model_df[cat_cols + num_cols], model_df["is_fail"])

    feat_names = pipe.named_steps["prep"].get_feature_names_out()
    coefs = pipe.named_steps["clf"].coef_[0]
    out = pd.DataFrame({"Feature": feat_names, "Log-Odds Impact": coefs})
    out["Feature"] = out["Feature"].str.replace(r"^(num|cat)__", "", regex=True)
    return out.reindex(out["Log-Odds Impact"].abs().sort_values(ascending=False).index).head(12)


# --- 4. Splink Probabilistic Entity Resolution on DuckDB (Question 2) ---
@st.cache_data(show_spinner="Running Splink (DuckDB) establishment deduplication...")
def run_splink_entities(df: pd.DataFrame, prob_threshold: float) -> pd.DataFrame:
    # Deduplicate to distinct (dba_name, aka_name, address, zip) listings to find messy aliases
    entities = (
        df[["inspection_id", "dba_name", "aka_name", "address_clean", "zip_clean", "license_str"]]
        .drop_duplicates(subset=["dba_name", "aka_name", "address_clean", "zip_clean"])
        .head(6000)
        .copy()
    )
    entities["dba_name"] = entities["dba_name"].astype(str)
    entities["aka_name"] = entities["aka_name"].fillna("").astype(str)
    entities["address_clean"] = entities["address_clean"].astype(str)
    entities["zip_clean"] = entities["zip_clean"].astype(str)
    entities["license_str"] = entities["license_str"].astype(str)
    entities = entities.rename(columns={"inspection_id": "unique_id"})

    db_api = DuckDBAPI()
    settings = SettingsCreator(
        link_type="dedupe_only",
        blocking_rules_to_generate_predictions=[
            block_on("zip_clean", "address_clean"),
            block_on("license_str"),
        ],
        comparisons=[
            cl.JaroWinklerAtThresholds("dba_name", [0.92, 0.80]),
            cl.JaroWinklerAtThresholds("aka_name", [0.90, 0.75]),
            cl.JaroWinklerAtThresholds("address_clean", [0.92]),
            cl.ExactMatch("zip_clean"),
        ],
    )

    linker = Linker(entities, settings, db_api=db_api)
    linker.training.estimate_u_using_random_sampling(max_pairs=2e5)
    try:
        linker.training.estimate_parameters_using_expectation_maximisation(block_on("zip_clean", "address_clean"))
    except Exception:
        pass

    preds = linker.inference.predict(threshold_match_probability=prob_threshold)
    return preds.as_pandas_dataframe(limit=250)


# --- Sidebar Controls ---
st.sidebar.header("Pipeline Controls")
sample_choice = st.sidebar.select_slider(
    "Rows to Load (out of 196,825)",
    options=[5000, 15000, 50000, 100000, "All"],
    value=15000,
)
sample_rows = None if sample_choice == "All" else int(sample_choice)

df_base, raw_audit_sample, winsor_cap, dropped_cols = load_and_clean(CSV_PATH, sample_rows)

selected_risks = st.sidebar.multiselect(
    "Risk Tier",
    options=sorted(df_base["risk_clean"].unique().tolist()),
    default=sorted(df_base["risk_clean"].unique().tolist()),
)
top_facilities = df_base["facility_clean"].value_counts().head(8).index.tolist()
selected_facilities = st.sidebar.multiselect(
    "Facility Type (Top 8 default)",
    options=df_base["facility_clean"].value_counts().head(25).index.tolist(),
    default=top_facilities,
)
z_thresh = st.sidebar.slider("Violation Count Z-Score Threshold", 0.5, 5.0, 2.0, 0.25)
splink_thresh = st.sidebar.slider("Splink Match Probability Threshold", 0.50, 0.99, 0.85, 0.05)

df_filtered = df_base[
    df_base["risk_clean"].isin(selected_risks) & df_base["facility_clean"].isin(selected_facilities)
].copy()
df_filtered["is_outlier"] = df_filtered["viol_zscore"] >= z_thresh
st.sidebar.write("---")


langToggle = st.sidebar.toggle( args=list(languages.keys()),key="selected_language",label="Select Language ", value=False, on_change="ignore")
st.sidebar.markdown(f"Selected Language: {langToggle}")
st.markdown(f"""Country Code: {st.query_params["lang"]}""")
#wif FB
#WITH SIDEBAR 4

st.space("stretch")
st.sidebar.caption("We value your feedback!")

star_mapping = ["one", "two", "three", "four", "five"]
sselected = st.sidebar.feedback("stars")
if sselected is not None:
    st.sidebar.markdown(f"You selected {star_mapping[sselected]} star(s).")

sentiment_mapping = [":material/thumb_down:", ":material/thumb_up:"]
selected = st.sidebar.feedback("thumbs")
if selected is not None:
    st.sidebar.markdown(f"You selected: {sentiment_mapping[selected]} \n")    



# --- RecordLinkage Blocking on ['solo_fecha', 'zip_clean'] (avoids O'Hare quadratic blowup) ---
rl_slice = df_filtered.head(4000).reset_index(drop=True)
indexador_fechas = recordlinkage.Index()
indexador_fechas.block(["solo_fecha", "zip_clean"])
candidatos_fechas = indexador_fechas.index(rl_slice)

cubero = recordlinkage.Compare()
cubero.string("dba_name", "dba_name", method="jarowinkler", threshold=0.85, label="same_dba")
cubero.exact("address_clean", "address_clean", label="same_address")
cubero.exact("results", "results", label="same_result")
features = cubero.compute(candidatos_fechas, rl_slice)
strong_matches = features[features.sum(axis=1) >= 2]


# --- Header & KPI Cards ---

#st.write("---")
with st.container(horizontal=True, vertical_alignment="top") :   
    st.title("🍽️ Chicago Food Inspections Cleanup, Quality & Entity Explorer")

    #st.space("stretch")
    st.image("./assets/rest.jpg", width="content")
st.caption("Powered by PyJanitor • Winsorizer • StandardScaler • scikit-learn • Great Expectations • Missingno • RecordLinkage • Splink (DuckDB)")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Clean Inspections", f"{len(df_filtered):,}", f"{len(dropped_cols)} empty cols auto-dropped")
k2.metric(
    "Avg Violations (Winsorized)",
    f"{df_filtered['violation_winsor'].mean():.2f}",
    f"3σ cap: {winsor_cap:.1f} (raw max {df_filtered['violation_count'].max():.0f})",
)
k3.metric(
    "Inspection Fail Rate",
    f"{df_filtered['is_fail'].mean() * 100:.1f}%",
    f"{df_filtered['is_outlier'].sum():,} violation outliers ≥ {z_thresh}σ",
)
k4.metric("Same-Day+ZIP Linked Pairs", f"{len(strong_matches):,}", f"From {len(candidatos_fechas):,} candidate pairs")

st.divider()

# --- Tabs for Visual Exploration ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Trends, Map & Fail Drivers",
    "🔍 Missingno & Great Expectations",
    "🔗 RecordLinkage Inspector",
    "🦆 Splink (DuckDB) Entity Aliases",
])

with tab1:
    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader("Daily Inspection Volume (Grouped by `solo_fecha`)")
        daily = (
            df_filtered.groupby("solo_fecha", as_index=False)
            .agg(inspections=("inspection_id", "count"), fails=("is_fail", "sum"))
            .set_index("solo_fecha")
        )
        st.area_chart(daily[["inspections", "fails"]], color=["#38bdf8", "#f43f5e"], height=300)

    with col_right:
        st.subheader("Inspection Outcomes Breakdown")
        outcome_counts = df_filtered["results"].value_counts().sort_values(ascending=True)
        st.bar_chart(outcome_counts, horizontal=True, color="#10b981", height=300)

    c_model, c_map = st.columns([3, 2])
    with c_model:
        st.subheader("What Drives Inspection Failures? (`scikit-learn` Pipeline)")
        drivers = fit_fail_drivers(df_filtered)
        if not drivers.empty:
            st.bar_chart(drivers.set_index("Feature")["Log-Odds Impact"], horizontal=True, color="#f59e0b", height=340)
        else:
            st.info("Broaden sidebar filters so both Pass and Fail outcomes appear.")

    with c_map:
        st.subheader("Failed Inspections Map (Sample up to 2,000 pts)")
        fail_pts = df_filtered[df_filtered["is_fail"] == 1][["latitude", "longitude"]].dropna().head(2000)
        if not fail_pts.empty:
            st.map(fail_pts, color="#f43f5e", size=18, height=340)
        else:
            st.info("No failed inspections with coordinates in current filter.")

with tab2:
    st.subheader("Great Expectations Data Quality Scorecard")
    st.caption("Catches placeholder `License #` (0 or 9999999), non-Chicago ZIPs (like `10014`), and out-of-bounds GPS coordinates.")
    gx_report = run_gx_checks(df_filtered)
    st.dataframe(gx_report, use_container_width=True, hide_index=True)

    st.subheader("Raw Missing Value Matrix (`missingno` BEFORE `remove_empty()`)")
    st.write(f"`remove_empty()` automatically stripped **{len(dropped_cols)}** 100%-empty columns: `{', '.join(dropped_cols)}`")
    fig, ax = plt.subplots(figsize=(12, 4.0))
    fig.patch.set_facecolor("#0f172a")
    msng.matrix(raw_audit_sample, ax=ax, sparkline=False, color=(0.22, 0.74, 0.97))
    ax.tick_params(colors="#e2e8f0", labelsize=8)
    st.pyplot(fig)

with tab3:
    st.subheader("Same-Day + Same-ZIP Candidate Pairs (`indexador_fechas` + `cubero`)")
    st.write(
        f"Blocking on `['solo_fecha', 'zip_clean']` across the first {len(rl_slice):,} filtered rows produced "
        f"**{len(candidatos_fechas):,}** candidate pairs and **{len(strong_matches):,}** multi-attribute matches:"
    )
    if not strong_matches.empty:
        idx_1 = strong_matches.index.get_level_values(0)
        idx_2 = strong_matches.index.get_level_values(1)
        linked_view = pd.DataFrame({
            "Date": rl_slice.loc[idx_1, "solo_fecha"].values,
            "ZIP": rl_slice.loc[idx_1, "zip_clean"].values,
            "DBA A": rl_slice.loc[idx_1, "dba_name"].values,
            "DBA B": rl_slice.loc[idx_2, "dba_name"].values,
            "Address A": rl_slice.loc[idx_1, "address_clean"].values,
            "Result A": rl_slice.loc[idx_1, "results"].values,
            "Violations A": rl_slice.loc[idx_1, "violation_count"].values,
            "Match Score": strong_matches.sum(axis=1).values,
        })
        st.dataframe(linked_view.head(200), use_container_width=True, hide_index=True)
    else:
        st.info("No multi-attribute matches found in this slice. Try increasing the row sample size.")

with tab4:
    st.subheader("Unsupervised Entity Resolution (`splink` + DuckDB)")
    st.write(
        "Resolves fuzzy `DBA Name` / `AKA Name` aliases sharing an address, ZIP, or license (e.g., O'Hare terminal variants like `CHILI'S T-I` vs `CHILI'S (T1-B14)`)."
    )
    if st.button("Run Splink Entity Resolution", type="primary"):
        splink_df = run_splink_entities(df_filtered, splink_thresh)
        if not splink_df.empty:
            cols_to_show = [
                "match_probability", "dba_name_l", "dba_name_r",
                "aka_name_l", "aka_name_r", "address_clean_l", "zip_clean_l",
            ]
            st.dataframe(
                splink_df[[c for c in cols_to_show if c in splink_df.columns]].sort_values(
                    "match_probability", ascending=False
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No probable alias pairs exceeded the threshold—try lowering the Splink slider.")

