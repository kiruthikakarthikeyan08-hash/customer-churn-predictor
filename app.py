import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

# ---------- Config ----------
BASE = Path(__file__).parent
MODEL_PATH = BASE / "artifacts" / "churn_pipeline.joblib"
METADATA_PATH = BASE / "artifacts" / "model_metadata.json"
SAMPLE_PATH = BASE / "data" / "sample_customers.csv"

NUM_COLS = ["Age", "Tenure", "Usage Frequency", "Support Calls",
            "Payment Delay", "Total Spend", "Last Interaction"]
CAT_COLS = ["Gender", "Subscription Type", "Contract Length"]
FEATURES = NUM_COLS + CAT_COLS
TIER_COLORS = {"Low": "#2a9d8f", "Medium": "#e9a23b", "High": "#d1495b"}

st.set_page_config(page_title="Retention Insights", page_icon=":material/shield_person:",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
    html, body, [class*="css"], .stMarkdown, button, input { font-family: 'IBM Plex Sans', sans-serif; }
    .block-container { padding-top: 2rem; max-width: 1280px; }
    h1 { font-weight: 600; letter-spacing: -0.02em; }
    [data-testid="stMetric"] { background: rgba(120,130,150,.08); border: 1px solid rgba(120,130,150,.25);
        border-radius: 10px; padding: 14px 18px; }
    [data-testid="stMetricLabel"] p { font-size: .85rem; opacity: .75; }
    .tier { display:inline-block; padding:4px 14px; border-radius:999px; color:#fff; font-weight:600; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- Helpers ----------
@st.cache_resource
def load_model(path):
    return joblib.load(path)


@st.cache_data
def load_metadata(path):
    return json.loads(Path(path).read_text())


def tier(p, low, high):
    return "High" if p >= high else "Medium" if p >= low else "Low"


def prepare(df, notify=False):
    """Check columns, coerce numbers, fill blanks. Returns model-ready frame."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}. Required: {', '.join(FEATURES)}.")
        st.stop()
    X = df[FEATURES].copy()
    filled = 0
    for c in NUM_COLS:
        X[c] = pd.to_numeric(X[c], errors="coerce")
        n = int(X[c].isna().sum())
        if n:
            X[c] = X[c].fillna(X[c].median() if X[c].notna().any() else 0)
            filled += n
    if filled and notify:
        st.info(f"{filled} blank or invalid numeric values were filled with the column median.")
    return X


def score(df, pipeline, low, high):
    out = df.copy()
    out["Churn probability"] = pipeline.predict_proba(prepare(df, notify=True))[:, 1]
    out["Risk tier"] = out["Churn probability"].apply(lambda p: tier(p, low, high))
    return out


def explain(row, pipeline, ref):
    """What-if drivers: how much the probability falls when each feature is set to a typical value."""
    base = pipeline.predict_proba(row)[0, 1]
    deltas = {}
    for f in FEATURES:
        alt_row = row.copy()
        alt_row[f] = ref["numeric"][f]["median"] if f in NUM_COLS else ref["categorical_mode"][f]
        deltas[f] = base - pipeline.predict_proba(alt_row)[0, 1]
    return pd.Series(deltas).sort_values(key=abs, ascending=False)


def driver_chart(deltas):
    d = deltas.head(5).rename_axis("Feature").reset_index(name="Effect")
    d["Direction"] = d["Effect"].apply(lambda v: "Raises risk" if v > 0 else "Lowers risk")
    return alt.Chart(d).mark_bar().encode(
        y=alt.Y("Feature:N", sort=None, title=None),
        x=alt.X("Effect:Q", title="Change in churn probability", axis=alt.Axis(format="%")),
        color=alt.Color("Direction:N", legend=None,
                        scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=["#d1495b", "#2a9d8f"])),
        tooltip=["Feature", alt.Tooltip("Effect:Q", format=".1%")],
    ).properties(height=200)


def drift_table(X, ref):
    rows = []
    for c in NUM_COLS:
        r = ref["numeric"][c]
        shift = (X[c].mean() - r["mean"]) / (r["std"] or 1)
        rows.append({"Feature": c, "Training mean": round(r["mean"], 2),
                     "Uploaded mean": round(float(X[c].mean()), 2), "Shift (std)": round(float(shift), 2),
                     "Status": "Check" if abs(shift) > 0.5 else "OK"})
    return pd.DataFrame(rows)


# ---------- Load model ----------
if not MODEL_PATH.exists():
    st.error("Model not found. Run `python src/step6_robust_model.py` first.")
    st.stop()

pipeline = load_model(MODEL_PATH)
meta = load_metadata(METADATA_PATH) if METADATA_PATH.exists() else {}
ref = meta.get("reference")

# ---------- Sidebar ----------
def snap(v):
    return min(1.0, max(0.0, round(v / 0.05) * 0.05))

default_high = snap(meta.get("threshold", 0.65))
default_low = snap(default_high / 2)
with st.sidebar:
    st.header("Risk settings")
    low, high = st.slider("Tier cut-offs", 0.0, 1.0, (default_low, max(default_high, default_low + 0.05)), 0.05,
                          help="Below the first value is Low, above the second is High. "
                               "The default High cut-off is the best-F1 threshold found in training.")
    st.caption("Raise the High cut-off to flag fewer customers for outreach.")
    st.divider()
    st.caption(meta.get("model", "Churn model"))

st.title("Customer retention insights")
st.caption("Upload your customer list to see who is likely to leave and why, or check one customer.")

batch_tab, single_tab, model_tab = st.tabs(
    [":material/upload_file: Customer list", ":material/person: Single customer", ":material/analytics: Model"])

# ---------- Batch tab ----------
with batch_tab:
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    uploaded = left.file_uploader("Customer CSV", type="csv",
                                  help="Needs: " + ", ".join(FEATURES) + ". CustomerID is optional.")
    use_sample = right.button("Use sample data", use_container_width=True, disabled=not SAMPLE_PATH.exists())
    if use_sample:
        st.session_state["batch_df"] = pd.read_csv(SAMPLE_PATH)
    if uploaded is not None:
        st.session_state["batch_df"] = pd.read_csv(uploaded)

    if "batch_df" not in st.session_state:
        st.info("Upload a CSV or load the sample data to see predictions for all customers.")
    else:
        raw = st.session_state["batch_df"]
        result = score(raw, pipeline, low, high)
        counts = result["Risk tier"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Customers scored", f"{len(result):,}")
        k2.metric("High risk", f"{counts['High']:,}", f"{counts['High'] / len(result):.0%} of total", delta_color="off")
        k3.metric("Medium risk", f"{counts['Medium']:,}")
        k4.metric("Average churn probability", f"{result['Churn probability'].mean():.1%}")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Customers by risk tier")
            tier_df = counts.rename_axis("Tier").reset_index(name="Customers")
            st.altair_chart(
                alt.Chart(tier_df).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                    x=alt.X("Tier:N", sort=["Low", "Medium", "High"], axis=alt.Axis(labelAngle=0, title=None)),
                    y=alt.Y("Customers:Q", axis=alt.Axis(tickMinStep=1)),
                    color=alt.Color("Tier:N", legend=None,
                                    scale=alt.Scale(domain=list(TIER_COLORS), range=list(TIER_COLORS.values()))),
                    tooltip=["Tier", "Customers"]).properties(height=280),
                use_container_width=True)
        with c2:
            st.subheader("Probability spread")
            st.altair_chart(
                alt.Chart(result).mark_bar(color="#5b8def").encode(
                    x=alt.X("Churn probability:Q", bin=alt.Bin(maxbins=20), axis=alt.Axis(format="%")),
                    y=alt.Y("count():Q", title="Customers", axis=alt.Axis(tickMinStep=1))).properties(height=280),
                use_container_width=True)

        st.subheader("Customers ranked by risk")
        tiers = st.multiselect("Show tiers", ["High", "Medium", "Low"], default=["High", "Medium"])
        view = result[result["Risk tier"].isin(tiers)].sort_values("Churn probability", ascending=False)
        st.dataframe(view, use_container_width=True, hide_index=True,
                     column_config={"Churn probability": st.column_config.ProgressColumn(
                         "Churn probability", min_value=0.0, max_value=1.0, format="percent")})
        st.download_button("Download all predictions (CSV)", result.to_csv(index=False).encode(),
                           "churn_predictions.csv", "text/csv", type="primary", icon=":material/download:")

        if ref:
            st.subheader("Why is a customer at risk?")
            top = result.sort_values("Churn probability", ascending=False).head(15)
            label = (lambda i: f"{result.loc[i, 'CustomerID']}  ({result.loc[i, 'Churn probability']:.0%})"
                     if "CustomerID" in result.columns else f"Row {i}  ({result.loc[i, 'Churn probability']:.0%})")
            pick = st.selectbox("Pick a high-risk customer", top.index, format_func=label)
            st.altair_chart(driver_chart(explain(prepare(raw).loc[[pick]], pipeline, ref)),
                            use_container_width=True)
            st.caption("Each bar shows how much the churn probability would change if that value were typical.")

            with st.expander("Data drift check: does this file look like the training data?"):
                dt = drift_table(prepare(raw), ref)
                st.dataframe(dt, hide_index=True, use_container_width=True)
                if (dt["Status"] == "Check").any():
                    st.warning("Some averages differ a lot from the training data. Treat these predictions with care.")
                else:
                    st.success("Averages are close to the training data.")

# ---------- Single customer tab ----------
with single_tab:
    form_col, result_col = st.columns([3, 2], gap="large")
    with form_col:
        with st.form("single"):
            a, b = st.columns(2)
            age = a.slider("Age", 18, 80, 36)
            tenure = b.slider("Tenure (months)", 0, 60, 24)
            usage = a.slider("Usage frequency (per month)", 0, 30, 15)
            delay = b.slider("Payment delay (days)", 0, 30, 10)
            calls = a.slider("Support calls", 0, 10, 2)
            last = b.slider("Days since last interaction", 0, 30, 10)
            spend = a.number_input("Total spend ($)", 0.0, 10000.0, 650.0, 10.0)
            gender = b.segmented_control("Gender", ["Female", "Male"], default="Female")
            sub = a.segmented_control("Subscription type", ["Basic", "Standard", "Premium"], default="Standard")
            contract = b.segmented_control("Contract length", ["Monthly", "Quarterly", "Annual"], default="Quarterly")
            go = st.form_submit_button("Predict churn risk", type="primary", use_container_width=True)

    with result_col:
        if go:
            row = pd.DataFrame([{"Age": age, "Gender": gender, "Tenure": tenure, "Usage Frequency": usage,
                                 "Support Calls": calls, "Payment Delay": delay, "Subscription Type": sub,
                                 "Contract Length": contract, "Total Spend": spend, "Last Interaction": last}])
            p = float(pipeline.predict_proba(row)[0, 1])
            t = tier(p, low, high)
            st.metric("Churn probability", f"{p:.1%}")
            st.markdown(f'<span class="tier" style="background:{TIER_COLORS[t]}">{t} risk</span>',
                        unsafe_allow_html=True)
            st.progress(min(max(p, 0.0), 1.0))
            st.caption({"High": "Likely to leave. Plan a retention call or offer.",
                        "Medium": "Worth watching. Check in before the next renewal.",
                        "Low": "Looks stable. No action needed."}[t])
            if ref:
                st.markdown("**Main drivers**")
                st.altair_chart(driver_chart(explain(row, pipeline, ref)), use_container_width=True)
        else:
            st.info("Set the customer details and select Predict churn risk.")

# ---------- Model tab ----------
with model_tab:
    st.subheader("How well does the model work?")
    ft = meta.get("final_test")
    if ft:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("ROC-AUC", f"{ft['roc_auc']:.2f}")
        m2.metric("PR-AUC", f"{ft['pr_auc']:.2f}")
        m3.metric("Precision", f"{ft['precision']:.0%}", help="Of customers flagged, how many really churn.")
        m4.metric("Recall", f"{ft['recall']:.0%}", help="Of customers who churn, how many are caught.")
        st.caption(f"Scores come from a held-out 15% test split of {meta.get('rows_used', 0):,} customers. "
                   f"5-fold ROC-AUC: {meta.get('cv_roc_auc_mean', 0):.2f} ± {meta.get('cv_roc_auc_std', 0):.2f}.")
        ds = meta.get("drift_stress_test")
        if ds:
            st.markdown(
                f"**Stress test:** trained on one file and tested on the other, ROC-AUC moved from "
                f"{ds['same_file_holdout']['roc_auc']:.2f} to {ds['other_file']['roc_auc']:.2f}. "
                f"This is why the final model is trained on both files and the drift check exists.")
        imgs = [BASE / "artifacts" / n for n in ("feature_importance.png", "pr_curve.png", "calibration.png")]
        cols = st.columns(3)
        for col, img in zip(cols, imgs):
            if img.exists():
                col.image(str(img), use_container_width=True)
    else:
        st.caption("Run `python src/step6_robust_model.py` to generate metrics and plots.")

    st.subheader("CSV format")
    st.dataframe(pd.DataFrame({"Column": FEATURES, "Type": ["number"] * len(NUM_COLS) + ["text"] * len(CAT_COLS)}),
                 hide_index=True, use_container_width=True)