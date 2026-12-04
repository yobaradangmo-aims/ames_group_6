"""AmesLens: house value intelligence for city halls.

Streamlit app built on the Group 6 boosting project (AIMS Senegal, Machine Learning Skills).
Run locally with:  streamlit run app.py
"""

import io
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ameslens_core as core

st.set_page_config(page_title="AmesLens", page_icon=":material/location_city:", layout="wide")

REF_PATH = os.path.join("data", "AmesHousing.csv")
ADDED_PATH = os.path.join("data", "added_sales.csv")

# ----------------------------------------------------------------------------- style
INK, CLAY, SAND, SAGE, AMBER, MIST = "#16233A", "#C4553B", "#FBF8F3", "#4F8A5B", "#D9922E", "#7A8699"

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=Inter:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea, button {{ font-family: 'Inter', sans-serif; }}
h1, h2, h3, h4, .al-hero-title, .al-num {{ font-family: 'Fraunces', serif !important; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 1.6rem; max-width: 1250px; }}
[data-testid="stSidebar"] {{ background: {INK}; }}
[data-testid="stSidebar"] * {{ color: #EEF1F6 !important; }}
[data-testid="stSidebar"] .stRadio label p {{ font-size: 0.98rem; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.15); }}
.al-brand {{ font-family: 'Fraunces', serif; font-size: 1.9rem; font-weight: 700; line-height: 1; }}
.al-brand span {{ color: {CLAY} !important; }}
.al-tag {{ font-size: 0.82rem; opacity: 0.75; margin-top: 4px; }}
.al-side-box {{ background: rgba(255,255,255,0.07); border-radius: 12px; padding: 12px 14px; font-size: 0.85rem; line-height: 1.55; }}
.al-hero {{ background: linear-gradient(120deg, {INK} 0%, #24385A 60%, {CLAY} 160%); color: white; border-radius: 22px;
           padding: 30px 34px; margin-bottom: 1.4rem; position: relative; overflow: hidden; }}
.al-hero:after {{ content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px; border-radius: 50%;
                 background: radial-gradient(circle, rgba(196,85,59,0.55), rgba(196,85,59,0)); }}
.al-hero-title {{ font-size: 2.2rem; font-weight: 700; margin: 0; color: white; }}
.al-hero p {{ margin: 6px 0 0; opacity: 0.88; max-width: 52rem; font-size: 1.02rem; }}
.al-kicker {{ text-transform: uppercase; letter-spacing: 0.14em; font-size: 0.72rem; opacity: 0.7; margin-bottom: 6px; }}
.al-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: 0.4rem 0 1.2rem; }}
.al-card {{ background: white; border: 1px solid #ECE6DB; border-radius: 16px; padding: 16px 18px; box-shadow: 0 1px 2px rgba(22,35,58,0.04); }}
.al-label {{ font-size: 0.78rem; color: {MIST}; text-transform: uppercase; letter-spacing: 0.06em; }}
.al-num {{ font-size: 1.9rem; font-weight: 700; color: {INK}; margin: 2px 0; font-variant-numeric: tabular-nums; }}
.al-note {{ font-size: 0.82rem; color: {MIST}; }}
.al-step {{ background: white; border: 1px solid #ECE6DB; border-radius: 16px; padding: 16px 18px; height: 100%; }}
.al-step b {{ font-family: 'Fraunces', serif; font-size: 1.05rem; color: {INK}; }}
.al-step .al-n {{ display: inline-block; width: 28px; height: 28px; border-radius: 50%; background: {CLAY}; color: white;
                 text-align: center; line-height: 28px; font-weight: 600; margin-bottom: 8px; }}
.al-pill {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }}
.al-ok {{ background: #E5F1E7; color: {SAGE}; }}
.al-check {{ background: #FBEBD3; color: #9A5B0E; }}
.al-callout {{ border-left: 4px solid {CLAY}; background: #FFF6F1; padding: 12px 16px; border-radius: 0 12px 12px 0; margin: 0.6rem 0 1rem; }}
.al-callout.green {{ border-color: {SAGE}; background: #F1F8F2; }}
.al-callout.amber {{ border-color: {AMBER}; background: #FFF8EC; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 999px; font-weight: 600; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
</style>
""", unsafe_allow_html=True)


def hero(kicker, title, text):
    st.markdown(f'<div class="al-hero"><div class="al-kicker">{kicker}</div>'
                f'<div class="al-hero-title">{title}</div><p>{text}</p></div>', unsafe_allow_html=True)


def cards(items):
    html = "".join(f'<div class="al-card"><div class="al-label">{a}</div><div class="al-num">{b}</div>'
                   f'<div class="al-note">{c}</div></div>' for a, b, c in items)
    st.markdown(f'<div class="al-cards">{html}</div>', unsafe_allow_html=True)


def callout(text, kind=""):
    st.markdown(f'<div class="al-callout {kind}">{text}</div>', unsafe_allow_html=True)


def usd(v):
    return "—" if pd.isna(v) else f"${v:,.0f}"


def money(df, cols):
    df = df.copy()
    for c in cols:
        if c in df:
            df[c] = df[c].map(usd)
    return df


def fmtv(v):
    if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer():
        return f"{int(v):,}"
    return str(v)


def theme_chart(ch):
    return (ch.configure_view(strokeWidth=0)
              .configure_axis(labelLimit=220, labelFont="Inter", titleFont="Inter", labelColor=MIST, titleColor=MIST, gridColor="#EEE9E0")
              .configure_legend(labelFont="Inter", titleFont="Inter"))


# ----------------------------------------------------------------------------- data and model
@st.cache_data(show_spinner=False)
def load_reference():
    return core.reference_data(REF_PATH)


@st.cache_data(show_spinner=False)
def load_added():
    if os.path.exists(ADDED_PATH):
        return pd.read_csv(ADDED_PATH)
    return None


@st.cache_resource(show_spinner="Training the boosting model on the Ames data...")
def base_bundle():
    raw = load_reference()
    pre = core.Preprocessor().fit(raw)
    added = load_added()
    extra = pre.transform(added)[0] if added is not None else None
    bundle = core.build(raw, extra)
    bundle["rmse"], bundle["n_train"] = core.holdout_error(raw, extra)
    bundle["version"] = "Base model" if extra is None else f"Base model + {len(extra)} added sales"
    return bundle


ss = st.session_state
for k, v in {"raw_new": None, "bundle": None, "added_rows": None}.items():
    ss.setdefault(k, v)
bundle = ss.bundle or base_bundle()


def clean_batch():
    if ss.raw_new is None or not len(ss.raw_new):
        return None, None
    return bundle["pre"].transform(ss.raw_new)


def house_ids(raw):
    r = core.normalise_columns(raw)
    if "PID" in r:
        return r["PID"].astype(str).values
    return [f"House {i + 1}" for i in range(len(r))]


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="al-brand">Ames<span>Lens</span></div>'
                '<div class="al-tag">House value intelligence for city halls</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("Navigation", ["User guide", "1. Add data", "2. Data cleaning", "3. Predictions",
                                   "4. Decision dashboard", "5. Update the model"], label_visibility="collapsed")
    st.markdown("---")
    n_new = 0 if ss.raw_new is None else len(ss.raw_new)
    st.markdown(f'<div class="al-side-box"><b>Current batch</b><br>{n_new:,} houses loaded<br><br>'
                f'<b>Model</b><br>{bundle["version"]}<br>Trained on {bundle["n_train"]:,} sales<br>'
                f'Typical error {usd(bundle["rmse"])}</div>', unsafe_allow_html=True)
    st.caption("Group 6, AIMS Senegal. Boosting project, Machine Learning Skills, Prof. Olushina Olawale Awe.")

pre = bundle["pre"]

# ----------------------------------------------------------------------------- user guide
if page == "User guide":
    hero("User guide", "Value houses with evidence, not guesswork",
         "AmesLens helps a city hall or a tax office check property values. You add houses, the app cleans the data, "
         "predicts a fair market value with a boosting model, explains each value and flags the cases that need a human check.")
    cols = st.columns(5)
    steps = [("Add data", "Upload a CSV or Excel file, or type one house in a form."),
             ("Check the cleaning", "See every correction the app made to your data."),
             ("Get predictions", "A value for each house, with a reliability flag and an explanation."),
             ("Decide", "Neighbourhood view, sales to review and fairness check."),
             ("Update the model", "Add new recorded sales so the model stays current.")]
    for i, (c, (t, d)) in enumerate(zip(cols, steps), start=1):
        c.markdown(f'<div class="al-step"><div class="al-n">{i}</div><br><b>{t}</b><p style="margin-top:6px">{d}</p></div>',
                   unsafe_allow_html=True)

    st.markdown("### What file can I add?")
    st.markdown("A table with **one row per house**, in CSV or Excel. Column names follow the Ames Housing format "
                "(for example `Gr Liv Area` or `Gr_Liv_Area`; both spellings work). You do not need all 80 columns: "
                "missing columns are filled with typical values, but the more columns you give, the more precise the value. "
                "Add a `SalePrice` column when you know the real sale price: it lets the app spot suspicious sales and update the model.")
    key = pd.DataFrame({"Column": list(core.KEY_FIELDS), "Meaning": list(core.KEY_FIELDS.values())})
    st.dataframe(key, hide_index=True, width="stretch")
    ref = load_reference()
    template = ref.drop(columns=["Order", "PID", "SalePrice"]).head(0)
    sample = pd.read_csv(REF_PATH).sample(25, random_state=7).drop(columns=["Order"])
    c1, c2 = st.columns(2)
    c1.download_button("Download an empty template (all columns)", template.to_csv(index=False), "ameslens_template.csv",
                       width="stretch")
    c2.download_button("Download a sample file to test (25 houses)", sample.to_csv(index=False), "ameslens_sample.csv",
                       width="stretch")

    st.markdown("### What does the cleaning do?")
    st.markdown("""
- Column names are standardised and identifiers are set aside.
- An empty cell that means *the house has no such feature* (no pool, no garage, no basement) becomes **Absent**, and the matching areas become **0**.
- A truly missing lot frontage takes the **median of its neighbourhood**; other missing values take the **typical Ames value**.
- Inconsistent records are corrected, for example a renovation year earlier than the construction year.
- Every change is listed on the *Data cleaning* page, so nothing happens behind your back.
""")
    st.markdown("### How do I read a prediction?")
    st.markdown(f"""
- **Predicted price**: the market value the model expects for this house, given past Ames sales. Its typical error is about **{usd(bundle['rmse'])}** per house.
- <span class="al-pill al-ok">OK</span> the house looks like the houses the model learned from.
  <span class="al-pill al-check">Check</span> the house is outside what the model has seen (very large, very old, unknown category) or key information is missing: **do not rely on the value without a human check**.
- **Review this sale**: the recorded price differs from the predicted value by more than 30 %. It can be a typing error, a sale between relatives, a forced sale or a house that is under- or over-valued.
- **Explanation**: for each house, the factors that pushed its value up or down, in dollars.
""", unsafe_allow_html=True)
    st.markdown("### Limits and good practice")
    callout("<b>A decision-support tool, not a decision-maker.</b> Every flagged case must be checked by an agent. "
            "The model learned from Ames, Iowa, between 2006 and 2010: for another city or later years, add local sales on the "
            "<i>Update the model</i> page first. The explanations show links learned from past sales, not causes. "
            "Watch the results neighbourhood by neighbourhood so that past inequalities are not built into taxes or loans.", "amber")
    with st.expander("Frequently asked questions"):
        st.markdown("""
**Is my data stored?** No. Uploaded files stay in your browser session and disappear when you close it. To keep added sales in the model, download them on page 5 and add the file to the app's `data` folder.

**Why is a house marked Check?** The reason is written next to it: a value outside the training range, an unknown category or too many missing key fields.

**Which model is used?** A LightGBM gradient boosting model (500 trees, learning rate 0.05, 15 leaves, subsampling 0.8), the tuned model of the Group 6 project.

**Why is the error given in dollars?** Prices are in US dollars, as in the Ames data.
""")

# ----------------------------------------------------------------------------- add data
elif page == "1. Add data":
    hero("Step 1", "Add the houses to value",
         "Drag and drop a file, or enter a single house. You can add several files: each one is added to the current batch.")
    tab1, tab2 = st.tabs(["Upload a file", "Enter one house"])
    with tab1:
        up = st.file_uploader("Drag and drop a CSV or Excel file here", type=["csv", "xlsx", "xls"])
        mode = st.radio("What to do with this file", ["Replace the current batch", "Add to the current batch"], horizontal=True)
        c1, c2 = st.columns(2)
        if c1.button("Load this file", type="primary", disabled=up is None, width="stretch"):
            try:
                new = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
                ss.raw_new = new if (mode.startswith("Replace") or ss.raw_new is None) else pd.concat([ss.raw_new, new], ignore_index=True)
                st.success(f"{len(new):,} houses loaded from {up.name}.")
            except Exception as e:
                st.error(f"The file could not be read: {e}")
        if c2.button("Try with 25 sample houses", width="stretch"):
            ss.raw_new = pd.read_csv(REF_PATH).sample(25, random_state=7).drop(columns=["Order"]).reset_index(drop=True)
            st.success("25 sample houses loaded, with their real sale price. They come from the Ames data itself, so use them to try the app, not to update the model.")
    with tab2:
        med = pre.medians
        with st.form("one_house"):
            c = st.columns(3)
            vals = {}
            vals["Neighborhood"] = c[0].selectbox(core.KEY_FIELDS["Neighborhood"], bundle["levels"]["Neighborhood"],
                                                  index=bundle["levels"]["Neighborhood"].index("NAmes"), format_func=core.nb_name)
            vals["Kitchen_Qual"] = c[1].selectbox(core.KEY_FIELDS["Kitchen_Qual"], ["Ex", "Gd", "TA", "Fa", "Po"], index=2)
            i = 2
            for f in core.KEY_FIELDS:
                if f in vals:
                    continue
                vals[f] = c[i % 3].number_input(core.KEY_FIELDS[f], value=float(med[f]), step=1.0, format="%.0f")
                i += 1
            price = c[i % 3].number_input("Sale price if known (dollars, 0 if unknown)", value=0.0, step=1000.0, format="%.0f")
            if st.form_submit_button("Add this house", type="primary"):
                row = dict(vals)
                if price > 0:
                    row["SalePrice"] = price
                new = pd.DataFrame([row])
                ss.raw_new = new if ss.raw_new is None else pd.concat([ss.raw_new, new], ignore_index=True)
                st.success("House added to the batch. Go to step 3 for its value.")
    if ss.raw_new is not None:
        st.markdown("#### Current batch")
        st.caption(f"{len(ss.raw_new):,} houses, {ss.raw_new.shape[1]} columns")
        st.dataframe(ss.raw_new.head(50), width="stretch")
        if st.button("Clear the batch"):
            ss.raw_new = None
            st.rerun()

# ----------------------------------------------------------------------------- cleaning
elif page == "2. Data cleaning":
    hero("Step 2", "See how your data were cleaned",
         "The same rules as in our project are applied to your houses. Each correction is listed below.")
    clean, log = clean_batch()
    if clean is None:
        callout("No data yet. Add houses on page 1.", "amber")
    else:
        n_missing_cols = int(clean["_filled_columns"].iloc[0])
        filled = sum(n for step, n, _ in log[1:] if "filled" in step.lower() or "imputed" in step.lower() or "Absent" in step)
        cards([("Houses", f"{len(clean):,}", "rows received and kept"),
               ("Columns given", f"{len(pre.features) - n_missing_cols} / {len(pre.features)}", "predictors found in your file"),
               ("Cells completed", f"{filled:,}", "absent features or missing values"),
               ("Missing values left", f"{int(clean[pre.features].isna().sum().sum())}", "after cleaning")])
        st.markdown("#### Changes made")
        st.dataframe(pd.DataFrame(log[1:], columns=["Step", "Cells, rows or columns", "Detail"]),
                     hide_index=True, width="stretch")
        big = clean["Gr_Liv_Area"] > 4000
        if big.any():
            callout(f"{int(big.sum())} houses have more than 4,000 sq ft of living area. They are kept, but the model "
                    "learned without such houses: their values will be marked Check.", "amber")
        st.markdown("#### Cleaned data")
        show = clean.drop(columns=["_filled_columns", "_missing_key_fields"])
        st.dataframe(show.head(50), width="stretch")
        st.download_button("Download the cleaned data", show.to_csv(index=False), "ameslens_cleaned.csv")

# ----------------------------------------------------------------------------- predictions
elif page == "3. Predictions":
    hero("Step 3", "Predicted values, with their reliability",
         "Each house gets a market value from the boosting model. Values marked Check need a human look.")
    clean, log = clean_batch()
    if clean is None:
        callout("No data yet. Add houses on page 1.", "amber")
    else:
        pred = core.predict(bundle, clean)
        table = pd.DataFrame({"House": house_ids(ss.raw_new), "Neighbourhood": clean["Neighborhood"].map(core.nb_name).values,
                              "Living area (sq ft)": clean["Gr_Liv_Area"].values, "Quality": clean["Overall_Qual"].values,
                              "Predicted price": pred["predicted_price"].values, "Reliability": pred["reliability"].values,
                              "Reason": pred["reason"].values})
        if "sale_price" in pred:
            table["Sale price"] = pred["sale_price"].values
            table["Gap (%)"] = pred["gap_percent"].values
            table["Sale check"] = pred["sale_flag"].values
        n_check = int((pred["reliability"] == "Check").sum())
        items = [("Houses valued", f"{len(pred):,}", "in this batch"),
                 ("Median value", usd(pred["predicted_price"].median()), "predicted"),
                 ("Need a check", f"{n_check:,}", f"{100 * n_check / len(pred):.0f} % of the houses")]
        if "sale_flag" in pred:
            items.append(("Sales to review", f"{int((pred['sale_flag'] == 'Review this sale').sum()):,}", "price more than 30 % from the value"))
        cards(items)
        f1, f2 = st.columns(2)
        only_check = f1.toggle("Show only houses marked Check")
        only_sale = f2.toggle("Show only sales to review", disabled="Sale check" not in table)
        view = table
        if only_check:
            view = view[view["Reliability"] == "Check"]
        if only_sale and "Sale check" in view:
            view = view[view["Sale check"] == "Review this sale"]
        st.dataframe(money(view, ["Predicted price", "Sale price"]), hide_index=True, width="stretch",
                     column_config={"Living area (sq ft)": st.column_config.NumberColumn(format="localized")})
        st.download_button("Download the predictions", table.to_csv(index=False), "ameslens_predictions.csv", type="primary")

        st.markdown("#### Why this value? Explanation of one house")
        pick = st.selectbox("Choose a house", range(len(table)), format_func=lambda i: f"{table['House'].iloc[i]} — "
                            f"{table['Neighbourhood'].iloc[i]}, {usd(table['Predicted price'].iloc[i])}")
        base, contrib = core.explain(bundle, clean.iloc[[pick]])
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
        shown = top.head(10)
        rest = top.iloc[10:].sum()
        exp = pd.DataFrame({"Factor": [f"{core.plain(c)} = {fmtv(clean.iloc[pick][c])}" for c in shown.index] + ["All other factors"],
                            "Effect": list(shown.values) + [rest]})
        exp["Direction"] = np.where(exp["Effect"] >= 0, "Raises the value", "Lowers the value")
        order = list(exp["Factor"])
        ch = alt.Chart(exp).mark_bar(cornerRadius=4).encode(
            x=alt.X("Effect:Q", title="Effect on the value (dollars)", axis=alt.Axis(format="$,.0f")),
            y=alt.Y("Factor:N", sort=order, title=None),
            color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises the value", "Lowers the value"], range=[CLAY, "#3D6FB6"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("Factor:N"), alt.Tooltip("Effect:Q", format="$,.0f")]).properties(height=360)
        st.altair_chart(theme_chart(ch), width="stretch")
        callout(f"The model starts from the average value, <b>{usd(base)}</b>, then adds the effect of each factor and reaches "
                f"<b>{usd(base + contrib.sum())}</b>. Red bars raise the value, blue bars lower it. These are links learned from "
                "past sales, not causes.", "green")

# ----------------------------------------------------------------------------- dashboard
elif page == "4. Decision dashboard":
    hero("Step 4", "A view for decisions",
         "Where values are high or low, which sales deserve a review, and whether the model treats every neighbourhood fairly.")
    clean, log = clean_batch()
    ref = bundle["ref"]
    if clean is None:
        callout("No batch yet: the charts below show the reference market (Ames sales used to train the model). "
                "Add houses on page 1 to see your own data.", "amber")
    ref_nb = ref.groupby("Neighborhood")["SalePrice"].agg(["median", "size"]).reset_index()
    ref_nb.columns = ["Neighbourhood", "Reference median price", "Reference sales"]
    ref_nb["Neighbourhood"] = ref_nb["Neighbourhood"].map(core.nb_name)
    if clean is None:
        cards([("Reference sales", f"{len(ref):,}", "Ames, 2006 to 2010"),
               ("Median price", usd(ref["SalePrice"].median()), "all reference sales"),
               ("Neighbourhoods", f"{ref['Neighborhood'].nunique()}", "in the reference data"),
               ("Typical model error", usd(bundle["rmse"]), "on houses kept aside")])
        ch = alt.Chart(ref_nb).mark_bar(cornerRadius=4, color=INK).encode(
            x=alt.X("Reference median price:Q", axis=alt.Axis(format="$,.0f"), title="Median sale price"),
            y=alt.Y("Neighbourhood:N", sort="-x", title=None),
            tooltip=["Neighbourhood", alt.Tooltip("Reference median price:Q", format="$,.0f"), "Reference sales"]).properties(height=560)
        st.altair_chart(theme_chart(ch), width="stretch")
    else:
        pred = core.predict(bundle, clean)
        d = pd.DataFrame({"Neighbourhood": clean["Neighborhood"].map(core.nb_name).values, "Predicted": pred["predicted_price"].values,
                          "Reliability": pred["reliability"].values})
        has_price = "sale_price" in pred and pred["sale_price"].notna().any()
        if has_price:
            d["Sale price"] = pred["sale_price"].values
            d["Gap (%)"] = pred["gap_percent"].values
        cards([("Houses in the batch", f"{len(d):,}", f"{d['Neighbourhood'].nunique()} neighbourhoods"),
               ("Total predicted value", f"${d['Predicted'].sum() / 1e6:,.1f}M", "sum of the predicted values"),
               ("Median value", usd(d["Predicted"].median()), "predicted"),
               ("Need a check", f"{int((d['Reliability'] == 'Check').sum()):,}", "values not to use without review")])
        nb = d.groupby("Neighbourhood").agg(houses=("Predicted", "size"), median_pred=("Predicted", "median")).reset_index()
        nb = nb.merge(ref_nb, on="Neighbourhood", how="left")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Median predicted value by neighbourhood")
            long = nb.melt(id_vars=["Neighbourhood", "houses"], value_vars=["median_pred", "Reference median price"],
                           var_name="Series", value_name="Value").replace({"median_pred": "Your batch", "Reference median price": "Reference market"})
            ch = alt.Chart(long).mark_bar(cornerRadius=3).encode(
                y=alt.Y("Neighbourhood:N", sort="-x", title=None), x=alt.X("Value:Q", axis=alt.Axis(format="$,.0f"), title=None),
                color=alt.Color("Series:N", scale=alt.Scale(domain=["Your batch", "Reference market"], range=[CLAY, "#B9C2D0"]),
                                legend=alt.Legend(orient="top", title=None)),
                yOffset="Series:N", tooltip=["Neighbourhood", "Series", alt.Tooltip("Value:Q", format="$,.0f"), "houses"]
            ).properties(height=max(260, 34 * len(nb)))
            st.altair_chart(theme_chart(ch), width="stretch")
        with c2:
            if has_price:
                st.markdown("#### Fairness check: average gap by neighbourhood")
                fair = d.dropna(subset=["Gap (%)"]).groupby("Neighbourhood")["Gap (%)"].agg(["mean", "size"]).reset_index()
                fair.columns = ["Neighbourhood", "Average gap (%)", "Sales"]
                fair["Status"] = np.where(fair["Average gap (%)"].abs() > 10, "Gap above 10 %", "Within 10 %")
                ch = alt.Chart(fair).mark_bar(cornerRadius=3).encode(
                    y=alt.Y("Neighbourhood:N", sort="-x", title=None), x=alt.X("Average gap (%):Q", title="Predicted minus sale price, % of sale price"),
                    color=alt.Color("Status:N", scale=alt.Scale(domain=["Within 10 %", "Gap above 10 %"], range=[SAGE, AMBER]),
                                    legend=alt.Legend(orient="top", title=None)),
                    tooltip=["Neighbourhood", alt.Tooltip("Average gap (%):Q", format=".1f"), "Sales"]).properties(height=max(260, 30 * len(fair)))
                st.altair_chart(theme_chart(ch), width="stretch")
                callout("A neighbourhood where values are always above sale prices would pay too much tax; one always below "
                        "would pay too little. Check any neighbourhood above 10 % before using the values.", "amber")
            else:
                st.markdown("#### Fairness check")
                callout("Add a <code>SalePrice</code> column with the real sale prices to compare values and prices "
                        "neighbourhood by neighbourhood.", "amber")
        if has_price:
            st.markdown("#### Sales to review first")
            rev = pd.DataFrame({"House": house_ids(ss.raw_new), "Neighbourhood": d["Neighbourhood"], "Sale price": d["Sale price"],
                                "Predicted": d["Predicted"], "Gap (%)": d["Gap (%)"]})
            rev = rev[rev["Gap (%)"].abs() > 30].sort_values("Gap (%)", key=abs, ascending=False)
            if len(rev):
                st.dataframe(money(rev, ["Sale price", "Predicted"]), hide_index=True, width="stretch")
            else:
                callout("No sale differs from its predicted value by more than 30 %.", "green")

# ----------------------------------------------------------------------------- update
elif page == "5. Update the model":
    hero("Step 5", "Keep the model up to date",
         "Recorded sales with their real price can be added to the training data. The model is retrained and compared with the current one.")
    clean, log = clean_batch()
    if clean is None or "SalePrice" not in clean or clean["SalePrice"].notna().sum() == 0:
        callout("To update the model, add houses with a <code>SalePrice</code> column (real recorded sales) on page 1.", "amber")
    else:
        pred = core.predict(bundle, clean)
        usable = clean[clean["SalePrice"].notna() & (clean["SalePrice"] > 0) & (clean["Gr_Liv_Area"] <= 4000)
                       & (pred["sale_flag"] != "Review this sale")]
        cards([("Sales in the batch", f"{int(clean['SalePrice'].notna().sum()):,}", "with a recorded price"),
               ("Usable for training", f"{len(usable):,}", "excluding sales to review and houses above 4,000 sq ft"),
               ("Current model", usd(bundle["rmse"]), f"typical error, {bundle['n_train']:,} sales")])
        callout("Sales marked <i>Review this sale</i> are left out until an agent confirms them, so that errors do not teach the model.")
        if st.button("Retrain the model with these sales", type="primary", disabled=len(usable) == 0):
            with st.spinner("Retraining..."):
                raw = load_reference()
                prev = ss.added_rows
                extra = usable if prev is None else pd.concat([prev, usable], ignore_index=True)
                new_bundle = core.build(raw, extra)
                new_bundle["rmse"], new_bundle["n_train"] = core.holdout_error(raw, extra)
                new_bundle["version"] = f"Updated model (+{len(extra)} sales)"
                old = bundle["rmse"]
                ss.bundle, ss.added_rows = new_bundle, extra
            st.success(f"Model retrained on {new_bundle['n_train']:,} sales. Typical error: {usd(old)} before, "
                       f"{usd(new_bundle['rmse'])} after.")
        if ss.added_rows is not None:
            st.markdown("#### Keep these sales for next time")
            st.markdown("The update lasts for this session. To make it permanent, download the file below and put it in the "
                        "app's `data` folder under the name `added_sales.csv`; the app then trains on it at every start.")
            keep = ss.added_rows.drop(columns=["_filled_columns", "_missing_key_fields"], errors="ignore")
            st.download_button("Download added_sales.csv", keep.to_csv(index=False), "added_sales.csv", type="primary")
            if st.button("Go back to the base model"):
                ss.bundle, ss.added_rows = None, None
                st.rerun()
