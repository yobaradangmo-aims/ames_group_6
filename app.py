"""AmesLens: house value intelligence for city halls.

Streamlit app built on the Group 6 boosting project
(AIMS Senegal, MSc Big Data, Machine Learning Skills, Prof. Olushina Olawale Awe).
Run locally with:  streamlit run app.py
"""

import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import ameslens_core as core

st.set_page_config(page_title="AmesLens", page_icon=":material/location_city:", layout="wide",
                   initial_sidebar_state="auto")

REF_PATH = os.path.join("data", "AmesHousing.csv")
ADDED_PATH = os.path.join("data", "added_sales.csv")
REVIEW_GAP = 0.30          # a sale is flagged when it differs from its value by more than 30 %
FAIR_GAP = 10              # a neighbourhood is flagged when its average gap exceeds 10 %

# Project colours: AIMS red of the report and slides, navy ink, warm paper
RED, INK, PAPER, LINE, MIST = "#9B1C1C", "#14213D", "#FBF8F3", "#E9E2D6", "#6B7588"
OK, CHECK, BLUE, GREY = "#2F7D4F", "#C27A12", "#2F5E9E", "#B8C0CC"


# ----------------------------------------------------------------------------- style
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, td, th {{ font-family: 'Inter', sans-serif; }}
h1, h2, h3, h4, .al-hero-title, .al-num, .al-brand {{ font-family: 'Fraunces', serif !important; letter-spacing: -0.01em; color: {INK}; }}
.st-key-al_js {{ display: none; }}
.block-container {{ padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1240px; }}

/* sidebar */
[data-testid="stSidebar"] {{ background: {INK}; }}
[data-testid="stSidebar"] * {{ color: #E9EDF4; }}
[data-testid="stSidebarNav"] a {{ border-radius: 10px; padding: 8px 10px; margin: 2px 0; }}
[data-testid="stSidebarNav"] a:hover {{ background: rgba(255,255,255,0.07); }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background: {RED}; }}
[data-testid="stSidebarNav"] a span {{ color: #E9EDF4 !important; font-weight: 500; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.14); margin: 0.9rem 0; }}
.al-brand {{ font-size: 1.85rem; font-weight: 700; line-height: 1; color: #fff !important; }}
.al-brand span {{ color: #F08A7A !important; }}
.al-tag {{ font-size: 0.8rem; opacity: 0.72; margin-top: 5px; }}
.al-side-box {{ background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px;
    padding: 12px 14px; font-size: 0.84rem; line-height: 1.6; }}
.al-side-box b {{ color: #fff; }}
.al-side-foot {{ font-size: 0.75rem; opacity: 0.6; line-height: 1.5; margin-top: 10px; }}

/* hero */
.al-hero {{ background: linear-gradient(118deg, {INK} 0%, #223559 62%, {RED} 150%); color: #fff; border-radius: 20px;
    padding: 28px 32px; margin-bottom: 1.2rem; position: relative; overflow: hidden; }}
.al-hero:after {{ content: ""; position: absolute; right: -70px; top: -70px; width: 240px; height: 240px; border-radius: 50%;
    background: radial-gradient(circle, rgba(155,28,28,0.55), rgba(155,28,28,0)); }}
.al-hero * {{ position: relative; z-index: 1; }}
.al-hero-title {{ font-size: 2.05rem; font-weight: 700; margin: 0; color: #fff !important; line-height: 1.15; }}
.al-hero p {{ margin: 8px 0 0; opacity: 0.88; max-width: 54rem; font-size: 1rem; line-height: 1.55; }}
.al-kicker {{ display: inline-flex; align-items: center; gap: 6px; text-transform: uppercase; letter-spacing: 0.14em;
    font-size: 0.7rem; opacity: 0.75; margin-bottom: 8px; }}

/* cards, steps, callouts */
.al-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 0.3rem 0 1.1rem; }}
.al-card {{ background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 14px 16px; }}
.al-label {{ font-size: 0.72rem; color: {MIST}; text-transform: uppercase; letter-spacing: 0.07em; }}
.al-num {{ font-size: 1.75rem; font-weight: 700; margin: 2px 0; font-variant-numeric: tabular-nums; word-break: break-word; }}
.al-note {{ font-size: 0.8rem; color: {MIST}; line-height: 1.4; }}
.al-delta-up {{ color: {RED}; font-weight: 600; }} .al-delta-down {{ color: {BLUE}; font-weight: 600; }}
.al-steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin: 0.2rem 0 1.4rem; }}
.al-step {{ background: #fff; border: 1px solid {LINE}; border-radius: 14px; padding: 14px 16px; }}
.al-step .al-n {{ display: inline-flex; width: 28px; height: 28px; border-radius: 50%; background: {RED}; color: #fff;
    align-items: center; justify-content: center; font-weight: 600; font-size: 0.85rem; }}
.al-step h5 {{ font-family: 'Fraunces', serif; font-size: 1.02rem; margin: 10px 0 4px; color: {INK}; }}
.al-step p {{ font-size: 0.88rem; color: #3C4658; margin: 0; line-height: 1.45; }}
.al-pill {{ display: inline-block; padding: 1px 9px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }}
.al-ok {{ background: #E4F1E8; color: {OK}; }} .al-check {{ background: #FBEBD2; color: #8A560C; }}
.al-review {{ background: #F8E1DF; color: {RED}; }}
.al-callout {{ border-left: 4px solid {RED}; background: #FDF3F1; padding: 12px 16px; border-radius: 0 12px 12px 0;
    margin: 0.5rem 0 1rem; line-height: 1.55; font-size: 0.94rem; }}
.al-callout.green {{ border-color: {OK}; background: #F0F7F2; }}
.al-callout.amber {{ border-color: {CHECK}; background: #FFF7EA; }}
.al-section {{ font-family: 'Fraunces', serif; font-size: 1.25rem; font-weight: 700; color: {INK}; margin: 1.3rem 0 0.4rem; }}
.al-sub {{ color: {MIST}; font-size: 0.88rem; margin: -0.2rem 0 0.6rem; }}
.stButton > button, .stDownloadButton > button {{ border-radius: 999px; font-weight: 600; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; }}
[data-testid="stExpander"] {{ background: #fff; border-radius: 12px; }}

/* phones */
@media (max-width: 640px) {{
  .block-container {{ padding-left: 0.9rem; padding-right: 0.9rem; padding-top: 4rem; }}
  .al-hero {{ padding: 20px 18px; border-radius: 16px; }}
  .al-hero-title {{ font-size: 1.45rem; }}
  .al-hero p {{ font-size: 0.92rem; }}
  .al-cards {{ grid-template-columns: 1fr 1fr; gap: 8px; }}
  .al-card {{ padding: 11px 12px; }}
  .al-num {{ font-size: 1.25rem; }}
  .al-steps {{ grid-template-columns: 1fr; }}
  .al-section {{ font-size: 1.1rem; }}
}}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- small helpers
def hero(kicker, title, text):
    st.markdown(f'<div class="al-hero"><div class="al-kicker">{kicker}</div>'
                f'<div class="al-hero-title">{title}</div><p>{text}</p></div>', unsafe_allow_html=True)


def cards(items):
    html = "".join(f'<div class="al-card"><div class="al-label">{a}</div><div class="al-num">{b}</div>'
                   f'<div class="al-note">{c}</div></div>' for a, b, c in items)
    st.markdown(f'<div class="al-cards">{html}</div>', unsafe_allow_html=True)


def callout(text, kind=""):
    st.markdown(f'<div class="al-callout {kind}">{text}</div>', unsafe_allow_html=True)


def section(title, sub=None):
    st.markdown(f'<div class="al-section">{title}</div>' + (f'<div class="al-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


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


def styled(ch):
    return (ch.configure_view(strokeWidth=0)
              .configure_axis(labelFont="Inter", titleFont="Inter", labelColor=MIST, titleColor=MIST,
                              gridColor="#EFE9DF", domainColor=LINE, labelLimit=170, titleFontWeight=500)
              .configure_legend(labelFont="Inter", titleFont="Inter", labelColor=INK, orient="top", title=None)
              .configure_title(font="Fraunces", color=INK))


# ----------------------------------------------------------------------------- data and model
@st.cache_data(show_spinner=False)
def load_reference():
    return core.reference_data(REF_PATH)


@st.cache_data(show_spinner=False)
def load_raw_reference():
    return pd.read_csv(REF_PATH)


@st.cache_data(show_spinner=False)
def load_added():
    return pd.read_csv(ADDED_PATH) if os.path.exists(ADDED_PATH) else None


@st.cache_resource(show_spinner="Training the boosting model on the Ames data...")
def base_bundle():
    raw = load_reference()
    added = load_added()
    extra = core.Preprocessor().fit(raw).transform(added)[0] if added is not None else None
    bundle = core.build(raw, extra)
    bundle["rmse"], bundle["n_train"] = core.holdout_error(raw, extra)
    bundle["version"] = "Base model" if extra is None else f"Base model + {len(extra):,} added sales"
    return bundle


ss = st.session_state
for k, v in {"raw_new": None, "bundle": None, "added_rows": None, "source": None, "file_problem": None}.items():
    ss.setdefault(k, v)
bundle = ss.bundle or base_bundle()
pre = bundle["pre"]


def clean_batch():
    if ss.raw_new is None or not len(ss.raw_new):
        return None, None
    clean, log = pre.transform(ss.raw_new)
    if clean is None or not len(clean):
        return None, None
    return clean, log


def batch_table():
    """Cleaned batch with predictions, ready for the tables and charts."""
    clean, log = clean_batch()
    if clean is None:
        return None, None, None
    pred = core.predict(bundle, clean)
    t = pd.DataFrame({"House": clean["_house_id"].values,
                      "Neighbourhood": clean["Neighborhood"].map(core.nb_name).values,
                      "Living area (sq ft)": clean["Gr_Liv_Area"].values,
                      "Quality": clean["Overall_Qual"].values,
                      "Year built": clean["Year_Built"].values,
                      "Predicted price": pred["predicted_price"].values,
                      "Reliability": pred["reliability"].values,
                      "Reason": pred["reason"].values,
                      "Known area": clean["Neighborhood"].astype(str).isin(bundle["levels"]["Neighborhood"]).values})
    if "sale_price" in pred and pred["sale_price"].notna().any():
        t["Sale price"] = pred["sale_price"].values
        t["Gap (%)"] = pred["gap_percent"].values
        t["Sale check"] = pred["sale_flag"].values
    return clean, t, log


def key_fields_found(raw):
    cols = set(core.normalise_columns(raw, known=pre.features + ["SalePrice", "PID"]).columns)
    return [f for f in core.KEY_FIELDS if f in cols]


REQUIRED = ["Gr_Liv_Area", "Overall_Qual", "Neighborhood"]
SPELLINGS = {"Neighborhood": "Neighborhood, neighbourhood", "Gr_Liv_Area": "Gr_Liv_Area, Gr Liv Area, GrLivArea",
             "Overall_Qual": "Overall_Qual, Overall Qual, OverallQual", "Year_Built": "Year_Built, YearBuilt",
             "Kitchen_Qual": "Kitchen_Qual, KitchenQual (Ex, Gd, TA, Fa, Po)"}


def check_file(raw):
    """Problems that make a file unusable. Returns (problems, found key columns)."""
    problems = []
    if raw.empty:
        return ["The file has no rows of data."], []
    unnamed = [c for c in raw.columns if str(c).startswith("Unnamed")]
    if len(unnamed) >= max(2, len(raw.columns) // 2):
        problems.append("Most columns have no name. The first row of the file must hold the column names "
                        "(no title, logo or empty line above the table).")
    found = key_fields_found(raw)
    missing_req = [c for c in REQUIRED if c not in found]
    if missing_req:
        problems.append("Required column(s) not found: <b>" + ", ".join(missing_req) + "</b>. "
                        "Without them the value of a house cannot be estimated.")
    elif "Gr_Liv_Area" in found:
        norm = core.normalise_columns(raw, known=pre.features + ["SalePrice", "PID"])
        area = core.to_number(norm["Gr_Liv_Area"])
        if not area.between(*core.VALID["Gr_Liv_Area"]).any():
            problems.append("The column <b>Gr_Liv_Area</b> has no readable living area (a number between 100 and "
                            "20,000 sq ft). Check that it holds numbers, not text.")
    if not problems and not len(pre.transform(raw)[0]):
        problems.append("After cleaning, no usable row is left: the file holds only empty or duplicate rows.")
    return problems, found


def file_rules(found=None, open_=False):
    """The rules a file must follow, with templates to download."""
    with st.expander(":material/rule: Rules for a valid file", expanded=open_):
        st.markdown(
            "1. **Format**: CSV (comma or semicolon) or Excel `.xlsx`, one house per row.\n"
            "2. **First row = column names**, with no title or empty line above the table.\n"
            "3. **Required columns**: `Gr_Liv_Area` (living area in sq ft), `Overall_Qual` (grade 1 to 10) and "
            "`Neighborhood` (Ames area code, e.g. NAmes, CollgCr).\n"
            "4. **Recommended**: the other 13 key columns below. Each missing one is filled with a typical value and "
            "the house may be marked Check.\n"
            "5. **Numbers as numbers**: `1694` or `1,694`, not `about 1700` or `1694 sq ft`.\n"
            "6. **Optional**: `SalePrice` (real sale price) and `PID` (parcel number). Other columns are ignored.")
        rows = []
        for k, v in core.KEY_FIELDS.items():
            status = "" if found is None else ("found" if k in found else ("MISSING (required)" if k in REQUIRED else "missing"))
            rows.append((k, status, "yes" if k in REQUIRED else "", v, SPELLINGS.get(k, k)))
        cols = ["Column", "In your file", "Required", "Meaning", "Accepted names"]
        df = pd.DataFrame(rows, columns=cols)
        if found is None:
            df = df.drop(columns="In your file")
        st.dataframe(df, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.download_button(":material/table_view: Template with the 16 key columns",
                           pd.DataFrame(columns=["PID"] + list(core.KEY_FIELDS) + ["SalePrice"]).to_csv(index=False),
                           "ameslens_template_key_columns.csv", width="stretch", key=f"tpl_{open_}")
        c2.download_button(":material/download: Sample file (25 houses)",
                           load_raw_reference().sample(25, random_state=7).drop(columns=["Order"]).to_csv(index=False),
                           "ameslens_sample.csv", width="stretch", key=f"smp_{open_}")


# ----------------------------------------------------------------------------- sidebar
st.logo(os.path.join("assets", "logo.svg"), size="large",
        icon_image=os.path.join("assets", "logo_icon.svg"))
with st.sidebar:
    n_new = 0 if ss.raw_new is None else len(ss.raw_new)
    st.markdown(f'<div class="al-side-box"><b>Current batch</b><br>{n_new:,} properties loaded'
                f'{"<br>" + ss.source if ss.source and n_new else ""}<br><br>'
                f'<b>Model</b><br>{bundle["version"]}<br>Trained on {bundle["n_train"]:,} sales<br>'
                f'Typical error {usd(bundle["rmse"])}</div>', unsafe_allow_html=True)
    st.markdown('<div class="al-side-foot">Group 6, AIMS Senegal. Boosting project, Machine Learning Skills, '
                'Prof. Olushina Olawale Awe.</div>', unsafe_allow_html=True)


# ============================================================================= USER GUIDE
def page_guide():
    hero("User guide", "Value houses with evidence, not guesswork",
         "AmesLens helps a city hall or a tax office check property values. You add houses, the app cleans the data, "
         "predicts a market value with a boosting model, explains each value and flags the cases that need a human check.")
    steps = [("Add data", "Drag and drop a CSV or Excel file, or type one house in a form."),
             ("Data cleaning", "The app corrects and completes the data, and lists every change."),
             ("Predictions", "A value for each house, a reliability flag and an explanation."),
             ("Decision dashboard", "Interactive view by neighbourhood, sales to review, fairness check."),
             ("Update the model", "Add newly recorded sales so the model follows the market.")]
    st.markdown('<div class="al-steps">' + "".join(
        f'<div class="al-step"><span class="al-n">{i}</span><h5>{t}</h5><p>{d}</p></div>'
        for i, (t, d) in enumerate(steps, start=1)) + "</div>", unsafe_allow_html=True)

    callout(f"<b>In one minute.</b> Open <i>Add data</i> and press <i>Try with 25 sample houses</i>. Then visit each page "
            f"in order. The typical error of the current model is <b>{usd(bundle['rmse'])}</b> per house.", "green")

    with st.expander(":material/upload_file: Step 1. Add data: which file, which columns", expanded=True):
        st.markdown("""
A table with **one row per house**, in **CSV** or **Excel (.xlsx)**, up to 50 MB. Column names follow the Ames Housing
format: `Gr Liv Area` and `Gr_Liv_Area` both work. You do **not** need all 80 columns, but three are **required**:
`Gr_Liv_Area`, `Overall_Qual` and `Neighborhood`. A file without them, without column names in the first row, or
without any readable living area is **refused**: the app says why and shows the rules to follow. Columns that are missing are
filled with typical Ames values, but the value of a house is more precise when its **16 key columns** are given.
Add a **`SalePrice`** column when the real sale price is known: it lets the app spot suspicious sales, check fairness
and update the model. A **`PID`** column (parcel number) is used as the house identifier if present.

You can also type a single house in the form *Enter one house*. Each new file can replace the current batch or be
added to it.
""")
        st.dataframe(pd.DataFrame({"Key column": list(core.KEY_FIELDS), "Meaning": list(core.KEY_FIELDS.values())}),
                     hide_index=True, width="stretch")
        ref = load_reference()
        c1, c2 = st.columns(2)
        c1.download_button(":material/table_view: Empty template (all columns)",
                           ref.drop(columns=["Order", "PID", "SalePrice"]).head(0).to_csv(index=False),
                           "ameslens_template.csv", width="stretch")
        c2.download_button(":material/download: Sample file (25 houses)",
                           load_raw_reference().sample(25, random_state=7).drop(columns=["Order"]).to_csv(index=False),
                           "ameslens_sample.csv", width="stretch")

    with st.expander(":material/cleaning_services: Step 2. Data cleaning: the rules applied to your data"):
        st.markdown("The same cleaning as in our project notebook (Section 4) is applied, in this order. "
                    "The filling values are learned on the 2,930 Ames sales, never on your file.")
        st.dataframe(pd.DataFrame([
            ("1", "Column names", "Spaces and slashes become underscores; `Order`, `PID` and `Garage Yr Blt` are set aside.",
             "Same names as the model; the garage year duplicates the construction year."),
            ("2", "Missing columns", "Added and filled with the typical Ames value.", "The model needs all 78 predictors."),
            ("3", "Text in number columns", "Treated as missing, then filled.", "A typing error must not stop the file."),
            ("4", "Absent features", "An empty pool, garage, basement, fence or alley field becomes `Absent`; the matching area or count becomes 0.",
             "In this data an empty cell often means 'the house has none', not 'unknown'."),
            ("5", "Partly described basement or garage", "A missing detail takes the most frequent value among houses that have one.",
             "The feature exists, only one detail is missing."),
            ("6", "Lot frontage", "A missing value takes the median of the house's neighbourhood.", "Lots of the same neighbourhood are alike."),
            ("7", "Inconsistent records", "Veneer type and area are made consistent; a renovation year before the construction year is set to the construction year.",
             "Impossible combinations would mislead the model."),
            ("8", "Remaining gaps", "Numbers take the Ames median, categories the most frequent Ames value.", "No empty cell is left."),
        ], columns=["#", "Rule", "What the app does", "Why"]), hide_index=True, width="stretch")
        st.markdown("Houses above **4,000 sq ft** are kept but marked *Check*: as in the project, the model learned "
                    "without them. The *Data cleaning* page lists every change with its count, and the cleaned table can be downloaded.")

    with st.expander(":material/query_stats: Step 3. Predictions: how to read each column"):
        st.markdown(f"""
- **Predicted price**: the market value expected from past Ames sales, rounded to the nearest 100 dollars.
  Its typical error (RMSE on houses kept aside) is **{usd(bundle['rmse'])}**.
- **Reliability**: <span class="al-pill al-ok">OK</span> the house looks like the houses the model learned from.
  <span class="al-pill al-check">Check</span> a key value is outside the training range (living area, basement, lot,
  year built, quality, garage), a category is unknown, or more than 3 of the 16 key columns are missing.
  The **Reason** column says which.
- **Gap (%)**: (predicted price minus sale price) divided by the sale price.
  <span class="al-pill al-review">Review this sale</span> when the gap is larger than 30 %: a typing error, a sale between
  relatives, a forced sale, or a house that is under- or over-valued.
- **Explanation**: choose a house to see the factors that raised or lowered its value, in dollars. The model starts
  from the average value of all houses and adds the effect of each factor (SHAP values computed by the model).
""", unsafe_allow_html=True)

    with st.expander(":material/space_dashboard: Step 4. Decision dashboard: how to read it"):
        st.markdown(f"""
The dashboard answers simple questions about the properties you loaded. Each chart comes with one sentence that gives
the answer in plain words.

1. **Which areas are the most expensive?** The typical value (median) of a property in each area. Click an area to
   list its properties at the bottom of the page.
2. **How many properties at each price?** The number of properties in each price band.
3. **Are the estimates close to the real sale prices?** Only when the file has a `SalePrice` column: how many
   estimates are within 10 %, between 10 and 30 %, or more than 30 % away from the real price (sales to review).
4. **Is any area valued too high or too low?** The average difference in each area. An area more than {FAIR_GAP} %
   too high would pay too much tax, too low would pay too little.
5. **Properties to look at first**: the list, with *Check before use* first and the reason in plain words.

Use the **Areas** filter and the **Only estimates to verify** switch at the top to narrow every chart and the list.
""")

    with st.expander(":material/model_training: Step 5. Update the model"):
        st.markdown("""
Sales with a real price can be added to the training data. Sales marked *Review this sale* and houses above 4,000 sq ft
are left out, so that errors do not teach the model. The model is retrained with the same settings and its typical
error is shown before and after. The update lasts for the session: to keep it, download `added_sales.csv` and put it in
the `data` folder of the app, where it is read at every start.
""")

    with st.expander(":material/school: About the model and the project"):
        st.markdown(f"""
- **Data**: Ames Housing data set, De Cock (2011), *Journal of Statistics Education* 19(3): 2,930 residential sales
  recorded by the Ames City Assessor's Office (Iowa, USA) from 2006 to 2010; 2,925 after removing 5 houses above 4,000 sq ft.
- **Model**: XGBoost, the best model of our project on the test set (RMSE 20,336 dollars, R² 0.926), with its tuned
  settings: 500 trees, learning rate 0.05, depth 3, subsampling 0.8, histogram splits, seed 42. Categories are handled natively.
- **Typical error**: RMSE on 20 % of the houses kept aside, split by price deciles with seed 42, as in the project.
- **Explanations**: TreeSHAP contributions computed by XGBoost.
- Built by Group 6 (AIMS Senegal, MSc Big Data) for the course *Machine Learning Skills*, Prof. Olushina Olawale Awe.
""")

    with st.expander(":material/gavel: Limits and good practice"):
        callout("<b>A decision-support tool, not a decision-maker.</b> Every flagged case is checked by an agent before any "
                "decision. The model learned from Ames between 2006 and 2010: for another city or later years, add local sales "
                "first (step 5). Explanations show links learned from past sales, not causes. Watch the results neighbourhood "
                "by neighbourhood so that past inequalities are not built into taxes or loans. Boosting cannot predict "
                "beyond what it has seen: very large or unusual houses are always marked Check.", "amber")

    with st.expander(":material/help: Frequently asked questions"):
        st.markdown("""
**Is my data stored?** No. Files stay in your browser session and disappear when you close it.

**My file was loaded but every house is marked Check.** The column names were probably not recognised. Download the
template and compare the names; the *Add data* page tells you how many key columns were found.

**What if my file does not follow the template?** Columns with other names are matched when they mean the same thing
(GrLivArea, gr liv area, Gr_Liv_Area). Extra columns are ignored and listed. Missing columns get a typical value and
the houses are marked Check. The file is refused, with the reason and the rules to follow, when a required column
(Gr_Liv_Area, Overall_Qual, Neighborhood) is missing, when the first row does not hold the column names, when no
living area can be read, or when no usable row is left after cleaning.

**Can I use the app on a phone?** Yes. Open the menu with the arrow at the top left; tables can be scrolled sideways.

**Why dollars?** The model learned from American sales in US dollars.
""")

# ============================================================================= ADD DATA
def page_add():
    hero("Step 1", "Add the houses to value",
         "Drag and drop a file, or enter a single house. Each new file can replace the current batch or be added to it.")
    tab1, tab2 = st.tabs([":material/upload: Upload a file", ":material/edit_note: Enter one house"])
    with tab1:
        up = st.file_uploader("Drag and drop a CSV or Excel file here", type=["csv", "xlsx"])
        mode = st.radio("What to do with this file", ["Replace the current batch", "Add to the current batch"], horizontal=True)
        c1, c2 = st.columns(2)
        if c1.button(":material/check: Load this file", type="primary", disabled=up is None, width="stretch"):
            try:
                new = (pd.read_csv(up, sep=None, engine="python") if up.name.lower().endswith(".csv")
                       else pd.read_excel(up))
                problems, found = check_file(new)
                if problems:
                    ss.file_problem = (up.name, problems, found)
                else:
                    ss.file_problem = None
                    ss.raw_new = new if (mode.startswith("Replace") or ss.raw_new is None) else pd.concat([ss.raw_new, new], ignore_index=True)
                    ss.source = up.name
                    st.success(f"{len(new):,} houses loaded from {up.name}. {len(found)} of the 16 key columns found.")
                    if len(found) < 8:
                        st.warning(f"Only {len(found)} of the 16 key columns were found. The missing ones are filled with "
                                   "typical values, so some houses will be marked Check. See the rules below.")
            except Exception as e:
                ss.file_problem = (up.name, [f"The file could not be read ({type(e).__name__}). It may be damaged, "
                                             "password-protected or in another format. Open it and save it again as "
                                             "CSV or .xlsx."], None)
        if ss.get("file_problem"):
            name, problems, found = ss.file_problem
            st.error(f"**{name} was not loaded.** Nothing was changed in the current batch.")
            callout("<b>Why:</b><br>" + "<br>".join("&bull; " + p for p in problems) +
                    "<br><br><b>What to do:</b> correct the file using the rules below, or start from the template, "
                    "then load it again.", "amber")
        file_rules(found=ss.file_problem[2] if ss.get("file_problem") else None,
                   open_=bool(ss.get("file_problem")))
        if c2.button(":material/science: Try with 25 sample houses", width="stretch"):
            ss.raw_new = load_raw_reference().sample(25, random_state=7).drop(columns=["Order"]).reset_index(drop=True)
            ss.source = "sample houses"
            ss.file_problem = None
            st.success("25 sample houses loaded, with their real sale price. They come from the Ames data itself: use them "
                       "to try the app, not to update the model.")
    with tab2:
        med = pre.medians
        with st.form("one_house", clear_on_submit=False):
            c = st.columns(2)
            vals = {}
            vals["Neighborhood"] = c[0].selectbox(core.KEY_FIELDS["Neighborhood"], bundle["levels"]["Neighborhood"],
                                                  index=bundle["levels"]["Neighborhood"].index("NAmes"), format_func=core.nb_name)
            vals["Kitchen_Qual"] = c[1].selectbox(core.KEY_FIELDS["Kitchen_Qual"], ["Ex", "Gd", "TA", "Fa", "Po"], index=2,
                                                  format_func=lambda q: {"Ex": "Excellent", "Gd": "Good", "TA": "Typical",
                                                                         "Fa": "Fair", "Po": "Poor"}[q])
            i = 0
            for f in core.KEY_FIELDS:
                if f in vals:
                    continue
                vals[f] = c[i % 2].number_input(core.KEY_FIELDS[f], value=int(round(med[f])), step=1, min_value=0)
                i += 1
            price = c[i % 2].number_input("Sale price if known (dollars, 0 if unknown)", value=0, step=1000, min_value=0)
            if st.form_submit_button(":material/add: Add this house", type="primary"):
                row = dict(vals)
                if price > 0:
                    row["SalePrice"] = price
                new = pd.DataFrame([row])
                ss.raw_new = new if ss.raw_new is None else pd.concat([ss.raw_new, new], ignore_index=True)
                ss.source = ss.source or "form"
                st.success("House added to the batch. Its value is on the Predictions page.")
    if ss.raw_new is not None:
        section("Current batch", f"{len(ss.raw_new):,} houses, {ss.raw_new.shape[1]} columns, "
                                 f"{len(key_fields_found(ss.raw_new))} of the 16 key columns")
        st.dataframe(ss.raw_new.head(100), width="stretch")
        if st.button(":material/delete: Clear the batch"):
            ss.raw_new, ss.source = None, None
            st.rerun()

# ============================================================================= CLEANING
def page_clean():
    hero("Step 2", "See how your data were cleaned",
         "The cleaning rules of our project are applied to your houses. Every change is listed with its count. "
         "The full list of rules is in the user guide.")
    clean, log = clean_batch()
    if clean is None:
        callout("No data yet. Add houses on the <i>Add data</i> page.", "amber")
    else:
        n_missing_cols = int(clean["_filled_columns"].iloc[0])
        changed = sum(n for step, n, _ in log[1:] if not step.startswith(("Identifiers", "Columns not provided", "Column names", "Columns not used", "Empty rows", "Duplicated")))
        cards([("Houses kept", f"{len(clean):,}", f"out of {log[0][1]:,} rows received"),
               ("Columns given", f"{len(pre.features) - n_missing_cols} / {len(pre.features)}", "predictors found in the file"),
               ("Cells corrected or completed", f"{changed:,}", "see the list below"),
               ("Empty cells left", f"{int(clean[pre.features].isna().sum().sum())}", "after cleaning")])
        if n_missing_cols:
            callout(f"{n_missing_cols} columns were not in the file and take typical Ames values. The values are less precise "
                    "than with a complete file.", "amber")
        section("Changes made")
        st.dataframe(pd.DataFrame(log[1:], columns=["Step", "Count", "Detail"]), hide_index=True, width="stretch")
        big = clean["Gr_Liv_Area"] > 4000
        if big.any():
            callout(f"{int(big.sum())} houses have more than 4,000 sq ft of living area. They are kept, but the model "
                    "learned without such houses: their values are marked Check.", "amber")
        section("Cleaned data", "First 100 rows. Download the file for all rows.")
        show = clean.drop(columns=core.HELPERS)
        st.dataframe(show.head(100), width="stretch")
        st.download_button(":material/download: Download the cleaned data", show.to_csv(index=False), "ameslens_cleaned.csv")

# ============================================================================= PREDICTIONS
def page_predict():
    hero("Step 3", "Predicted values, with their reliability",
         "Each house gets a market value from the boosting model. Values marked Check need a human look before use. Every rule of the cleaning is explained in the user guide.")
    clean, t, log = batch_table()
    if clean is None:
        callout("No data yet. Add houses on the <i>Add data</i> page.", "amber")
    else:
        n_check = int((t["Reliability"] == "Check").sum())
        items = [("Houses valued", f"{len(t):,}", "in this batch"),
                 ("Median value", usd(t["Predicted price"].median()), "predicted"),
                 ("Need a check", f"{n_check:,}", f"{100 * n_check / len(t):.0f} % of the houses")]
        if "Sale check" in t:
            items.append(("Sales to review", f"{int((t['Sale check'] == 'Review this sale').sum()):,}",
                          "price more than 30 % from the value"))
        cards(items)
        f1, f2 = st.columns(2)
        only_check = f1.toggle("Only houses marked Check")
        only_sale = f2.toggle("Only sales to review", disabled="Sale check" not in t)
        view = t.drop(columns=["Known area"])
        if only_check:
            view = view[view["Reliability"] == "Check"]
        if only_sale and "Sale check" in view:
            view = view[view["Sale check"] == "Review this sale"]
        st.dataframe(money(view, ["Predicted price", "Sale price"]), hide_index=True, width="stretch",
                     column_config={"Living area (sq ft)": st.column_config.NumberColumn(format="localized")})
        st.download_button(":material/download: Download the predictions", t.drop(columns=["Known area"]).to_csv(index=False),
                           "ameslens_predictions.csv", type="primary")

        section("Why this value?", "Choose a house: the chart shows the factors that raised or lowered its value.")
        pick = st.selectbox("House", range(len(t)), label_visibility="collapsed",
                            format_func=lambda i: f"{t['House'].iloc[i]}  ·  {t['Neighbourhood'].iloc[i]}  ·  {usd(t['Predicted price'].iloc[i])}")
        base, contrib = core.explain(bundle, clean.iloc[[pick]])
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
        shown = top.head(10)
        exp = pd.DataFrame({"Factor": [f"{core.plain(c)} = {fmtv(clean.iloc[pick][c])}" for c in shown.index] + ["All other factors"],
                            "Effect": list(shown.values) + [top.iloc[10:].sum()]})
        exp["Direction"] = np.where(exp["Effect"] >= 0, "Raises the value", "Lowers the value")
        hover = alt.selection_point(on="pointerover", fields=["Factor"], empty=False)
        ch = alt.Chart(exp).mark_bar(cornerRadius=4).encode(
            x=alt.X("Effect:Q", title="Effect on the value (dollars)", axis=alt.Axis(format="$,.0f")),
            y=alt.Y("Factor:N", sort=list(exp["Factor"]), title=None),
            color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises the value", "Lowers the value"], range=[RED, BLUE])),
            opacity=alt.condition(hover, alt.value(1), alt.value(0.82)),
            tooltip=[alt.Tooltip("Factor:N"), alt.Tooltip("Effect:Q", format="$,.0f")]).add_params(hover).properties(height=380)
        st.altair_chart(styled(ch), width="stretch")
        r = t.iloc[pick]
        msg = (f"The model starts from the average value of all houses, <b>{usd(base)}</b>, adds the effect of each factor and "
               f"reaches <b>{usd(base + contrib.sum())}</b>.")
        if "Sale price" in t and not pd.isna(r["Sale price"]):
            msg += f" The recorded sale price is <b>{usd(r['Sale price'])}</b> ({r['Gap (%)']:+.1f} %)."
        if r["Reliability"] == "Check":
            msg += f" <b>Check:</b> {r['Reason']}."
        callout(msg + " These are links learned from past sales, not causes.", "amber" if r["Reliability"] == "Check" else "green")

# ============================================================================= DASHBOARD
def page_dash():
    hero("Step 4", "Property values at a glance",
         "Simple answers for decision-makers: where properties are worth the most, how values are spread, whether the "
         "estimates are close to real prices, and which properties to look at first.")
    clean, t, log = batch_table()
    if t is None:
        callout("No properties loaded yet. The dashboard shows only the properties you add on the <i>Add data</i> "
                "page (step 1). To see how it works, you can load 25 sample houses.", "amber")
        if st.button(":material/science: Try with 25 sample houses"):
            ss.raw_new = load_raw_reference().sample(25, random_state=7).drop(columns=["Order"]).reset_index(drop=True)
            ss.source = "sample houses"
            st.rerun()
        st.stop()
    t = t.rename(columns={"House": "Property", "Neighbourhood": "Area", "Predicted price": "Value"})
    word = "estimated value"

    with st.container(border=True):
        f1, f2 = st.columns([3, 2])
        areas = f1.multiselect(":material/location_on: Areas", sorted(t["Area"].unique()), placeholder="All areas")
        only_verify = f2.toggle(":material/flag: Only estimates to verify")
    d = t.copy()
    if areas:
        d = d[d["Area"].isin(areas)]
    if only_verify:
        d = d[d["Reliability"] == "Check"]
    if d.empty:
        callout("No property matches these choices.", "amber")
        st.stop()

    n_verify = int((d["Reliability"] == "Check").sum())
    cards([("Properties", f"{len(d):,}", f"in {d['Area'].nunique()} areas"),
           ("Typical value", usd(d["Value"].median()), "half are worth less, half more"),
           ("Total value", f"${d['Value'].sum() / 1e6:,.1f} million", f"sum of the {word}s"),
           ("To verify", f"{n_verify:,}", "estimates not to use without a check")])

    # 1. most expensive areas (areas unknown to the model are left out of the area charts)
    da = d[d["Known area"]]
    unknown = sorted(d.loc[~d["Known area"], "Area"].unique())
    if unknown:
        callout("Area(s) unknown to the model, left out of the area charts: <b>" + ", ".join(unknown) +
                "</b>. Their properties are still listed at the bottom, marked Check.", "amber")
    if da.empty:
        st.stop()
    by_area = da.groupby("Area").agg(Value=("Value", "median"), Properties=("Value", "size")).reset_index()
    top, low = by_area.loc[by_area["Value"].idxmax()], by_area.loc[by_area["Value"].idxmin()]
    section("1. Which areas are the most expensive?",
            "Typical value of a property in each area. Click an area to list its properties at the bottom of the page.")
    if len(by_area) > 1:
        callout(f"The most expensive area is <b>{top['Area']}</b>, where a typical property is worth <b>{usd(top['Value'])}</b>. "
                f"The cheapest is <b>{low['Area']}</b>, at <b>{usd(low['Value'])}</b>: "
                f"{top['Value'] / low['Value']:.1f} times less.", "green")
    sel = alt.selection_point(fields=["Area"], name="area")
    by_area["Label"] = by_area["Value"].map(lambda v: f"${v / 1000:,.0f}K")
    bars = alt.Chart(by_area).mark_bar(cornerRadius=4, height={"band": 0.7}).encode(
        y=alt.Y("Area:N", sort="-x", title=None),
        x=alt.X("Value:Q", title=None, axis=None),
        color=alt.condition(sel, alt.value(RED), alt.value("#E8CFCB")),
        tooltip=[alt.Tooltip("Area:N"), alt.Tooltip("Value:Q", title="Typical value", format="$,.0f"),
                 alt.Tooltip("Properties:Q")]).add_params(sel)
    text = alt.Chart(by_area).mark_text(align="left", dx=4, color=INK, font="Inter", fontSize=12).encode(
        y=alt.Y("Area:N", sort="-x"), x="Value:Q", text="Label:N")
    event = st.altair_chart(styled((bars + text).properties(height=max(200, 26 * len(by_area)))), width="stretch",
                            on_select="rerun", key="areachart")
    try:
        chosen = [p["Area"] for p in event.selection["area"]]
    except Exception:
        chosen = []

    # 2. price bands
    section("2. How many properties at each price?", f"Number of properties in each band of {word}.")
    step = 50_000 if d["Value"].max() > 250_000 else 25_000
    bands = (d["Value"] // step * step).astype(int)
    hist = bands.value_counts().sort_index().reset_index()
    hist.columns = ["From", "Properties"]
    hist["Band"] = hist["From"].map(lambda v: f"${v / 1000:,.0f}K to ${(v + step) / 1000:,.0f}K")
    biggest = hist.loc[hist["Properties"].idxmax()]
    callout(f"The most common band is <b>{biggest['Band']}</b>, with <b>{int(biggest['Properties']):,}</b> properties "
            f"({100 * biggest['Properties'] / len(d):.0f} %).", "green")
    hc = alt.Chart(hist).mark_bar(color=INK, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("Band:N", sort=list(hist["Band"]), title=None, axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("Properties:Q", title="Properties"),
        tooltip=["Band", "Properties"])
    st.altair_chart(styled(hc.properties(height=240)), width="stretch")

    # 3. estimates against real prices
    has_price = "Sale price" in d and d["Sale price"].notna().any()
    if has_price:
        p = d.dropna(subset=["Sale price"]).copy()
        gap = p["Gap (%)"].abs()
        p["Closeness"] = np.select([gap <= 10, gap <= 30], ["Close (within 10 %)", "Fairly close (10 to 30 %)"],
                                   "Far (over 30 %): to review")
        order = ["Close (within 10 %)", "Fairly close (10 to 30 %)", "Far (over 30 %): to review"]
        share = p["Closeness"].value_counts().reindex(order, fill_value=0).reset_index()
        share.columns = ["Closeness", "Properties"]
        share["Share"] = share["Properties"] / share["Properties"].sum()
        section("3. Are the estimates close to the real sale prices?",
                "Only for properties whose real sale price is in the file.")
        callout(f"<b>{100 * share['Share'].iloc[0]:.0f} %</b> of the estimates are within 10 % of the real price. "
                f"<b>{int(share['Properties'].iloc[2])}</b> sale(s) differ by more than 30 % and should be reviewed: "
                "possible typing error, sale between relatives or forced sale.",
                "green" if share["Properties"].iloc[2] == 0 else "amber")
        sc = alt.Chart(share).mark_bar(cornerRadius=4, height={"band": 0.6}).encode(
            y=alt.Y("Closeness:N", sort=order, title=None),
            x=alt.X("Properties:Q", title="Properties"),
            color=alt.Color("Closeness:N", scale=alt.Scale(domain=order, range=[OK, CHECK, RED]), legend=None),
            tooltip=["Closeness", "Properties", alt.Tooltip("Share:Q", format=".0%")])
        st.altair_chart(styled(sc.properties(height=150)), width="stretch")

        section("4. Is any area valued too high or too low?",
                f"Average difference between estimate and real price in each area. Green: fair. Red: valued too high (more than {FAIR_GAP} %). Blue: valued too low.")
        fair = p[p["Known area"]].groupby("Area")["Gap (%)"].agg(["mean", "size"]).reset_index()
        fair.columns = ["Area", "Difference (%)", "Sales"]
        fair["Verdict"] = np.select([fair["Difference (%)"] > FAIR_GAP, fair["Difference (%)"] < -FAIR_GAP],
                                    ["Valued too high", "Valued too low"], "Fair")
        flagged = fair[fair["Verdict"] != "Fair"]
        if len(flagged):
            callout("Areas to watch: " + ", ".join(f"<b>{r.Area}</b> ({r.Verdict.lower()}, {r._2:+.0f} %)"
                                                   for r in flagged.itertuples()) +
                    ". A whole area valued too high would pay too much tax; too low, too little.", "amber")
        else:
            callout(f"No area is valued more than {FAIR_GAP} % too high or too low on average.", "green")
        fc = alt.Chart(fair).mark_bar(cornerRadius=3).encode(
            y=alt.Y("Area:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
            x=alt.X("Difference (%):Q", title="Gap with real price (%)"),
            color=alt.Color("Verdict:N", scale=alt.Scale(domain=["Fair", "Valued too high", "Valued too low"],
                                                         range=[OK, RED, BLUE]),
                            legend=None),
            tooltip=["Area", alt.Tooltip("Difference (%):Q", format="+.1f"), "Sales", "Verdict"])
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MIST).encode(x="x:Q")
        st.altair_chart(styled((fc + zero).properties(height=max(200, 32 * len(fair)))), width="stretch")
    else:
        callout("Add a <code>SalePrice</code> column with real sale prices to see whether the estimates are close to real "
                "prices and whether any area is valued too high or too low.", "amber")

    # 5. properties to look at
    n = 5 if has_price else 3
    section(f"{n}. Properties" + (f" in {', '.join(chosen)}" if chosen else " to look at first"),
            "Estimates to verify and sales to review come first." + ("" if chosen else " Click an area above to list only its properties."))
    view = d[d["Area"].isin(chosen)] if chosen else d
    why = view["Reason"].replace("", np.nan)
    if "Sale check" in view:
        why = why.fillna(view["Sale check"].where(view["Sale check"] == "Review this sale"))
    view = view.assign(**{"What to do": np.where(why.notna(), "Check before use", "Can be used"),
                          "Why": why.fillna("")})
    view = (view.assign(_first=(view["What to do"] == "Check before use").astype(int))
            .sort_values(["_first", "Value"], ascending=[False, False]).drop(columns="_first"))
    cols = ["Property", "Area", "Value", "What to do", "Why", "Living area (sq ft)", "Quality", "Year built"]
    if has_price:
        cols.insert(3, "Sale price")
    st.dataframe(money(view[cols], ["Value", "Sale price"]).rename(columns={"Value": word.capitalize()}),
                 hide_index=True, width="stretch", height=330,
                 column_config={"Living area (sq ft)": st.column_config.NumberColumn(format="localized")})
    st.download_button(":material/download: Download this list", view[cols].to_csv(index=False), "ameslens_properties.csv")

# ============================================================================= UPDATE
def page_update():
    hero("Step 5", "Keep the model up to date",
         "Recorded sales with their real price can be added to the training data. The model is retrained with the same "
         "settings and compared with the current one.")
    clean, t, log = batch_table()
    if clean is None or "Sale price" not in t:
        callout("To update the model, add houses with a <code>SalePrice</code> column (real recorded sales) on the "
                "<i>Add data</i> page.", "amber")
    else:
        usable_mask = (t["Sale price"].notna() & (t["Sale price"] > 0) & (t["Living area (sq ft)"] <= 4000)
                       & (t["Sale check"] != "Review this sale")).values
        usable = clean[usable_mask]
        cards([("Sales in the batch", f"{int(t['Sale price'].notna().sum()):,}", "with a recorded price"),
               ("Usable for training", f"{len(usable):,}", "without sales to review or houses above 4,000 sq ft"),
               ("Current model", usd(bundle["rmse"]), f"typical error, {bundle['n_train']:,} sales")])
        callout("Sales marked <i>Review this sale</i> stay out until an agent confirms them, so that errors do not teach the model.")
        if ss.source == "sample houses":
            callout("These are the sample houses, which are already in the Ames data: retraining on them only shows how the "
                    "page works.", "amber")
        if st.button(":material/autorenew: Retrain the model with these sales", type="primary", disabled=len(usable) == 0):
            with st.spinner("Retraining the model..."):
                raw = load_reference()
                extra = usable if ss.added_rows is None else pd.concat([ss.added_rows, usable], ignore_index=True)
                nb_ = core.build(raw, extra)
                nb_["rmse"], nb_["n_train"] = core.holdout_error(raw, extra)
                nb_["version"] = f"Updated model (+{len(extra):,} sales)"
                old = bundle["rmse"]
                ss.bundle, ss.added_rows = nb_, extra
            st.success(f"Model retrained on {nb_['n_train']:,} sales. Typical error: {usd(old)} before, {usd(nb_['rmse'])} after.")
        if ss.added_rows is not None:
            section("Keep these sales for next time")
            st.markdown("The update lasts for this session. To make it permanent, download the file below and put it in "
                        "the `data` folder of the app under the name `added_sales.csv`.")
            keep = ss.added_rows.drop(columns=core.HELPERS, errors="ignore")
            c1, c2 = st.columns(2)
            c1.download_button(":material/download: Download added_sales.csv", keep.to_csv(index=False), "added_sales.csv",
                               type="primary", width="stretch")
            if c2.button(":material/undo: Go back to the base model", width="stretch"):
                ss.bundle, ss.added_rows = None, None
                st.rerun()


nav = st.navigation([
    st.Page(page_guide, title="User guide", icon=":material/menu_book:", url_path="guide", default=True),
    st.Page(page_add, title="Add data", icon=":material/upload_file:", url_path="add-data"),
    st.Page(page_clean, title="Data cleaning", icon=":material/cleaning_services:", url_path="cleaning"),
    st.Page(page_predict, title="Predictions", icon=":material/query_stats:", url_path="predictions"),
    st.Page(page_dash, title="Decision dashboard", icon=":material/space_dashboard:", url_path="dashboard"),
    st.Page(page_update, title="Update the model", icon=":material/model_training:", url_path="update"),
])

# On phones, close the menu after a page is chosen so the page is visible.
NAV_JS = """<script>
const doc = window.parent.document;
if (!window.parent.__alNav) {
  window.parent.__alNav = true;
  doc.addEventListener("click", (e) => {
    const link = e.target.closest('[data-testid="stSidebarNav"] a');
    if (!link || window.parent.innerWidth > 768) return;
    setTimeout(() => {
      const btn = doc.querySelector('[data-testid="stSidebarCollapseButton"] button');
      if (btn) btn.click();
    }, 250);
  }, true);
}
</script>"""
with st.container(key="al_js"):
    if hasattr(st, "iframe"):
        st.iframe(NAV_JS, height=1)
    else:
        import streamlit.components.v1 as components
        components.html(NAV_JS, height=0)

nav.run()
