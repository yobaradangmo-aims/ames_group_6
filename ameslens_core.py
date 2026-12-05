"""AmesLens core: data cleaning, model training, prediction and explanation.

The cleaning follows the Group 6 notebook (Section 4). The statistics used to fill
missing values are learned on the reference data (the Ames Housing data) and then
applied unchanged to any new data, so that new houses are treated like the training houses.
"""

import re

import numpy as np
import pandas as pd
import xgboost as xgb
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, train_test_split

SEED = 42

# NA means "the house does not have it" for these columns (data documentation)
CAT_ABSENT = ["Pool_QC", "Misc_Feature", "Alley", "Fence", "Fireplace_Qu", "Mas_Vnr_Type",
              "Garage_Type", "Garage_Finish", "Garage_Qual", "Garage_Cond",
              "Bsmt_Qual", "Bsmt_Cond", "Bsmt_Exposure", "BsmtFin_Type_1", "BsmtFin_Type_2"]
NUM_ZERO = ["Mas_Vnr_Area", "BsmtFin_SF_1", "BsmtFin_SF_2", "Bsmt_Unf_SF", "Total_Bsmt_SF",
            "Bsmt_Full_Bath", "Bsmt_Half_Bath", "Garage_Cars", "Garage_Area"]
DROP = ["Order", "PID", "Garage_Yr_Blt"]
TARGET = "SalePrice"

# Tuned parameters of the XGBoost regression, best test RMSE of the project (notebook, Section 6.3)
MODEL_PARAMS = dict(n_estimators=500, learning_rate=0.05, max_depth=3, subsample=0.8,
                    tree_method="hist", enable_categorical=True, random_state=SEED, n_jobs=2)

# Fields asked in the one-house form, with a plain label
KEY_FIELDS = {
    "Neighborhood": "Neighbourhood",
    "Gr_Liv_Area": "Living area above ground (sq ft)",
    "Overall_Qual": "Overall quality grade (1 to 10)",
    "Overall_Cond": "Overall condition grade (1 to 10)",
    "Year_Built": "Year built",
    "Year_Remod_Add": "Year of last renovation (same as year built if none)",
    "Total_Bsmt_SF": "Total basement area (sq ft, 0 if none)",
    "BsmtFin_SF_1": "Finished basement area (sq ft)",
    "1st_Flr_SF": "First floor area (sq ft)",
    "2nd_Flr_SF": "Second floor area (sq ft, 0 if none)",
    "Garage_Cars": "Garage size (number of cars)",
    "Lot_Area": "Lot area (sq ft)",
    "Full_Bath": "Full bathrooms",
    "Bedroom_AbvGr": "Bedrooms above ground",
    "Kitchen_Qual": "Kitchen quality (Ex, Gd, TA, Fa, Po)",
    "Fireplaces": "Number of fireplaces",
}

PLAIN = {
    "Overall_Qual": "Overall quality", "Gr_Liv_Area": "Living area", "Neighborhood": "Neighbourhood",
    "BsmtFin_SF_1": "Finished basement", "1st_Flr_SF": "First floor area", "2nd_Flr_SF": "Second floor area",
    "Total_Bsmt_SF": "Basement area", "Year_Remod_Add": "Year built or renovated", "Year_Built": "Year built",
    "Garage_Cars": "Garage size", "Garage_Area": "Garage area", "Lot_Area": "Lot area",
    "Kitchen_Qual": "Kitchen quality", "Overall_Cond": "Overall condition", "Bsmt_Exposure": "Basement exposure",
    "Bsmt_Qual": "Basement height", "Exter_Qual": "Exterior quality", "Fireplaces": "Fireplaces",
    "Full_Bath": "Full bathrooms", "Bedroom_AbvGr": "Bedrooms", "Wood_Deck_SF": "Wood deck",
    "Lot_Config": "Lot configuration", "MS_Zoning": "Zoning", "Sale_Condition": "Sale condition",
    "Central_Air": "Central air", "Functional": "Home functionality", "Screen_Porch": "Screened porch",
}


NB_NAMES = {"NAmes": "North Ames", "CollgCr": "College Creek", "OldTown": "Old Town", "Edwards": "Edwards",
            "Somerst": "Somerset", "NridgHt": "Northridge Heights", "Gilbert": "Gilbert", "Sawyer": "Sawyer",
            "NWAmes": "Northwest Ames", "SawyerW": "Sawyer West", "Mitchel": "Mitchell", "BrkSide": "Brookside",
            "Crawfor": "Crawford", "IDOTRR": "Iowa DOT and Rail Road", "Timber": "Timberland", "NoRidge": "Northridge",
            "StoneBr": "Stone Brook", "SWISU": "South and West of ISU", "ClearCr": "Clear Creek",
            "MeadowV": "Meadow Village", "BrDale": "Briardale", "Blmngtn": "Bloomington Heights", "Veenker": "Veenker",
            "NPkVill": "Northpark Villa", "Blueste": "Bluestem", "Greens": "Greens", "GrnHill": "Green Hills",
            "Landmrk": "Landmark"}


def nb_name(code):
    return NB_NAMES.get(str(code), str(code))


def plain(col):
    return PLAIN.get(col, col.replace("_", " "))


ALIASES = {"neighbourhood": "Neighborhood", "id": "PID", "parcelid": "PID", "price": "SalePrice",
           "saleprice": "SalePrice", "livingarea": "Gr_Liv_Area"}
HELPERS = ["_house_id", "_filled_columns", "_missing_key_fields", "_imputed_keys"]


def _key(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def normalise_columns(df, known=None):
    """Same column names as the notebook: spaces and slashes become underscores.
    With `known`, names are matched whatever their spelling: 'Gr Liv Area', 'GrLivArea' (Kaggle) and
    'gr_liv_area' all become 'Gr_Liv_Area'."""
    df = df.copy()
    df.columns = (df.columns.astype(str).str.strip().str.replace(" ", "_").str.replace("/", "_"))
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    if known is not None:
        canon = {_key(k): k for k in known}
        canon.update({k: v for k, v in ALIASES.items()})
        df = df.rename(columns={c: canon[_key(c)] for c in df.columns if _key(c) in canon})
        df = df.loc[:, ~df.columns.duplicated()]
    return df


def to_number(series):
    """'$1,500', ' 1 500 ', '1500.0' become 1500; anything else becomes missing."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    txt = series.astype(str).str.replace("\u00a0", "", regex=False).str.strip().str.replace(r"[\s$,]", "", regex=True)
    txt = txt.replace({"": None, "nan": None, "NaN": None, "NA": None, "None": None, "-": None})
    return pd.to_numeric(txt, errors="coerce")


# Values outside these limits are impossible and treated as missing
VALID = {"Overall_Qual": (1, 10), "Overall_Cond": (1, 10), "Mo_Sold": (1, 12), "Year_Built": (1800, 2030),
         "Year_Remod_Add": (1800, 2030), "Yr_Sold": (1990, 2030), "Gr_Liv_Area": (100, 20000), "Lot_Area": (100, 1_000_000)}


class Preprocessor:
    """Learns filling values on the reference data, then cleans any table the same way."""

    def fit(self, ref):
        ref = normalise_columns(ref)
        ref = ref.drop(columns=[c for c in DROP if c in ref.columns])
        if "MS_SubClass" in ref:
            ref["MS_SubClass"] = ref["MS_SubClass"].astype(str)
        for c in ref.columns:
            if not pd.api.types.is_numeric_dtype(ref[c]):
                ref[c] = ref[c].where(ref[c].isna(), ref[c].astype(str).str.strip())
        ref[CAT_ABSENT] = ref[CAT_ABSENT].fillna("Absent")
        ref[NUM_ZERO] = ref[NUM_ZERO].fillna(0)
        self.features = [c for c in ref.columns if c != TARGET]
        self.num = [c for c in self.features if pd.api.types.is_numeric_dtype(ref[c])]
        self.cat = [c for c in self.features if c not in self.num]
        self.medians = ref[self.num].median()
        self.modes = ref[self.cat].mode().iloc[0]
        self.lot_by_nb = ref.groupby("Neighborhood")["Lot_Frontage"].median()
        bs, gr = ref["Bsmt_Qual"] != "Absent", ref["Garage_Type"] != "Absent"
        self.part_modes = {c: ref.loc[p & (ref[c] != "Absent"), c].mode()[0] for c, p in
                           [("Bsmt_Exposure", bs), ("BsmtFin_Type_2", bs), ("Garage_Finish", gr),
                            ("Garage_Qual", gr), ("Garage_Cond", gr)]}
        self.vnr_mode = ref.loc[ref["Mas_Vnr_Type"] != "Absent", "Mas_Vnr_Type"].mode()[0]
        self.levels_ci = {c: {str(v).lower(): str(v) for v in ref[c].dropna().unique()} for c in self.cat}
        # numbers read as text in the reference (none expected) are ignored here
        return self

    def transform(self, df):
        """Return the cleaned table and a list of (step, rows or columns affected, detail)."""
        log = []
        n_in = len(df)
        before_names = list(df.columns)
        df = normalise_columns(df, known=self.features + [TARGET] + DROP)
        renamed = sum(1 for a, b in zip(before_names, df.columns) if str(a).strip() != b and str(a).strip().replace(" ", "_").replace("/", "_") != b)
        if renamed:
            log.append(("Column names written another way recognised (for example GrLivArea or Neighbourhood)", renamed, ""))
        known_cols = [c for c in df.columns if c in self.features + [TARGET] + DROP]
        ignored = [c for c in df.columns if c not in known_cols]
        if ignored:
            log.append(("Columns not used by the model, ignored", len(ignored), ", ".join(map(str, ignored[:10]))))
        # house identifier kept aside before any row is removed
        ids = df["PID"].map(lambda v: str(int(v)) if isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v)
                            and float(v).is_integer() else str(v)) if "PID" in df.columns else pd.Series([f"House {i + 1}" for i in range(len(df))], index=df.index)
        df = df[known_cols].copy()
        df["_house_id"] = ids.values
        empty = df.drop(columns=["_house_id"]).isna().all(axis=1)
        if empty.any():
            df = df[~empty]
            log.append(("Empty rows removed", int(empty.sum()), ""))
        dup = df.drop(columns=["_house_id"]).duplicated()
        if dup.any():
            df = df[~dup]
            log.append(("Duplicated rows removed (same house entered twice)", int(dup.sum()), ""))
        n0 = len(df)
        dropped = [c for c in DROP if c in df.columns]
        df = df.drop(columns=dropped)
        if dropped:
            log.append(("Identifiers and unused columns removed", len(dropped), ", ".join(dropped)))

        missing_cols = [c for c in self.features if c not in df.columns]
        for c in missing_cols:
            df[c] = np.nan
        df["_filled_columns"] = len(missing_cols)
        df["_missing_key_fields"] = sum(c in missing_cols for c in KEY_FIELDS)
        if missing_cols:
            log.append(("Columns not provided, filled with typical Ames values", len(missing_cols),
                        ", ".join(missing_cols[:12]) + (" ..." if len(missing_cols) > 12 else "")))

        invalid = pd.DataFrame(False, index=df.index, columns=self.num)
        for c in self.num + ([TARGET] if TARGET in df.columns else []):
            before = df[c].notna()
            df[c] = to_number(df[c])
            bad = int((before & df[c].isna()).sum())
            if bad:
                log.append((f"Unreadable values in {c} treated as missing", bad, "text where a number was expected"))
                if c in invalid:
                    invalid[c] |= before & df[c].isna()
            neg = df[c] < 0
            if neg.any():
                df.loc[neg, c] = np.nan
                log.append((f"Negative values in {c} treated as missing", int(neg.sum()), ""))
                if c in invalid:
                    invalid[c] |= neg
            if c in VALID:
                lo, hi = VALID[c]
                out = df[c].notna() & ~df[c].between(lo, hi)
                if out.any():
                    df.loc[out, c] = np.nan
                    log.append((f"Impossible values in {c} treated as missing", int(out.sum()), f"allowed range {lo} to {hi}"))
                    invalid[c] |= out
        for c in self.cat:
            df[c] = df[c].astype(object)
            df[c] = df[c].where(df[c].isna(), df[c].astype(str).str.strip())
            df.loc[df[c].isin(["", "nan", "NaN", "None"]), c] = np.nan
            if c in self.levels_ci and df[c].notna().any():
                low = df[c].dropna().astype(str).str.lower()
                fixed = low.map(self.levels_ci[c])
                change = fixed.notna() & (fixed != df.loc[low.index, c])
                if change.any():
                    df.loc[change[change].index, c] = fixed[change]
                    log.append((f"Spelling of {c} values harmonised (case, spaces)", int(change.sum()), ""))
        if "MS_SubClass" in df:
            df["MS_SubClass"] = df["MS_SubClass"].where(df["MS_SubClass"].isna(),
                                                        df["MS_SubClass"].astype(str).str.replace(r"\.0$", "", regex=True))

        provided = [c for c in CAT_ABSENT if c not in missing_cols]
        n_abs = int(df[provided].isna().sum().sum())
        has_bsmt = df["Bsmt_Qual"].notna() if "Bsmt_Qual" not in missing_cols else pd.Series(False, index=df.index)
        has_gar = df["Garage_Type"].notna() if "Garage_Type" not in missing_cols else pd.Series(False, index=df.index)
        df[provided] = df[provided].fillna("Absent")
        if n_abs:
            log.append(("Empty cells meaning 'no such feature' set to Absent", n_abs, "pool, garage, basement, fence..."))
        provided_zero = [c for c in NUM_ZERO if c not in missing_cols]
        n_zero = int((df[provided_zero].isna() & ~invalid[provided_zero]).sum().sum())
        df[provided_zero] = df[provided_zero].fillna(0).mask(invalid[provided_zero])
        if n_zero:
            log.append(("Empty areas or counts of absent features set to 0", n_zero, ""))

        for c, present in [("Bsmt_Exposure", has_bsmt), ("BsmtFin_Type_2", has_bsmt), ("Garage_Finish", has_gar),
                           ("Garage_Qual", has_gar), ("Garage_Cond", has_gar)]:
            if c in missing_cols:
                continue
            bad = present & (df[c] == "Absent")
            if bad.any():
                df.loc[bad, c] = self.part_modes[c]
                log.append((f"{c} missing although the feature exists: most frequent value", int(bad.sum()), self.part_modes[c]))

        if "Lot_Frontage" not in missing_cols:
            miss = df["Lot_Frontage"].isna()
            if miss.any():
                df.loc[miss, "Lot_Frontage"] = df.loc[miss, "Neighborhood"].map(self.lot_by_nb)
                log.append(("Lot frontage imputed with the neighbourhood median", int(miss.sum()), ""))

        no_type = (df["Mas_Vnr_Type"] == "Absent") & (df["Mas_Vnr_Area"] > 0)
        no_area = (df["Mas_Vnr_Type"] != "Absent") & (df["Mas_Vnr_Area"] == 0)
        if no_type.any() or no_area.any():
            tiny = no_type & (df["Mas_Vnr_Area"] <= 1)
            df.loc[tiny, "Mas_Vnr_Area"] = 0
            df.loc[no_type & ~tiny, "Mas_Vnr_Type"] = self.vnr_mode
            df.loc[no_area, "Mas_Vnr_Type"] = "Absent"
            log.append(("Masonry veneer type and area made consistent", int(no_type.sum() + no_area.sum()), ""))

        bad = df["Year_Remod_Add"].notna() & df["Year_Built"].notna() & (df["Year_Remod_Add"] < df["Year_Built"])
        if bad.any():
            df.loc[bad, "Year_Remod_Add"] = df.loc[bad, "Year_Built"]
            log.append(("Renovation year before construction year: set to construction year", int(bad.sum()), ""))

        given_keys = [k for k in KEY_FIELDS if k not in missing_cols]
        gk_num = [k for k in given_keys if k in invalid]
        flags = df[given_keys].isna()
        flags[gk_num] = flags[gk_num] | invalid[gk_num]
        df["_imputed_keys"] = flags.apply(
            lambda r: ", ".join(plain(k) for k, v in r.items() if v), axis=1) if given_keys else ""
        n_num = int(df[self.num].isna().sum().sum())
        df[self.num] = df[self.num].fillna(self.medians)
        n_cat = int(df[self.cat].isna().sum().sum())
        df[self.cat] = df[self.cat].fillna(self.modes)
        if n_num + n_cat:
            log.append(("Other empty cells filled with the typical Ames value (median or most frequent)", n_num + n_cat, ""))

        if TARGET in df.columns:
            bad = df[TARGET].notna() & (df[TARGET] < 1000)
            if bad.any():
                df.loc[bad, TARGET] = np.nan
                log.append(("Sale prices below 1,000 dollars ignored", int(bad.sum()), ""))
        log.insert(0, ("Rows received", n_in, f"{n0} kept"))
        return df, log

    def as_model_input(self, df, levels):
        X = df[self.features].copy()
        for c in self.cat:
            X[c] = pd.Categorical(X[c], categories=levels[c])
        return X


def reference_data(path):
    raw = pd.read_csv(path)
    raw = normalise_columns(raw)
    return raw


def build(raw_ref, extra=None):
    """Fit the cleaning on the reference data, clean it, remove houses above 4,000 sq ft, train the model."""
    pre = Preprocessor().fit(raw_ref)
    ref, _ = pre.transform(raw_ref)
    ref = ref[ref["Gr_Liv_Area"] <= 4000]
    if extra is not None and len(extra):
        ref = pd.concat([ref, extra[ref.columns]], ignore_index=True)
    levels = {c: sorted(ref[c].astype(str).unique()) for c in pre.cat}
    ranges = ref[pre.num].quantile([0.0, 1.0]).T
    ranges.columns = ["min", "max"]
    X = pre.as_model_input(ref, levels)
    y = ref[TARGET]
    model = XGBRegressor(**MODEL_PARAMS).fit(X, y)
    return dict(pre=pre, ref=ref, levels=levels, ranges=ranges, model=model)


def holdout_error(raw_ref, extra=None):
    """RMSE of the model on 20 % of the houses kept aside (same split rule as the notebook)."""
    pre = Preprocessor().fit(raw_ref)
    ref, _ = pre.transform(raw_ref)
    ref = ref[ref["Gr_Liv_Area"] <= 4000]
    if extra is not None and len(extra):
        ref = pd.concat([ref, extra[ref.columns]], ignore_index=True)
    levels = {c: sorted(ref[c].astype(str).unique()) for c in pre.cat}
    X, y = pre.as_model_input(ref, levels), ref[TARGET]
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.2, stratify=pd.qcut(y, 10, labels=False), random_state=SEED)
    pred = XGBRegressor(**MODEL_PARAMS).fit(Xa, ya).predict(Xb)
    return float(np.sqrt(np.mean((pred - yb) ** 2))), len(ref)


def predict(bundle, clean):
    """Predicted price, reliability flag and reasons for each row."""
    pre, model, ranges, levels = bundle["pre"], bundle["model"], bundle["ranges"], bundle["levels"]
    X = pre.as_model_input(clean, levels)
    price = model.predict(X)
    reasons = []
    key_num = ["Gr_Liv_Area", "Total_Bsmt_SF", "Lot_Area", "Year_Built", "Overall_Qual", "Garage_Cars"]
    for i, row in clean.reset_index(drop=True).iterrows():
        r = []
        for c in key_num:
            lo, hi = ranges.loc[c, "min"], ranges.loc[c, "max"]
            if row[c] > hi:
                r.append(f"{plain(c)} above anything seen in training ({row[c]:,.0f} > {hi:,.0f})")
            elif row[c] < lo:
                r.append(f"{plain(c)} below anything seen in training ({row[c]:,.0f} < {lo:,.0f})")
        unknown = [c for c in pre.cat if str(row[c]) not in levels[c]]
        if unknown:
            r.append("Unknown category in " + ", ".join(plain(c) for c in unknown[:4]))
        if row.get("_imputed_keys", ""):
            r.append(f"{row['_imputed_keys']} missing or invalid in the file, replaced by a typical value")
        if row["_missing_key_fields"] > 3:
            r.append(f"{int(row['_missing_key_fields'])} of the {len(KEY_FIELDS)} key fields were not provided")
        reasons.append("; ".join(r))
    out = pd.DataFrame({"predicted_price": np.round(price, -2), "reliability": ["Check" if r else "OK" for r in reasons],
                        "reason": reasons}, index=clean.index)
    if TARGET in clean.columns:
        out["sale_price"] = clean[TARGET]
        gap = (out["predicted_price"] - out["sale_price"]) / out["sale_price"]
        out["gap_percent"] = (100 * gap).round(1)
        out["sale_flag"] = np.where(gap.abs() > 0.30, "Review this sale", np.where(out["sale_price"].isna(), "", "Normal"))
    return out


def explain(bundle, clean_row):
    """Contribution of each predictor to one prediction (TreeSHAP, computed by XGBoost)."""
    pre, model, levels = bundle["pre"], bundle["model"], bundle["levels"]
    X = pre.as_model_input(clean_row, levels)
    contrib = model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)[0]
    base = float(contrib[-1])
    s = pd.Series(contrib[:-1], index=pre.features)
    return base, s
