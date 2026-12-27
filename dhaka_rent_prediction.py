# Dhaka apartment rent prediction
# Data: Kaggle dataset "House Rent in Dhaka City" by taeefnajib (CC BY-NC 4.0),
# scraped from bproperty.com. Run it in a Kaggle notebook with that dataset attached.

import numpy as np
import pandas as pd
from category_encoders import MEstimateEncoder
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

# ---------- 1. Load and clean ----------
df = pd.read_csv("/kaggle/input/datasets/taeefnajib/house-rent-in-dhaka-city/houserentdhaka.csv")
df = df.drop(columns="Unnamed: 0")

# Price is text like "20 Thousand" and Area is text like "1,600 sqft"
units = {"Thousand": 1_000, "Lakh": 100_000}
num = df["Price"].str.split().str[0].str.replace(",", "").astype(float)
df["rent"] = num * df["Price"].str.split().str[-1].map(units)
df["area_sqft"] = df["Area"].str.replace(",", "").str.replace("sqft", "").str.strip().astype(float)

# Location looks like "Block D, Section 12, Mirpur, Dhaka":
# neighbourhood = the part before "Dhaka", sub_area = the first part
parts = df["Location"].str.split(",").apply(lambda p: [x.strip() for x in p])
df["neighbourhood"] = parts.apply(lambda p: p[-2] if len(p) >= 2 else p[0])
df["sub_area"] = parts.str[0]

# Nearly half of the rows (13,541 of 28,800) are exact duplicates
df = df.drop_duplicates(subset=["Location", "Area", "Bed", "Bath", "Price"]).reset_index(drop=True)

# Drop rows whose rent per sqft is over 5x above or below their neighbourhood's median
rent_per_sqft = df["rent"] / df["area_sqft"]
ratio = rent_per_sqft / rent_per_sqft.groupby(df["neighbourhood"]).transform("median")
df = df[(ratio <= 5) & (ratio >= 0.2)].reset_index(drop=True)

# Group rare neighbourhoods (under 30 listings) into "Other"
counts = df["neighbourhood"].value_counts()
df.loc[df["neighbourhood"].isin(counts[counts < 30].index), "neighbourhood"] = "Other"

# ---------- 2. Split (the test set stays locked until the end) ----------
features = ["neighbourhood", "sub_area", "area_sqft", "Bed", "Bath"]
X, y = df[features], df["rent"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
cv = KFold(5, shuffle=True, random_state=0)

# ---------- 3. Baseline: median rent of the neighbourhood ----------
maes, pcts = [], []
for tr, va in cv.split(X_train):
    med = y_train.iloc[tr].groupby(X_train["neighbourhood"].iloc[tr]).median()
    pred = X_train["neighbourhood"].iloc[va].map(med).fillna(y_train.iloc[tr].median())
    true = y_train.iloc[va]
    maes.append(mean_absolute_error(true, pred))
    pcts.append((abs(true - pred) / true).median())
print("Baseline CV:", round(np.mean(maes)), "taka,", round(100 * np.mean(pcts), 1), "% median error")

# ---------- 4. Models ----------
def add_features(X):
    X = X.copy()
    X["area_per_bed"] = X["area_sqft"] / X["Bed"]
    X["bath_per_bed"] = X["Bath"] / X["Bed"]
    X["total_rooms"] = X["Bed"] + X["Bath"]
    return X

X_train_fe, X_test_fe = add_features(X_train), add_features(X_test)
basic_num = ["area_sqft", "Bed", "Bath"]
fe_num = basic_num + ["area_per_bed", "bath_per_bed", "total_rooms"]

def make_model(estimator, num_cols, use_sub=True):
    # the target encoder sits inside the pipeline, so it is fit on training folds only
    parts = [
        ("hood", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["neighbourhood"]),
        ("num", "passthrough", num_cols),
    ]
    if use_sub:
        parts.append(("sub", MEstimateEncoder(m=5), ["sub_area"]))
    pipe = Pipeline([("pre", ColumnTransformer(parts)), ("model", estimator)])
    # predict log(rent) because rents are heavily skewed
    return TransformedTargetRegressor(pipe, func=np.log1p, inverse_func=np.expm1)

def evaluate(name, model, cv=cv, groups=None):
    pred = cross_val_predict(model, X_train_fe, y_train, cv=cv, groups=groups)
    mae = mean_absolute_error(y_train, pred)
    pct = (abs(y_train - pred) / y_train).median()
    print(f"{name}: MAE {mae:,.0f} taka | median % error {100 * pct:.1f}%")

xgb = lambda: XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=5,
                           subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=-1)
rf = lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1)

evaluate("XGBoost, basic features", make_model(xgb(), basic_num))
evaluate("XGBoost + engineered features", make_model(xgb(), fe_num))
evaluate("Random forest + engineered features", make_model(rf(), fe_num))
evaluate("XGBoost, no sub_area", make_model(xgb(), basic_num, use_sub=False))
evaluate("XGBoost, unseen sub-areas", make_model(xgb(), basic_num),
         cv=GroupKFold(5), groups=X_train["sub_area"])

# ---------- 5. Final model, scored once on the test set ----------
final = make_model(xgb(), basic_num)
final.fit(X_train_fe, y_train)
pred = final.predict(X_test_fe)
pct = abs(y_test - pred) / y_test
print(f"TEST: MAE {mean_absolute_error(y_test, pred):,.0f} taka | "
      f"median % error {100 * pct.median():.1f}% | within 20%: {100 * (pct <= 0.2).mean():.0f}%")

def estimate_rent(neighbourhood, sub_area, area_sqft, beds, baths):
    row = add_features(pd.DataFrame([{"neighbourhood": neighbourhood, "sub_area": sub_area,
                                      "area_sqft": area_sqft, "Bed": beds, "Bath": baths}]))
    return round(float(final.predict(row)[0]), -2)

print(estimate_rent("Mirpur", "Block D", 900, 2, 2))
print(estimate_rent("Gulshan", "Gulshan 1", 2200, 3, 3))
