# =========================================
# KC HOUSE PRICE PREDICTION – STACKING MODEL
# (FINAL CLEAN VERSION – NO WARNINGS)
# =========================================

import streamlit as st
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier

# =========================================
# APP CONFIG
# =========================================
st.set_page_config(page_title="KC House Price Prediction", layout="wide")

st.title("🏠 KC House Price Prediction – Stacking Model")
st.write(
    "Predict whether a house price is **High** or **Low** using a "
    "**Stacking Ensemble Machine Learning model**."
)

# =========================================
# LOAD DATASET
# =========================================
@st.cache_data
def load_data():
    return pd.read_csv("kc_house_data.csv")

df = load_data()

# =========================================
# DATA PREPROCESSING
# =========================================

# Convert price to binary target
df['price_binary'] = (df['price'] > df['price'].median()).astype(int)

# 🔹 Reduced & optimized features (8)
feature_cols = [
    'bedrooms',
    'bathrooms',
    'sqft_living',
    'floors',
    'waterfront',
    'grade',
    'yr_built',
    'sqft_living15'
]

X = df[feature_cols]
y = df['price_binary']

# =========================================
# TRAIN-TEST SPLIT & SCALING
# =========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================================
# BASE MODELS
# =========================================
lr = LogisticRegression(max_iter=1000)
dt = DecisionTreeClassifier(random_state=42)
knn = KNeighborsClassifier(n_neighbors=5)
rf = RandomForestClassifier(n_estimators=100, random_state=42)

for model in [lr, dt, knn, rf]:
    model.fit(X_train_scaled, y_train)

# =========================================
# STACKING MODEL
# =========================================
stacking_model = StackingClassifier(
    estimators=[
        ('lr', lr),
        ('dt', dt),
        ('knn', knn),
        ('rf', rf)
    ],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5
)

stacking_model.fit(X_train_scaled, y_train)

# =========================================
# SIDEBAR INPUTS (ONLY REQUIRED 8)
# =========================================
st.sidebar.header("📝 House Details")

bedrooms = st.sidebar.number_input("Bedrooms", min_value=0)
bathrooms = st.sidebar.number_input("Bathrooms", min_value=0.0)
sqft_living = st.sidebar.number_input("Sqft Living", min_value=0)
floors = st.sidebar.number_input("Floors", min_value=0.0)
waterfront = st.sidebar.selectbox("Waterfront (0 = No, 1 = Yes)", [0, 1])
grade = st.sidebar.number_input("Grade", min_value=1)
yr_built = st.sidebar.number_input("Year Built", min_value=1800)
sqft_living15 = st.sidebar.number_input("Sqft Living (Nearby Houses)", min_value=0)

# Convert input to DataFrame (FIXES WARNING)
input_df = pd.DataFrame(
    [[
        bedrooms,
        bathrooms,
        sqft_living,
        floors,
        waterfront,
        grade,
        yr_built,
        sqft_living15
    ]],
    columns=feature_cols
)

input_scaled = scaler.transform(input_df)

# =========================================
# PREDICTION
# =========================================
if st.button("🔍 Predict House Price Category"):

    final_pred = stacking_model.predict(input_scaled)[0]
    confidence = stacking_model.predict_proba(input_scaled)[0][final_pred] * 100

    if final_pred == 1:
        st.success("💰 High Price House")
    else:
        st.error("🏷️ Low Price House")

    st.write(f"📈 Confidence Score: **{confidence:.2f}%**")

    # =====================================
    # BUSINESS EXPLANATION
    # =====================================
    st.subheader("📘 Business Explanation")

    if final_pred == 1:
        st.info(
            "Based on property size, quality, age, and neighborhood trends, "
            "the house is expected to have a **high market value**."
        )
    else:
        st.warning(
            "Based on property size, quality, age, and neighborhood trends, "
            "the house is expected to have a **lower market value**."
        )
