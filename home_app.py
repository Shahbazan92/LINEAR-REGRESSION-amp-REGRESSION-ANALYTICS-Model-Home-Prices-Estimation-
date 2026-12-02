import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.base import BaseEstimator, TransformerMixin

# 1. Feature Engineering class definition matches the training notebook
class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["HouseAge"] = X["YrSold"] - X["YearBuilt"]
        X["TotalArea"] = X["GrLivArea"] + X["TotalBsmtSF"]
        X["TotalBathrooms"] = (
            X["FullBath"]
            + 0.5 * X["HalfBath"]
            + X["BsmtFullBath"]
            + 0.5 * X["BsmtHalfBath"]
        )
        return X

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction System")
st.write("Enter property details below to estimate the selling price of your house.")

# Load saved model package
@st.cache_resource
def load_model():
    return joblib.load("house_price_model.pkl")

try:
    package = load_model()
    model = package["model"]
    feature_columns = package["feature_columns"]
    numeric_defaults = package["numeric_defaults"]
    categorical_defaults = package["categorical_defaults"]
    category_options = package["category_options"]
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

input_data = {}
# Initialize inputs with training defaults
for col in feature_columns:
    if col in numeric_defaults:
        input_data[col] = numeric_defaults[col]
    elif col in categorical_defaults:
        input_data[col] = categorical_defaults[col]

with st.form("property_form"):
    st.subheader("Property Information")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Basic Information")
        if "MSSubClass" in feature_columns:
            input_data["MSSubClass"] = st.number_input("MSSubClass (Dwelling Type Code)", min_value=20, max_value=190, value=int(numeric_defaults.get("MSSubClass", 20)))
        if "OverallQual" in feature_columns:
            input_data["OverallQual"] = st.slider("Overall Quality", min_value=1, max_value=10, value=int(numeric_defaults.get("OverallQual", 6)))
        if "YearBuilt" in feature_columns:
            input_data["YearBuilt"] = st.number_input("Year Built", min_value=1800, max_value=2026, value=int(numeric_defaults.get("YearBuilt", 1972)))
        if "GrLivArea" in feature_columns:
            input_data["GrLivArea"] = st.number_input("Living Area (sq ft)", min_value=100, max_value=10000, value=int(numeric_defaults.get("GrLivArea", 1400)))
        if "LotArea" in feature_columns:
            input_data["LotArea"] = st.number_input("Lot Area (sq ft)", min_value=100, max_value=100000, value=int(numeric_defaults.get("LotArea", 9600)))
        if "Neighborhood" in feature_columns:
            options = category_options["Neighborhood"]
            default = categorical_defaults["Neighborhood"]
            input_data["Neighborhood"] = st.selectbox("Neighborhood", options, index=options.index(default) if default in options else 0)
            
    with col2:
        st.markdown("### House Features")
        if "BedroomAbvGr" in feature_columns:
            input_data["BedroomAbvGr"] = st.number_input("Bedrooms", min_value=0, max_value=15, value=int(numeric_defaults.get("BedroomAbvGr", 3)))
        if "FullBath" in feature_columns:
            input_data["FullBath"] = st.number_input("Full Bathrooms", min_value=0, max_value=10, value=int(numeric_defaults.get("FullBath", 2)))
        if "HalfBath" in feature_columns:
            input_data["HalfBath"] = st.number_input("Half Bathrooms", min_value=0, max_value=10, value=int(numeric_defaults.get("HalfBath", 0)))
        if "GarageCars" in feature_columns:
            input_data["GarageCars"] = st.number_input("Garage Capacity (Cars)", min_value=0, max_value=10, value=int(numeric_defaults.get("GarageCars", 2)))
        if "TotalBsmtSF" in feature_columns:
            input_data["TotalBsmtSF"] = st.number_input("Basement Area (sq ft)", min_value=0, max_value=10000, value=int(numeric_defaults.get("TotalBsmtSF", 1000)))
        if "KitchenQual" in feature_columns:
            options = category_options["KitchenQual"]
            default = categorical_defaults["KitchenQual"]
            input_data["KitchenQual"] = st.selectbox("Kitchen Quality", options, index=options.index(default) if default in options else 0)
            
    st.divider()
    submitted = st.form_submit_button("Predict House Price", use_container_width=True)

if submitted:
    try:
        # Ensure we construct the input df with all expected training columns in order
        input_df = pd.DataFrame([input_data], columns=feature_columns)
        
        # Generate log-price prediction
        predicted_log_price = model.predict(input_df)[0]
        
        # Convert back to original dollar price
        predicted_price = np.expm1(predicted_log_price)
        
        st.success("Prediction generated successfully!")
        st.metric(label="Predicted House Price", value=f"${predicted_price:,.2f}")
    except Exception as e:
        st.error(f"Prediction error: {e}")
