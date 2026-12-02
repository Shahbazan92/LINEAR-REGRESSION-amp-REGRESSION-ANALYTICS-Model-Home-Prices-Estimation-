from sklearn.base import BaseEstimator, TransformerMixin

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

# Now import the class so we can run clean serialization
import sys
import os
import joblib
import numpy as np
import pandas as pd
from helpers import FeatureEngineer

# Ensure X_train does not contain target variables like SalePrice or SalePrice_Log
features_to_drop = ["SalePrice", "SalePrice_Log", "Id"]
clean_features = [col for col in X_train.columns if col not in features_to_drop]

# Use clean feature set
X_train_clean = X_train[clean_features]

# Select best performing model (Lasso Pipeline is optimal)
best_model = lasso_grid.best_estimator_

# Store the original input columns
feature_columns = list(X_train_clean.columns)

# Calculate default values using training data only
numeric_defaults = (
    X_train_clean.select_dtypes(include=np.number)
    .median()
    .to_dict()
)

categorical_defaults = (
    X_train_clean.select_dtypes(exclude=np.number)
    .mode()
    .iloc[0]
    .to_dict()
)

# Store available categorical values
category_options = {}
for col in X_train_clean.select_dtypes(exclude=np.number).columns:
    category_options[col] = (
        X_train_clean[col].dropna().unique().tolist()
    )

# Save everything together
model_package = {
    "model": best_model,
    "feature_columns": feature_columns,
    "numeric_defaults": numeric_defaults,
    "categorical_defaults": categorical_defaults,
    "category_options": category_options
}

joblib.dump(model_package, "house_price_model.pkl")
print("Model package saved successfully without target leaks!")
