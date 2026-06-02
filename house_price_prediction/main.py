from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np

train_df = pd.read_csv("data/train.csv")
test_df = pd.read_csv("data/test.csv")

train_df = train_df.fillna(0)
test_df = test_df.fillna(0)

train_df['HouseAge'] = train_df['YrSold'] - train_df['YearBuilt']
test_df['HouseAge'] = test_df['YrSold'] - test_df['YearBuilt']

train_df['SalePrice'] = np.log1p(train_df['SalePrice'])

X = train_df.drop('SalePrice', axis=1)
y = train_df['SalePrice']

X = pd.get_dummies(X)
test_df = pd.get_dummies(test_df)

X, test_df = X.align(test_df, join="left", axis=1, fill_value=0)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = XGBRegressor(
    n_estimators=1500,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1,
    objective="reg:squarederror",
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

preds = model.predict(X_test)
y_true = np.expm1(y_test)

preds = np.expm1(preds)

rmse = root_mean_squared_error(y_true, preds)

print(f"RMSE: {rmse:.4f}")
