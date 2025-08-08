
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import xgboost as xgb
import pickle

data = pd.read_csv('garments_worker_productivity.csv')
data.drop(['wip'], axis=1, inplace=True)
data['date'] = pd.to_datetime(data['date'])
data['month'] = data['date'].dt.month
data.drop(['date'], axis=1, inplace=True)
data['department'] = data['department'].str.lower()
data['department'] = data['department'].replace('finishing ', 'finishing')

categorical_cols = ['quarter', 'department', 'day', 'team']
data = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

X = data.drop('actual_productivity', axis=1)
y = data['actual_productivity']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

model_xgb = xgb.XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.1)
model_xgb.fit(X_train, y_train)

pickle.dump(model_xgb, open('gwp.pkl', 'wb'))

print("Model has been trained and saved as gwp.pkl")