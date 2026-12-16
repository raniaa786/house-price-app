import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Same 1990 California census data, from a GitHub-hosted CSV copy
URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
df = pd.read_csv(URL).dropna()

# Rebuild the same 8 features (in the same order) that the API expects
X = np.column_stack([
    df["median_income"],                        # med_inc
    df["housing_median_age"],                   # house_age
    df["total_rooms"] / df["households"],       # ave_rooms
    df["total_bedrooms"] / df["households"],    # ave_bedrms
    df["population"],                           # population
    df["population"] / df["households"],        # ave_occup
    df["latitude"],                             # latitude
    df["longitude"],                            # longitude
])
y = df["median_house_value"] / 100000           # same units as before ($100k)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

model = GradientBoostingRegressor(n_estimators=100,
    max_depth=3, learning_rate=0.1, random_state=42)
model.fit(Xtr, ytr)

print("R2:", model.score(Xte, yte))
print("MAE USD:", mean_absolute_error(yte, model.predict(Xte)) * 100000)

joblib.dump(model, "house_model.pkl")
