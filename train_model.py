import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import joblib

# Load dataset
data = pd.read_csv("dataset.csv")

# Input and Output
X = data[["Study_Hours", "Attendance", "Previous_Score"]]
y = data["Final_Percentage"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = XGBRegressor(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train)

# Save Model
joblib.dump(model, "model.pkl")

print("✅ Model trained successfully!")
print("✅ model.pkl has been created.")