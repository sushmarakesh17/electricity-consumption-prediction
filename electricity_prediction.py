import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load Dataset
df = pd.read_csv("electricity_consumption.csv")

print(df.head())

# Inputs
X = df[["Rooms","Residents","Area_sqft","Temperature"]]

# Output
y = df["Electricity_Units"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = LinearRegression()

model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy
mae = mean_absolute_error(y_test, predictions)

print("Mean Absolute Error:", mae)

# Save Model
pickle.dump(model, open("electricity_model.pkl", "wb"))

print("Model Saved Successfully")