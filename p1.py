import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import numpy as np

# Load dataset
data = pd.read_csv(r"C:\Users\Harshita\Desktop\codec Projects\weather_data.csv")
data['Date'] = pd.to_datetime(data['Date'])
data['Day'] = np.arange(len(data))  # numeric time index

# Train-test split (last 3 days for testing)
train = data.iloc[:-3]
test = data.iloc[-3:]

# Linear Regression model
model = LinearRegression()
model.fit(train[['Day']], train['Temp'])

# Predictions
preds = model.predict(test[['Day']])

# Evaluate
rmse = np.sqrt(mean_squared_error(test['Temp'], preds))
print("RMSE:", rmse)

# Plot actual vs predicted
plt.figure(figsize=(8,5))
plt.plot(data['Date'], data['Temp'], label="Actual", marker="o")
plt.plot(test['Date'], preds, label="Predicted", marker="x", color="red")
plt.title("Weather Temperature Trend")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.show()
