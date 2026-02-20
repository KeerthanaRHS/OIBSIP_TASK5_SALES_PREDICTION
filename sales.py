# ====================================
# TASK 5 - SALES PREDICTION USING ML
# ====================================

# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 2: Load dataset
data = pd.read_csv(r"C:\Users\HP\Desktop\OASIS_INFOBYTE\OIBSIP_TASK5\Advertising.csv")

# Step 3: Display first few rows
print("First 5 Rows:\n")
print(data.head())

# Step 4: Select features and target
# Features = TV, Radio, Newspaper advertising budget
# Target = Sales
X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

# Step 5: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Make predictions
y_pred = model.predict(X_test)

# Step 8: Evaluate model
print("\nModel Performance:\n")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 9: Plot Actual vs Predicted Sales
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.show()

# Step 10: Predict new sales value
new_data = pd.DataFrame({
    'TV': [150],
    'Radio': [25],
    'Newspaper': [20]
})

prediction = model.predict(new_data)
print("\nPredicted Sales for new advertising budget:", prediction[0])