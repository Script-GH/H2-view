import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib

data = pd.read_csv('synthetic_h2_data.csv')
X = data[['Voltage (V)', 'Average I (mA)']]
y = data[['H2 volume (cm3)', 'Efficiency (H2)']]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = KNeighborsRegressor(n_neighbors=5)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error: {mse:.4f}')

# Save model
joblib.dump(model, 'knn_h2_model.joblib')
print('Model saved to knn_h2_model.joblib') 