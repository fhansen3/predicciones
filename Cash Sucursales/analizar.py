import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
import joblib
import numpy as np

# Cargar datos
data = pd.read_csv('datos.csv')
data['FECHA'] = pd.to_datetime(data['FECHA'], format='%d/%m/%Y')
data['year'] = data['FECHA'].dt.year
data['month'] = data['FECHA'].dt.month
data['day'] = data['FECHA'].dt.day

# Preparar datos para el modelo
X = data[['ID_SUCURSAL', 'year', 'month', 'day']]
y = data['Total']

# Dividir datos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Diccionario de modelos a evaluar
models = {
    'Linear Regression': LinearRegression(),
    'Ridge': Ridge(),
    'Lasso': Lasso(),
    'Decision Tree': DecisionTreeRegressor(),
    'Random Forest': RandomForestRegressor(),
    'Gradient Boosting': GradientBoostingRegressor(),
    'XGBRegressor': XGBRegressor()
}

# Entrenar modelos y evaluarlos
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    results[name] = mse
    print(f"{name}: MSE = {mse}")

# Encontrar el mejor modelo
best_model_name = min(results, key=results.get)
best_model = models[best_model_name]

# Guardar el mejor modelo
joblib.dump(best_model, 'best_model.pkl')
print(f"El mejor modelo es {best_model_name} y ha sido guardado.")
