import pandas as pd
from xgboost import plot_importance
import joblib
import matplotlib.pyplot as plt

# Cargar el modelo XGBoost guardado
model_cantidad = joblib.load('best_model_cantidad.pkl')

# Visualizar la importancia de las características
plt.figure(figsize=(10, 8))
plot_importance(model_cantidad)
plt.show()
