import pandas as pd
import joblib
from datetime import datetime

# Cargar el modelo XGBoost guardado
best_model = joblib.load('best_model.pkl')

# Leer el archivo de sucursales
sucursales = pd.read_csv('sucursales.txt', dtype={'ID_SUCURSAL': int})

# Definir el rango de fechas de proyección
start_date = datetime(2024, 10, 22)
end_date = datetime(2024, 11, 30)
dates = pd.date_range(start_date, end_date)

# Crear un DataFrame con todas las combinaciones de sucursales y fechas
projections = pd.DataFrame([(sucursal, date) for sucursal in sucursales['ID_SUCURSAL'] for date in dates], columns=['ID_SUCURSAL', 'FECHA'])

# Extraer componentes de la fecha para las proyecciones
projections['year'] = projections['FECHA'].dt.year
projections['month'] = projections['FECHA'].dt.month
projections['day'] = projections['FECHA'].dt.day

# Verifica que las columnas estén en orden
print(projections.head())

# Realizar las predicciones usando el modelo cargado
projections['Total_Proyectado'] = best_model.predict(projections[['ID_SUCURSAL', 'year', 'month', 'day']])

# Guardar las proyecciones en un archivo CSV
output_file = 'proyecciones.csv'
projections.to_csv(output_file, index=False)

print(f"Proyecciones guardadas en '{output_file}'")
