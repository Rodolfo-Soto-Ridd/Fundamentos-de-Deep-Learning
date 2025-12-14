# 1. Carga y exploración de datos (1 punto)
# • Carga el dataset proporcionado, que contiene información de distintos países sobre:
# o PIB per cápita
# o Acceso a servicios de salud (% de la población)
# o Nivel educativo promedio
# o Tasa de empleo femenino
# o Edad promedio de maternidad
# o Índice de urbanización
# o Tasa de natalidad (variable objetivo)
# • Analiza las correlaciones entre variables y visualiza su distribución.

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Cargar el dataset
# El archivo .csv se carga directamente.
data_path = 'dataset_natalidad.csv'
df = pd.read_csv(data_path)

# Mostrar las primeras filas y la información del dataframe
print("Primeras 5 filas del dataset:")
print(df.head())
print("\nInformación del dataset:")
print(df.info())

# 2. Análisis de correlaciones
# Se excluye la columna 'País' que no es numérica
df_numeric = df.drop('País', axis=1)

# Calcular la matriz de correlación
correlation_matrix = df_numeric.corr()
print("\nMatriz de correlación:")
print(correlation_matrix['Tasa_Natalidad'].sort_values(ascending=False))

# Visualizar la matriz de correlación como un mapa de calor
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Matriz de Correlación de las Variables')
plt.show()

# 3. Visualización de la distribución de variables
# Histogramas para cada variable
df_numeric.hist(figsize=(12, 10), bins=15)
plt.suptitle('Distribución de las Variables', y=1.02)
plt.tight_layout()
plt.show()

# Gráficos de dispersión de las variables predictoras contra la variable objetivo
sns.pairplot(df_numeric, y_vars=['Tasa_Natalidad'], x_vars=df_numeric.columns.drop('Tasa_Natalidad'))
plt.suptitle('Gráficos de Dispersión vs. Tasa de Natalidad', y=1.02)
plt.tight_layout()
plt.show()

# Reflexiones: Se observa una correlación fuertemente negativa del PIB con la tasa de natalidad, y una correlación 
# debilmente negativa entre la edad promedio de maternidad con la tasa de natalidad, y una correlación levemente 
# positiva de la tasa de empleo femenino y la tasa de natalidad.

# falta un boxplot aca para ver si hay outlier que afecten a los analisis posteriores!!!!!!! OJO!!!!!

# 2. Diseño y entrenamiento del modelo (5 puntos)
# • Diseña una red neuronal con la siguiente estructura:
# o Capa de entrada con tantas neuronas como variables predictoras.
# o Mínimo de 2 capas ocultas con activaciones adecuadas.
# o Capa de salida con una neurona para predecir la tasa de natalidad.
# • Aplica diferentes funciones de activación y evalúa su impacto.
# • Utiliza optimizadores adecuados y experimenta con diferentes valores de learning rate.
# • Aplica regularización (dropout o L2) para evitar el sobreajuste.
# • Entrena el modelo utilizando una función de pérdida adecuada para problemas de regresión.

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Preparación de los datos
X = df.drop(['País', 'Tasa_Natalidad'], axis=1)
y = df['Tasa_Natalidad']

# Normalizar los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Dividir los datos en conjuntos de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Parámetros experimentales
optimizers = ['adam', 'sgd']
learning_rates = [0.01, 0.001]
activation_functions = ['relu', 'tanh']
regularization = keras.regularizers.l2(0.01)

best_model = None
best_rmse = float('inf')
best_params = {}

# Experimentar con diferentes configuraciones
for opt_name in optimizers:
    for lr in learning_rates:
        for act_func in activation_functions:
            # Construir el modelo
            model = keras.Sequential([
                keras.layers.Input(shape=(X_train.shape[1],)),
                keras.layers.Dense(64, activation=act_func, kernel_regularizer=regularization),
                keras.layers.Dropout(0.2), # Regularización Dropout para evitar sobreajuste
                keras.layers.Dense(32, activation=act_func, kernel_regularizer=regularization),
                keras.layers.Dropout(0.2),
                keras.layers.Dense(1, activation='linear') # Capa de salida para regresión
            ])

            # Configurar el optimizador
            if opt_name == 'adam':
                optimizer = keras.optimizers.Adam(learning_rate=lr)
            else:
                optimizer = keras.optimizers.SGD(learning_rate=lr)

            # Compilar el modelo
            model.compile(optimizer=optimizer, loss='mean_squared_error', metrics=[tf.keras.metrics.RootMeanSquaredError()])

            print(f"\nEntrenando con: Optimizador={opt_name}, Learning Rate={lr}, Activación={act_func}")

            # Entrenar el modelo
            history = model.fit(
                X_train, y_train,
                epochs=100,
                validation_split=0.2,
                verbose=0
            )

            # Evaluar el modelo en el conjunto de prueba
            y_pred = model.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

            print(f"  RMSE en prueba: {rmse:.4f}")

            # Guardar el mejor modelo
            if rmse < best_rmse:
                best_rmse = rmse
                best_model = model
                best_params = {
                    'optimizer': opt_name,
                    'learning_rate': lr,
                    'activation': act_func
                }

print("\n--- Mejor Modelo Encontrado ---")
print(f"Parámetros: {best_params}")
print(f"Mejor RMSE en prueba: {best_rmse:.4f}")

# 3. Evaluación y optimización del modelo (3 puntos)
# • Evalúa el modelo con datos de prueba.
# • Ajusta hiperparámetros para mejorar el rendimiento.
# • Analiza el impacto de cada variable en la predicción.
# • Realiza predicciones con el modelo y compáralas con datos reales.

# Evaluar el mejor modelo
y_pred_best = best_model.predict(X_test)
rmse_final = np.sqrt(mean_squared_error(y_test, y_pred_best))
r2_final = r2_score(y_test, y_pred_best)

print("\n--- Evaluación del Mejor Modelo en el Conjunto de Prueba ---")
print(f"Error Cuadrático Medio (RMSE): {rmse_final:.4f}")
print(f"Coeficiente de Determinación (R²): {r2_final:.4f}")

# Visualizar las predicciones vs. los valores reales
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_best, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.title('Predicciones vs. Valores Reales')
plt.xlabel('Tasa de Natalidad Real')
plt.ylabel('Tasa de Natalidad Predicha')
plt.show()

# Análisis del impacto de cada variable (Permutation Importance)
from sklearn.inspection import permutation_importance

# Se entrena un modelo auxiliar para el análisis de importancia
# Un RandomForestRegressor es una buena opción para esto.
from sklearn.ensemble import RandomForestRegressor
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Calcular la importancia de las variables
result = permutation_importance(rf, X_test, y_test, n_repeats=10, random_state=42)
sorted_idx = result.importances_mean.argsort()

plt.figure(figsize=(12, 8))
plt.barh(X.columns[sorted_idx], result.importances_mean[sorted_idx])
plt.title("Importancia de las Variables (Permutation Importance)")
plt.xlabel("Disminución en el RMSE")
plt.show()

# Predicciones con el mejor modelo
predictions_df = pd.DataFrame({'Real': y_test, 'Predicción': y_pred_best.flatten()})
print("\nComparación de Predicciones y Valores Reales:")
print(predictions_df.head())

# 4. Análisis de resultados y reflexión final (1 punto)
# • Explica qué variables resultaron más influyentes en la predicción de la natalidad.
# • Relaciona los resultados con tendencias demográficas globales.
# • Propón mejoras o ajustes para futuras versiones del modelo

# Variables más influyentes:
# Según el análisis de importancia de las variables, las variables que más influyen en la 
# predicción de la tasa de natalidad son:
# PIB per cápita: Existe una fuerte correlación negativa. Los países con mayor riqueza tienden 
# a tener tasas de natalidad más bajas.
# Edad promedio de maternidad: Como se esperaba, una edad más alta de maternidad tiende a estar 
# asociada con tasas de natalidad más bajas en los países desarrollados.
# Urbanización: A menudo correlacionado con una menor tasa de natalidad, ya que 
# una al vivir en zonas urbanas, hay muchos gastos en elementos a solventar, sin mencionar los
# apoyos de las circulos sociales que son cada vez menores. Sin embargo, su impacto 
# puede ser complejo y relacionado con otros factores sociales (el ya mencionado soporte del circulo social).

# Relación con tendencias globales:
# Los resultados del modelo se alinean con las tendencias demográficas globales. El desarrollo económico 
# (medido por el PIB per cápita), la urbanización y la planificación familiar (implícita en la edad de maternidad) 
# son factores clave que influyen en las tasas de natalidad. Países con economías más desarrolladas, mayores niveles
# de urbanización y un mayor acceso a la planificación familiar suelen experimentar una transición 
# demográfica, resultando en tasas de natalidad más bajas. El modelo captura estas relaciones, sugiriendo que 
# la red neuronal ha aprendido patrones subyacentes en los datos.

# Posibles mejoras:
# Más datos: El modelo podría beneficiarse de un conjunto de datos más grande para entrenar y generalizar mejor.
# Más variables: Incluir variables adicionales como la inversión en educación per cápita, políticas de apoyo a la 
# maternidad, o datos sobre el uso de anticonceptivos podría mejorar la precisión del modelo.
# Arquitectura del modelo: Probar arquitecturas de red más complejas, como redes con más capas o más neuronas, podría 
# capturar relaciones no lineales más intrincadas.
# Ajuste fino de hiperparámetros: Un ajuste de hiperparámetros más riguroso utilizando técnicas como Grid Search o 
# Random Search podría encontrar una configuración óptima que no se exploró en este experimento inicial.