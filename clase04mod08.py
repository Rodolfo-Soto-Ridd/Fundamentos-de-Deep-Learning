import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_openml
import matplotlib.pyplot as plt
# Cargar el dataset desde OpenML

data = fetch_openml(name="diabetes", version=1, as_frame=True)

df = data.frame
# Separar características (X) y variable objetivo (y)
X = df.drop(columns=["Outcome"])
y = df["Outcome"]
y = np.where(y == "tested_positive", 1, 0)  # "positive" = 1, "negative" = 0
# Dividir en conjuntos de entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Escalar los datos para mejorar el rendimiento del modelo
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Definir la estructura del modelo
modelo = Sequential([
    Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    Dropout(0.3),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')  # Capa de salida para clasificación binaria
])
# Compilar el modelo
modelo.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])  
# Ver resumen del modelo

modelo.summary()
 
# Entrenar el modelo

historial = modelo.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test))
# Entrenar el modelo
historial = modelo.fit(X_train, y_train, epochs=50, batch_size=16, validation_data=(X_test, y_test)) 

# Evaluar el modelo en el conjunto de prueba

loss, accuracy = modelo.evaluate(X_test, y_test)

print(f"Precisión del modelo en datos de prueba: {accuracy:.4f}")
# Hacer la predicción
probabilidad = modelo.predict(nuevo_paciente)[0][0]
print(f"Probabilidad de tener diabetes: {probabilidad:.2%}")
# Crear datos de un nuevo paciente (simulación)
nuevo_paciente = np.array([[2, 120, 70, 32, 85, 25.5, 0.67, 45]])  # Datos ficticios
nuevo_paciente = scaler.transform(nuevo_paciente)  # Aplicar la misma normalización
 
# Hacer la predicción
probabilidad = modelo.predict(nuevo_paciente)[0][0]
print(f"Probabilidad de tener diabetes: {probabilidad:.2%}")
  