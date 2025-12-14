

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple

import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# -----------------------
# Configuración
# -----------------------
SEED = 42
tf.keras.utils.set_random_seed(SEED)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
OUT_DIR = Path("salidas_signmnist")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------
# 1) Cargar SignMNIST desde TFDS
# -----------------------
(ds_train, ds_val, ds_test), ds_info = tfds.load(
    "mnist",
    split=["train[:80%]", "train[80%:90%]", "train[90%:]"],
    as_supervised=True,  # devuelve (imagen, label)
    with_info=True,
)

NUM_CLASSES = ds_info.features["label"].num_classes
print(f"Clases: {NUM_CLASSES}, Info: {ds_info}")

# -----------------------
# 2) Preprocesamiento
# -----------------------
def preprocess(image, label):
    # Resize y convertir a RGB
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.image.grayscale_to_rgb(image)  # (28,28,1) -> (224,224,3)
    image = tf.cast(image, tf.float32) / 255.0
    label = tf.one_hot(label, NUM_CLASSES)
    return image, label

AUTOTUNE = tf.data.AUTOTUNE
train_ds = ds_train.map(preprocess, num_parallel_calls=AUTOTUNE).shuffle(1000).batch(BATCH_SIZE).prefetch(AUTOTUNE)
val_ds   = ds_val.map(preprocess, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)
test_ds  = ds_test.map(preprocess, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)

# -----------------------
# 3) Data augmentation
# -----------------------
data_augmentation = keras.Sequential(
    [   layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

# -----------------------
# 4) Modelo (EfficientNetB0)
# -----------------------
base = keras.applications.EfficientNetB0( # aqui detecta un problema, revisar con el profe
    include_top=False, weights="imagenet", input_shape=IMG_SIZE + (3,)
)
base.trainable = False  # primera fase: congelado

inputs = keras.Input(shape=IMG_SIZE + (3,))
x = data_augmentation(inputs)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = keras.Model(inputs, outputs, name="EffNetB0_SignMNIST")
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
print(model.summary())

# -----------------------
# 5) Entrenamiento
# -----------------------
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.3, verbose=1),
    keras.callbacks.ModelCheckpoint(filepath=str(OUT_DIR / "mejor_modelo.keras"),
                                    monitor="val_accuracy", save_best_only=True),
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=2
)

# -----------------------
# 6) Evaluación
# -----------------------
# En test
test_loss, test_acc = model.evaluate(test_ds, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")

# Obtener predicciones
y_true, y_prob = [], []
for x_batch, y_batch in test_ds:
    y_true.append(y_batch.numpy())
    y_prob.append(model.predict(x_batch, verbose=0))
y_true = np.concatenate(y_true)
y_prob = np.concatenate(y_prob)
y_pred = np.argmax(y_prob, axis=1)
y_true_labels = np.argmax(y_true, axis=1)

# Reporte de clasificación
print("\n=== Classification Report ===")
print(classification_report(y_true_labels, y_pred))

# Matriz de confusión
cm = confusion_matrix(y_true_labels, y_pred)
plt.figure(figsize=(10, 8))
plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
plt.title("Matriz de Confusión")
plt.colorbar()
tick_marks = np.arange(NUM_CLASSES)
plt.xticks(tick_marks, tick_marks)
plt.yticks(tick_marks, tick_marks)
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.savefig(OUT_DIR / "matriz_confusion.png", bbox_inches="tight")
plt.close()

# ROC-AUC macro
try:
    auc_macro = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    print(f"ROC-AUC macro: {auc_macro:.4f}")
except Exception as e:
    print("No se pudo calcular ROC-AUC:", e)

# -----------------------
# 7) Fine-tuning opcional
# -----------------------
print("\n--- Fine-tuning (desbloqueando backbone) ---")
base.trainable = True
model.compile(
    optimizer=keras.optimizers.Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.fit(train_ds, validation_data=val_ds, epochs=5, callbacks=callbacks, verbose=2)

