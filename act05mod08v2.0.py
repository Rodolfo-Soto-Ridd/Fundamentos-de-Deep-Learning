import tensorflow as tf
import tensorflow_datasets as tfds

(ds_train, ds_val, ds_test), ds_info = tfds.load(
    'mnist',
    split=["train[:80%]", "train[80%:90%]", "train[90%:]"],
    as_supervised=True,  # Devuelve tuplas (imagen, label)
    with_info=True,)

print(ds_info)