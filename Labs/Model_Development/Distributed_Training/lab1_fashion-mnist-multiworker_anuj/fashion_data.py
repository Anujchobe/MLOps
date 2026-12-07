import numpy as np
import tensorflow as tf

# Same seed on every worker so they all shuffle in the same order.
# With DATA sharding each worker then gets a different part of every batch.
SHUFFLE_SEED = 7305

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def load_data():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    x_train = (x_train / np.float32(255))[..., np.newaxis]
    x_test = (x_test / np.float32(255))[..., np.newaxis]
    return (x_train, y_train.astype(np.int64)), (x_test, y_test.astype(np.int64))


def shard_by_data(ds):
    # Default policy tries FILE sharding, which fails for in-memory data and
    # falls back to DATA with a warning. Set DATA directly.
    options = tf.data.Options()
    options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.DATA
    return ds.with_options(options)


def train_dataset(global_batch_size):
    (x_train, y_train), _ = load_data()
    ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(len(x_train), seed=SHUFFLE_SEED)
        .repeat()
        .batch(global_batch_size, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )
    return shard_by_data(ds)


def test_dataset(global_batch_size):
    _, (x_test, y_test) = load_data()
    ds = (
        tf.data.Dataset.from_tensor_slices((x_test, y_test))
        .batch(global_batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    return shard_by_data(ds)


def build_and_compile_model(learning_rate=1e-3):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(10),
    ])
    model.compile(
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        metrics=["accuracy"],
    )
    return model
