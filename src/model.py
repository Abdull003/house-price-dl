# src/model.py
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.applications import MobileNetV2

def build_model(img_size=(224,224,3), num_numeric=4, num_addr=10, embed_dim=None, freeze_base=True, lr=1e-5):
    """
    Build and compile hybrid model:
    - Image using MobileNetV2 (pretrained)
    - Numeric MLP
    - Address embedding
    Produces a single linear output predicting standard-scaled log-target.
    """
    if embed_dim is None:
        embed_dim = min(50, max(8, num_addr//4))
    image_input = Input(shape=img_size, name='image_input')
    base = MobileNetV2(weights='imagenet', include_top=False, input_tensor=image_input)
    base.trainable = not freeze_base
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    image_feat = layers.Dense(128, activation='relu')(x)

    numeric_input = Input(shape=(num_numeric,), name='numeric_input')
    n = layers.Dense(64, activation='relu')(numeric_input)
    n = layers.Dense(32, activation='relu')(n)

    addr_input = Input(shape=(), dtype='int32', name='addr_input')
    addr_emb = layers.Embedding(num_addr, embed_dim)(addr_input)
    addr_emb = layers.Flatten()(addr_emb)
    addr_emb = layers.Dense(32, activation='relu')(addr_emb)

    combined = layers.concatenate([image_feat, n, addr_emb])
    h = layers.Dense(128, activation='relu')(combined)
    h = layers.Dropout(0.3)(h)
    output = layers.Dense(1, activation='linear')(h)

    model = Model(inputs=[image_input, numeric_input, addr_input], outputs=output)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr, epsilon=1e-8, clipnorm=1.0)
    model.compile(optimizer=optimizer,
                  loss='mse',
                  metrics=[tf.keras.metrics.RootMeanSquaredError(name='rmse'),
                           tf.keras.metrics.MeanAbsoluteError(name='mae')])
    return model
