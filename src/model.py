"""Hybrid BiLSTM-Transformer: character stream + structure stream, fused."""
import tensorflow as tf
from tensorflow.keras import layers, Model


class PositionalEmbedding(layers.Layer):
    def __init__(self, maxlen, dim, **kwargs):
        super().__init__(**kwargs)
        self.maxlen, self.dim = maxlen, dim
        self.emb = layers.Embedding(maxlen, dim)

    def call(self, x):
        pos = tf.range(tf.shape(x)[1])
        return x + self.emb(pos)[None, :, :]

    def get_config(self):
        return {**super().get_config(), "maxlen": self.maxlen, "dim": self.dim}


def transformer_block(x, dim, num_heads=4, ff_dim=128, dropout=0.1):
    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=dim // num_heads, dropout=dropout)(x, x)
    x = layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout)(attn))
    ff = layers.Dense(ff_dim, activation="relu")(x)
    ff = layers.Dense(dim)(ff)
    return layers.LayerNormalization(epsilon=1e-6)(x + layers.Dropout(dropout)(ff))


def build_hybrid(char_vocab_size, word_vocab_size, char_maxlen, word_maxlen, dim=64, stream_dropout=0.3):
    # Stream 1: character BiLSTM (obfuscation / character-level patterns)
    c_in = layers.Input(shape=(char_maxlen,), name="chars")
    c = layers.Embedding(char_vocab_size, dim)(c_in)
    c = layers.Bidirectional(layers.LSTM(dim, return_sequences=True))(c)
    c = layers.Bidirectional(layers.LSTM(dim))(c)

    # Stream 2: structure-token Transformer (host / path / query semantics)
    w_in = layers.Input(shape=(word_maxlen,), name="words")
    w = layers.Embedding(word_vocab_size, dim)(w_in)
    w = PositionalEmbedding(word_maxlen, dim)(w)
    w = transformer_block(w, dim)
    w = transformer_block(w, dim)
    w = layers.GlobalAveragePooling1D()(w)
    # EXPERIMENT 2: during training, drop the whole word-stream vector for a random 30% of
    # URLs, so the classifier must also learn to decide from the character stream alone.
    w = layers.Dropout(stream_dropout, noise_shape=(None, 1))(w)

    # Fusion + classifier
    x = layers.Concatenate()([c, w])
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid", name="phishing_prob")(x)

    model = Model([c_in, w_in], out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    return model
