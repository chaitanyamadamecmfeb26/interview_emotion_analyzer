"""
voice_emotion/model.py
LSTM model for voice emotion recognition.

Architecture:
  Input (n_features, time_steps)  →  transpose to (time_steps, n_features)
  → LSTM(128, return_sequences=True)
  → Dropout(0.3)
  → LSTM(64)
  → Dropout(0.3)
  → Dense(64, relu)
  → Dense(num_classes, softmax)
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


def build_voice_lstm(num_classes: int = 7,
                     n_features: int = 59,
                     time_steps: int = 174) -> tf.keras.Model:
    """
    Build and return the voice emotion LSTM.

    Parameters
    ----------
    num_classes : number of emotion categories
    n_features  : number of audio features (MFCC + chroma + spectral = 59)
    time_steps  : padded length of the time axis
    """
    inp = layers.Input(shape=(n_features, time_steps), name="audio_features")

    # Transpose → (batch, time_steps, n_features) for LSTM
    x = layers.Permute((2, 1))(inp)

    x = layers.LSTM(128, return_sequences=True, dropout=0.3,
                    recurrent_dropout=0.2)(x)
    x = layers.LSTM(64, dropout=0.3, recurrent_dropout=0.2)(x)

    x = layers.Dense(64, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)

    out = layers.Dense(num_classes, activation="softmax", name="emotion_probs")(x)

    model = models.Model(inputs=inp, outputs=out, name="VoiceEmotionLSTM")
    return model


if __name__ == "__main__":
    m = build_voice_lstm()
    m.summary()
