"""
Sketch2Vision AI - Generator Architecture
U-Net Generator with skip connections for Pix2Pix cGAN
"""
import os
import sys

# Ensure jax policy blocks on Windows don't break Keras import
sys.modules['jax'] = None
sys.modules['jaxlib'] = None

os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = 256

def downsample(filters: int, size: int, batchnorm: bool = True):
    """
    Downsampling block: Conv2D -> [BatchNormalization] -> LeakyReLU
    Kernel size=4, Strides=2 (halves spatial dimensions)
    """
    init = tf.random_normal_initializer(0.0, 0.02)
    seq = keras.Sequential()
    seq.add(layers.Conv2D(
        filters,
        size,
        strides=2,
        padding="same",
        kernel_initializer=init,
        use_bias=False
    ))
    if batchnorm:
        seq.add(layers.BatchNormalization())
    seq.add(layers.LeakyReLU(negative_slope=0.2))
    return seq

def upsample(filters: int, size: int, dropout: bool = False):
    """
    Upsampling block: Conv2DTranspose -> BatchNormalization -> [Dropout] -> ReLU
    Kernel size=4, Strides=2 (doubles spatial dimensions)
    """
    init = tf.random_normal_initializer(0.0, 0.02)
    seq = keras.Sequential()
    seq.add(layers.Conv2DTranspose(
        filters,
        size,
        strides=2,
        padding="same",
        kernel_initializer=init,
        use_bias=False
    ))
    seq.add(layers.BatchNormalization())
    if dropout:
        seq.add(layers.Dropout(0.5))
    seq.add(layers.ReLU())
    return seq

def build_generator(img_size: int = IMG_SIZE) -> keras.Model:
    """
    Builds the Pix2Pix U-Net Generator.
    Input: [Batch, 256, 256, 3] sketch image normalized to [-1, 1]
    Output: [Batch, 256, 256, 3] realistic photo with values in [-1, 1]
    """
    inputs = keras.Input(shape=[img_size, img_size, 3], name="sketch_input")

    # Encoder (Downsampling)
    d1 = downsample(64, 4, batchnorm=False)(inputs)  # (batch, 128, 128, 64)
    d2 = downsample(128, 4)(d1)                     # (batch, 64, 64, 128)
    d3 = downsample(256, 4)(d2)                     # (batch, 32, 32, 256)
    d4 = downsample(512, 4)(d3)                     # (batch, 16, 16, 512)

    # Decoder (Upsampling) with Skip Connections
    u1 = upsample(256, 4, dropout=True)(d4)          # (batch, 32, 32, 256)
    u1 = layers.Concatenate()([u1, d3])              # (batch, 32, 32, 512)

    u2 = upsample(128, 4)(u1)                       # (batch, 64, 64, 128)
    u2 = layers.Concatenate()([u2, d2])              # (batch, 64, 64, 256)

    u3 = upsample(64, 4)(u2)                        # (batch, 128, 128, 64)
    u3 = layers.Concatenate()([u3, d1])              # (batch, 128, 128, 128)

    # Output layer
    init = tf.random_normal_initializer(0.0, 0.02)
    output = layers.Conv2DTranspose(
        3,
        4,
        strides=2,
        padding="same",
        kernel_initializer=init,
        activation="tanh",
        name="generated_photo"
    )(u3)  # (batch, 256, 256, 3)

    model = keras.Model(inputs=inputs, outputs=output, name="pix2pix_unet_generator")
    return model

if __name__ == "__main__":
    g = build_generator()
    g.summary()
    dummy = tf.random.normal([1, 256, 256, 3])
    out = g(dummy)
    print("Generator forward test passed! Output shape:", out.shape)
