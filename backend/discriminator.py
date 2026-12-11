"""
Sketch2Vision AI - Discriminator Architecture
PatchGAN Discriminator for Pix2Pix cGAN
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
from generator import downsample, IMG_SIZE

def build_discriminator(img_size: int = IMG_SIZE) -> keras.Model:
    """
    Builds the PatchGAN Discriminator.
    Inputs:
      - input_image: The condition sketch [Batch, 256, 256, 3]
      - target_image: Either real photo or generated photo [Batch, 256, 256, 3]
    Output:
      - Patch-level prediction map [Batch, 30, 30, 1]
    """
    init = tf.random_normal_initializer(0.0, 0.02)

    inp = keras.Input(shape=[img_size, img_size, 3], name="input_image")
    tar = keras.Input(shape=[img_size, img_size, 3], name="target_image")

    # Concatenate condition and target along channel dimension (shape: [256, 256, 6])
    x = layers.Concatenate()([inp, tar])

    # Downsampling stages
    x = downsample(64, 4, batchnorm=False)(x)  # (batch, 128, 128, 64)
    x = downsample(128, 4)(x)                  # (batch, 64, 64, 128)
    x = downsample(256, 4)(x)                  # (batch, 32, 32, 256)

    # Zero padding & convolution with stride 1
    x = layers.ZeroPadding2D()(x)               # (batch, 34, 34, 256)
    x = layers.Conv2D(
        512,
        4,
        strides=1,
        kernel_initializer=init,
        use_bias=False
    )(x)                                        # (batch, 31, 31, 512)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.2)(x)

    x = layers.ZeroPadding2D()(x)               # (batch, 33, 33, 512)
    out = layers.Conv2D(
        1,
        4,
        strides=1,
        kernel_initializer=init,
        name="patchgan_output"
    )(x)                                        # (batch, 30, 30, 1)

    model = keras.Model(inputs=[inp, tar], outputs=out, name="patchgan_discriminator")
    return model

if __name__ == "__main__":
    d = build_discriminator()
    d.summary()
    dummy_s = tf.random.normal([1, 256, 256, 3])
    dummy_p = tf.random.normal([1, 256, 256, 3])
    out = d([dummy_s, dummy_p])
    print("Discriminator forward test passed! Output shape:", out.shape)
