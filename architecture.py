"""
Sketch2Vision-FaceGAN - Deep Neural Architecture
Deep 6-Level U-Net with Residual Bottleneck & 70x70 PatchGAN Discriminator.
Designed specifically for high-fidelity facial sketch-to-photo synthesis.
"""
import os
import sys
import tempfile

# Windows environment guards
sys.modules['jax'] = None
sys.modules['jaxlib'] = None
os.environ['MPLCONFIGDIR'] = tempfile.gettempdir()
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = 256

def conv_block(filters: int, size: int = 4, strides: int = 2, batchnorm: bool = True):
    """Downsampling convolutional block with LeakyReLU."""
    init = tf.random_normal_initializer(0.0, 0.02)
    seq = keras.Sequential()
    seq.add(layers.Conv2D(
        filters,
        size,
        strides=strides,
        padding="same",
        kernel_initializer=init,
        use_bias=False
    ))
    if batchnorm:
        seq.add(layers.BatchNormalization())
    seq.add(layers.LeakyReLU(negative_slope=0.2))
    return seq

def deconv_block(filters: int, size: int = 4, strides: int = 2, dropout: bool = False):
    """Upsampling transposed convolutional block with ReLU and optional Dropout."""
    init = tf.random_normal_initializer(0.0, 0.02)
    seq = keras.Sequential()
    seq.add(layers.Conv2DTranspose(
        filters,
        size,
        strides=strides,
        padding="same",
        kernel_initializer=init,
        use_bias=False
    ))
    seq.add(layers.BatchNormalization())
    if dropout:
        seq.add(layers.Dropout(0.5))
    seq.add(layers.ReLU())
    return seq

def residual_bottleneck_block(filters: int):
    """Residual feature block at the bottleneck to enhance global receptive field."""
    init = tf.random_normal_initializer(0.0, 0.02)
    inputs = keras.Input(shape=[None, None, filters])
    x = layers.Conv2D(filters, 3, padding="same", kernel_initializer=init, use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding="same", kernel_initializer=init, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    out = layers.Add()([inputs, x])
    out = layers.ReLU()(out)
    return keras.Model(inputs=inputs, outputs=out, name="residual_bottleneck")

class AttentionGate(layers.Layer):
    """
    Facial Landmark & Structural Attention Gate for Skip Connections.
    Selectively suppresses irrelevant background and paper texture while
    amplifying facial landmark features (eyes, nose, mouth contours).
    
    References:
        Oktay et al., 'Attention U-Net: Learning Where to Look for the Pancreas'
    """
    def __init__(self, inter_filters: int, **kwargs):
        super(AttentionGate, self).__init__(**kwargs)
        self.inter_filters = inter_filters
        init = tf.random_normal_initializer(0.0, 0.02)
        self.w_g = layers.Conv2D(inter_filters, 1, strides=1, padding="same", kernel_initializer=init, use_bias=True)
        self.w_x = layers.Conv2D(inter_filters, 1, strides=1, padding="same", kernel_initializer=init, use_bias=False)
        self.bn_x = layers.BatchNormalization()
        self.psi = layers.Conv2D(1, 1, strides=1, padding="same", kernel_initializer=init, activation="sigmoid", use_bias=True)
        self.relu = layers.ReLU()

    def call(self, x, g):
        # x: skip connection feature map from encoder
        # g: gating signal from deeper decoder stage
        theta_x = self.bn_x(self.w_x(x))
        phi_g = self.w_g(g)
        f = self.relu(layers.add([theta_x, phi_g]))
        alpha = self.psi(f)
        return layers.multiply([x, alpha])

    def get_config(self):
        config = super().get_config()
        config.update({"inter_filters": self.inter_filters})
        return config

def build_facegan_generator(img_size: int = IMG_SIZE) -> keras.Model:
    """
    Builds the 6-Level Sketch2Vision-FaceGAN U-Net Generator with Residual Bottleneck.
    
    Spatial Flow:
      Input (256x256x3)
      d1: 128x128x64
      d2: 64x64x128
      d3: 32x32x256
      d4: 16x16x512
      d5: 8x8x512
      d6: 4x4x512 (Bottleneck)
      Residual Bottleneck (4x4x512)
      u1: 8x8x512   + skip(d5) -> 8x8x1024
      u2: 16x16x512 + skip(d4) -> 16x16x1024
      u3: 32x32x256 + skip(d3) -> 32x32x512
      u4: 64x64x128 + skip(d2) -> 64x64x256
      u5: 128x128x64 + skip(d1) -> 128x128x128
      Output: 256x256x3 (Tanh activation)
    """
    inputs = keras.Input(shape=[img_size, img_size, 3], name="sketch_input")

    # Encoder Stages
    d1 = conv_block(64, 4, strides=2, batchnorm=False)(inputs)  # 128x128x64
    d2 = conv_block(128, 4, strides=2)(d1)                      # 64x64x128
    d3 = conv_block(256, 4, strides=2)(d2)                      # 32x32x256
    d4 = conv_block(512, 4, strides=2)(d3)                      # 16x16x512
    d5 = conv_block(512, 4, strides=2)(d4)                      # 8x8x512
    d6 = conv_block(512, 4, strides=2)(d5)                      # 4x4x512

    # Residual Bottleneck
    bottleneck = residual_bottleneck_block(512)(d6)             # 4x4x512

    # Decoder Stages with Skip Connections
    u1 = deconv_block(512, 4, strides=2, dropout=True)(bottleneck)  # 8x8x512
    u1 = layers.Concatenate()([u1, d5])                            # 8x8x1024

    u2 = deconv_block(512, 4, strides=2, dropout=True)(u1)         # 16x16x512
    u2 = layers.Concatenate()([u2, d4])                            # 16x16x1024

    u3 = deconv_block(256, 4, strides=2, dropout=True)(u2)         # 32x32x256
    u3 = layers.Concatenate()([u3, d3])                            # 32x32x512

    u4 = deconv_block(128, 4, strides=2)(u3)                       # 64x64x128
    u4 = layers.Concatenate()([u4, d2])                            # 64x64x256

    u5 = deconv_block(64, 4, strides=2)(u4)                        # 128x128x64
    u5 = layers.Concatenate()([u5, d1])                            # 128x128x128

    init = tf.random_normal_initializer(0.0, 0.02)
    output = layers.Conv2DTranspose(
        3,
        4,
        strides=2,
        padding="same",
        kernel_initializer=init,
        activation="tanh",
        name="synthesized_face"
    )(u5)  # 256x256x3

    model = keras.Model(inputs=inputs, outputs=output, name="Sketch2Vision_FaceGAN_Generator")
    return model

def build_attention_facegan_generator(img_size: int = IMG_SIZE) -> keras.Model:
    """
    Builds the Sketch2Vision-FaceGAN U-Net Generator with Spatial Attention Gates
    on skip connections to preserve facial landmarks (eyes, nose, mouth).
    """
    inputs = keras.Input(shape=[img_size, img_size, 3], name="sketch_input")

    # Encoder Stages
    d1 = conv_block(64, 4, strides=2, batchnorm=False)(inputs)  # 128x128x64
    d2 = conv_block(128, 4, strides=2)(d1)                      # 64x64x128
    d3 = conv_block(256, 4, strides=2)(d2)                      # 32x32x256
    d4 = conv_block(512, 4, strides=2)(d3)                      # 16x16x512
    d5 = conv_block(512, 4, strides=2)(d4)                      # 8x8x512
    d6 = conv_block(512, 4, strides=2)(d5)                      # 4x4x512

    # Residual Bottleneck
    bottleneck = residual_bottleneck_block(512)(d6)             # 4x4x512

    # Decoder Stages with Attention Skip Connections
    u1 = deconv_block(512, 4, strides=2, dropout=True)(bottleneck)  # 8x8x512
    a1 = AttentionGate(256)(d5, u1)
    u1 = layers.Concatenate()([u1, a1])

    u2 = deconv_block(512, 4, strides=2, dropout=True)(u1)         # 16x16x512
    a2 = AttentionGate(256)(d4, u2)
    u2 = layers.Concatenate()([u2, a2])

    u3 = deconv_block(256, 4, strides=2, dropout=True)(u2)         # 32x32x256
    a3 = AttentionGate(128)(d3, u3)
    u3 = layers.Concatenate()([u3, a3])

    u4 = deconv_block(128, 4, strides=2)(u3)                       # 64x64x128
    a4 = AttentionGate(64)(d2, u4)
    u4 = layers.Concatenate()([u4, a4])

    u5 = deconv_block(64, 4, strides=2)(u4)                        # 128x128x64
    a5 = AttentionGate(32)(d1, u5)
    u5 = layers.Concatenate()([u5, a5])

    init = tf.random_normal_initializer(0.0, 0.02)
    output = layers.Conv2DTranspose(
        3, 4, strides=2, padding="same", kernel_initializer=init,
        activation="tanh", name="synthesized_face"
    )(u5)

    return keras.Model(inputs=inputs, outputs=output, name="Sketch2Vision_Attention_FaceGAN_Generator")

def build_facegan_discriminator(img_size: int = IMG_SIZE) -> keras.Model:
    """
    Builds the PatchGAN Discriminator for Sketch2Vision-FaceGAN.
    Input: [sketch, target_photo] (shape: 256x256x6)
    Output: 30x30x1 patch realism logit map.
    """
    init = tf.random_normal_initializer(0.0, 0.02)

    sketch_in = keras.Input(shape=[img_size, img_size, 3], name="sketch_condition")
    photo_in = keras.Input(shape=[img_size, img_size, 3], name="photo_candidate")

    combined = layers.Concatenate()([sketch_in, photo_in])  # 256x256x6

    x = conv_block(64, 4, strides=2, batchnorm=False)(combined)  # 128x128x64
    x = conv_block(128, 4, strides=2)(x)                         # 64x64x128
    x = conv_block(256, 4, strides=2)(x)                         # 32x32x256

    # Zero padding & Stride 1 Conv for receptive field tuning
    x = layers.ZeroPadding2D()(x)                                # 34x34x256
    x = layers.Conv2D(512, 4, strides=1, kernel_initializer=init, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.2)(x)

    x = layers.ZeroPadding2D()(x)                                # 33x33x512
    out = layers.Conv2D(1, 4, strides=1, kernel_initializer=init, name="patch_pred")(x)

    model = keras.Model(inputs=[sketch_in, photo_in], outputs=out, name="Sketch2Vision_FaceGAN_Discriminator")
    return model

if __name__ == "__main__":
    gen = build_facegan_generator()
    disc = build_facegan_discriminator()
    print("Sketch2Vision-FaceGAN Generator Parameters:", gen.count_params())
    print("Sketch2Vision-FaceGAN Discriminator Parameters:", disc.count_params())
    
    # Test forward pass
    dummy = tf.zeros([1, 256, 256, 3])
    fake = gen(dummy)
    pred = disc([dummy, fake])
    print("Forward test verified: Fake shape =", fake.shape, "| Patch pred shape =", pred.shape)
