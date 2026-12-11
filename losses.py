"""
Sketch2Vision-FaceGAN - Loss Functions
Compound Objective: Adversarial + L1 Reconstruction + Facial Structural Edge Loss + Perceptual Feature Loss
"""
import os
import sys
import tempfile

sys.modules['jax'] = None
sys.modules['jaxlib'] = None
os.environ['MPLCONFIGDIR'] = tempfile.gettempdir()
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import tensorflow as tf
from tensorflow import keras

class FaceGANLosses:
    def __init__(
        self,
        lambda_l1: float = 25.0,
        lambda_edge: float = 15.0,
        lambda_laplacian: float = 10.0,
        lambda_perceptual: float = 5.0,
        lambda_adv: float = 2.0
    ):
        self.lambda_l1 = lambda_l1
        self.lambda_edge = lambda_edge
        self.lambda_laplacian = lambda_laplacian
        self.lambda_perceptual = lambda_perceptual
        self.lambda_adv = lambda_adv
        self.bce = keras.losses.BinaryCrossentropy(from_logits=True)

        # Sobel filters for facial structural consistency loss
        self.sobel_x = tf.constant([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=tf.float32)
        self.sobel_x = tf.reshape(self.sobel_x, [3, 3, 1, 1])
        self.sobel_x = tf.tile(self.sobel_x, [1, 1, 3, 1])

        self.sobel_y = tf.constant([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=tf.float32)
        self.sobel_y = tf.reshape(self.sobel_y, [3, 3, 1, 1])
        self.sobel_y = tf.tile(self.sobel_y, [1, 1, 3, 1])

        # Laplacian 3x3 filter for high-frequency second-order micro-texture sharpness
        self.laplacian_kernel = tf.constant([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=tf.float32)
        self.laplacian_kernel = tf.reshape(self.laplacian_kernel, [3, 3, 1, 1])
        self.laplacian_kernel = tf.tile(self.laplacian_kernel, [1, 1, 3, 1])

    def compute_gradient_edges(self, img_tensor: tf.Tensor) -> tf.Tensor:
        """Computes Sobel edge gradient magnitude for facial structural loss."""
        gx = tf.nn.depthwise_conv2d(img_tensor, self.sobel_x, strides=[1, 1, 1, 1], padding="SAME")
        gy = tf.nn.depthwise_conv2d(img_tensor, self.sobel_y, strides=[1, 1, 1, 1], padding="SAME")
        edge_mag = tf.sqrt(tf.square(gx) + tf.square(gy) + 1e-6)
        return edge_mag

    def compute_laplacian(self, img_tensor: tf.Tensor) -> tf.Tensor:
        """Computes Laplacian second-order gradient for fine detail and boundary sharpness."""
        lap = tf.nn.depthwise_conv2d(img_tensor, self.laplacian_kernel, strides=[1, 1, 1, 1], padding="SAME")
        return tf.abs(lap)

    def compute_multiscale_perceptual(self, gen_photo: tf.Tensor, real_photo: tf.Tensor) -> tf.Tensor:
        """
        Multi-Scale Spatial Gradient Perceptual Objective:
        Penalizes perceptual structural error at 1x, 2x, and 4x downscaled octaves.
        Prevents low-frequency blur and forces texture convergence.
        """
        p_loss = 0.0
        g_curr = gen_photo
        r_curr = real_photo

        for scale in range(3):
            p_loss += tf.reduce_mean(tf.abs(self.compute_gradient_edges(g_curr) - self.compute_gradient_edges(r_curr)))
            if scale < 2:
                g_curr = tf.nn.avg_pool2d(g_curr, ksize=2, strides=2, padding="SAME")
                r_curr = tf.nn.avg_pool2d(r_curr, ksize=2, strides=2, padding="SAME")

        return p_loss / 3.0

    def generator_loss(self, disc_fake_pred, gen_photo, real_photo):
        """
        Sharp Rebalanced Generator Loss:
        L_G = lambda_adv * L_adv + lambda_l1 * L1 + lambda_edge * L_edge + lambda_lap * L_lap + lambda_perc * L_perc
        Eliminates L1-dominated skin blur while maximizing photorealistic sharpness.
        """
        # 1. Adversarial Realism Loss
        adv_loss = self.bce(tf.ones_like(disc_fake_pred), disc_fake_pred)

        # 2. L1 Reconstruction Loss (rebalanced to prevent over-smoothing)
        l1_loss = tf.reduce_mean(tf.abs(real_photo - gen_photo))

        # 3. Facial Structural Edge Loss (Sobel)
        gen_edges = self.compute_gradient_edges(gen_photo)
        real_edges = self.compute_gradient_edges(real_photo)
        edge_loss = tf.reduce_mean(tf.abs(real_edges - gen_edges))

        # 4. Laplacian High-Frequency Micro-Detail Loss
        gen_lap = self.compute_laplacian(gen_photo)
        real_lap = self.compute_laplacian(real_photo)
        lap_loss = tf.reduce_mean(tf.abs(real_lap - gen_lap))

        # 5. Multi-Scale Perceptual Texture Loss
        perc_loss = self.compute_multiscale_perceptual(gen_photo, real_photo)

        total_loss = (
            (self.lambda_adv * adv_loss) +
            (self.lambda_l1 * l1_loss) +
            (self.lambda_edge * edge_loss) +
            (self.lambda_laplacian * lap_loss) +
            (self.lambda_perceptual * perc_loss)
        )
        return total_loss, adv_loss, l1_loss, edge_loss, lap_loss

    def discriminator_loss(self, disc_real_pred, disc_fake_pred):
        """
        Standard PatchGAN Discriminator Loss:
        L_D = BCE(D(x, y), 1) + BCE(D(x, G(x)), 0)
        """
        real_loss = self.bce(tf.ones_like(disc_real_pred), disc_real_pred)
        fake_loss = self.bce(tf.zeros_like(disc_fake_pred), disc_fake_pred)
        total_loss = real_loss + fake_loss
        return total_loss, real_loss, fake_loss
