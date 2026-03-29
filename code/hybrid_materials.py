import pickle

import tensorflow as tf
from tensorflow.keras.layers import Dense, Embedding, Layer

from sionna import DIELECTRIC_PERMITTIVITY_VACUUM, PI
from sionna.utils import expand_to_rank, flatten_last_dims


class HybridMaterials(Layer):
    """Object-anchored residual neural materials.

    The base branch matches ``TrainableMaterials`` and provides one global set of
    material latents per object. The residual branch predicts local latent
    corrections together with a sparse activation gate. This keeps the stronger
    point-wise expressiveness of early Hybrid variants while reducing
    over-correction on OOD regions.
    """

    def __init__(
        self,
        scene,
        num_objects,
        embedding_size=30,
        pos_encoding_size=6,
        object_embedding_size=8,
        residual_hidden_units=64,
        residual_hidden_layers=2,
        residual_scale_eps=0.15,
        residual_scale_sigma=0.15,
        gate_bias_init=-2.0,
        learn_scattering=False,
    ):
        super().__init__()
        self.frequency = scene.frequency
        self.num_objects = num_objects
        self.embedding_size = embedding_size
        self.pos_encoding_size = pos_encoding_size
        self.object_embedding_size = object_embedding_size
        self.residual_hidden_units = residual_hidden_units
        self.residual_hidden_layers = residual_hidden_layers
        self.residual_scale_eps = float(residual_scale_eps)
        self.residual_scale_sigma = float(residual_scale_sigma)
        self.gate_bias_init = float(gate_bias_init)
        self.learn_scattering = learn_scattering
        self.start_id = tf.reduce_min([obj.object_id for obj in scene.objects.values()])

        bbox = scene.mi_scene.bbox()
        x_min = bbox.min.x
        y_min = bbox.min.y
        z_min = bbox.min.z
        x_max = bbox.max.x
        y_max = bbox.max.y
        z_max = bbox.max.z
        self.center = tf.constant(
            [0.5 * (x_max + x_min), 0.5 * (y_max + y_min), 0.5 * (z_max + z_min)],
            tf.float32,
        )
        scale = tf.constant(
            [0.5 * (x_max - x_min), 0.5 * (y_max - y_min), 0.5 * (z_max - z_min)],
            tf.float32,
        )
        self.scale = tf.reduce_max(scale)

    def complex_relative_permittivity(self, eta_prime, sigma):
        epsilon_0 = DIELECTRIC_PERMITTIVITY_VACUUM
        omega = tf.cast(2.0 * PI * self.frequency, tf.float32)
        return tf.complex(eta_prime, -tf.math.divide_no_nan(sigma, epsilon_0 * omega))

    def build(self, input_shape):
        self._v = tf.Variable(
            tf.initializers.GlorotUniform()(shape=(1, self.embedding_size)),
            name="mat-nn-v",
        )
        self._w = tf.Variable(
            tf.initializers.GlorotUniform()(shape=(self.embedding_size, 4 * self.num_objects)),
            name="mat-nn-w",
        )

        self.object_embedding = Embedding(
            self.num_objects,
            self.object_embedding_size,
            embeddings_initializer="zeros",
            name="hybrid-object-embedding",
        )

        self.residual_layers = []
        for i in range(self.residual_hidden_layers):
            self.residual_layers.append(
                Dense(
                    self.residual_hidden_units,
                    activation="relu",
                    name=f"hybrid-residual-dense-{i}",
                )
            )

        self.residual_out = Dense(
            2,
            activation=None,
            kernel_initializer="zeros",
            bias_initializer="zeros",
            name="hybrid-residual-out",
        )
        self.gate_out = Dense(
            1,
            activation=None,
            kernel_initializer="zeros",
            bias_initializer=tf.keras.initializers.Constant(self.gate_bias_init),
            name="hybrid-residual-gate-out",
        )

    def _normalize_object_id(self, object_id):
        object_id = tf.cast(object_id, tf.int32)
        object_id -= tf.cast(self.start_id, tf.int32)
        return tf.clip_by_value(object_id, 0, self.num_objects - 1)

    def to_unit_bbox(self, x):
        center_ = expand_to_rank(self.center, tf.rank(x), 0)
        return (x - center_) / self.scale

    def pos_enc(self, x):
        x = tf.expand_dims(x, axis=-1)
        indices = tf.range(self.pos_encoding_size, dtype=tf.float32)
        indices = expand_to_rank(indices, tf.rank(x), 0)
        enc = tf.pow(2.0, indices) * PI * x
        enc = tf.concat([tf.math.cos(enc), tf.math.sin(enc)], axis=-1)
        return flatten_last_dims(enc, 2)

    def _base_latents(self):
        eps, sigma, scat, xpd = tf.split(tf.squeeze(tf.matmul(self._v, self._w)), 4, axis=0)
        return eps, sigma, scat, xpd

    def _residual_latents(self, object_id, points):
        obj = self._normalize_object_id(object_id)
        point_features = self.pos_enc(self.to_unit_bbox(points))
        object_features = self.object_embedding(obj)
        x = tf.concat([point_features, object_features], axis=-1)
        for layer in self.residual_layers:
            x = layer(x)
        delta = tf.math.tanh(self.residual_out(x))
        gate = tf.math.sigmoid(self.gate_out(x))
        gated_delta = gate * delta
        return gated_delta[..., 0], gated_delta[..., 1], tf.squeeze(gate, axis=-1)

    def _map_to_material_params(self, z_eps, z_sigma, z_scat, z_xpd):
        eps = tf.exp(tf.clip_by_value(z_eps, tf.math.log(1e-3), tf.math.log(200.0))) + 1.0
        sigma = tf.exp(tf.clip_by_value(z_sigma, tf.math.log(1e-3), tf.math.log(1e6)))
        scat = tf.clip_by_value(tf.math.sigmoid(z_scat), 1e-3, 1 - 1e-3)
        xpd = tf.clip_by_value(tf.math.sigmoid(z_xpd), 1e-3, 1 - 1e-3)
        return eps, sigma, scat, xpd

    def call(self, object_id, points):
        obj = self._normalize_object_id(object_id)
        z_eps_all, z_sigma_all, z_scat_all, z_xpd_all = self._base_latents()

        z_eps = tf.gather(z_eps_all, obj)
        z_sigma = tf.gather(z_sigma_all, obj)
        z_scat = tf.gather(z_scat_all, obj)
        z_xpd = tf.gather(z_xpd_all, obj)

        d_eps, d_sigma, _ = self._residual_latents(obj, points)
        z_eps = z_eps + self.residual_scale_eps * d_eps
        z_sigma = z_sigma + self.residual_scale_sigma * d_sigma

        eps, sigma, scat, xpd = self._map_to_material_params(z_eps, z_sigma, z_scat, z_xpd)
        eta = self.complex_relative_permittivity(eps, sigma)

        if not self.learn_scattering:
            scat = tf.zeros_like(scat)
            xpd = tf.zeros_like(xpd)

        return eta, scat, xpd

    def residual_parameter_l2(self):
        vars_ = self.residual_trainable_variables()
        if not vars_:
            return tf.constant(0.0, dtype=tf.float32)
        return tf.add_n([tf.reduce_mean(tf.square(v)) for v in vars_])

    def gate_parameter_l1(self):
        vars_ = list(self.gate_out.trainable_variables)
        if not vars_:
            return tf.constant(0.0, dtype=tf.float32)
        return tf.add_n([tf.reduce_mean(tf.abs(v)) for v in vars_])

    def base_trainable_variables(self):
        return [self._v, self._w]

    def residual_trainable_variables(self):
        vars_ = list(self.object_embedding.trainable_variables)
        for layer in self.residual_layers:
            vars_.extend(layer.trainable_variables)
        vars_.extend(self.residual_out.trainable_variables)
        vars_.extend(self.gate_out.trainable_variables)
        return vars_

    def load_base_from_learned_weights(self, weights):
        if len(weights) < 2:
            raise ValueError("expected at least two tensors from a TrainableMaterials checkpoint")
        self._v.assign(tf.convert_to_tensor(weights[0], dtype=tf.float32))
        self._w.assign(tf.convert_to_tensor(weights[1], dtype=tf.float32))

    def load_base_from_learned_checkpoint(self, filename):
        with open(filename, "rb") as f:
            weights = pickle.load(f)
        scaling_factor = weights[-1]
        self.load_base_from_learned_weights(weights[:-1])
        return scaling_factor
