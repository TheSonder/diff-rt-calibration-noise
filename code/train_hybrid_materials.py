import datetime
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
import sionna

from hybrid_materials import HybridMaterials
from utils import (
    batchify,
    calibration_composite_loss,
    cir_to_ofdm_channel,
    deserialize_paths_as_tensor_dicts,
    delay_spread_loss,
    init_scene,
    instantiate_receivers,
    mse_power_scaling_factor,
    place_transmitter_arrays,
    power_loss,
    save_model,
    set_receiver_positions,
    split_dataset,
    subcarrier_frequencies,
    tensor_dicts_to_traced_paths,
)


def configure_tf():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            tf.config.experimental.set_memory_growth(gpus[0], True)
        except RuntimeError:
            pass
    tf.get_logger().setLevel("ERROR")


def get_env_int(name, default):
    return int(os.environ.get(name, str(default)))


def get_env_float(name, default):
    return float(os.environ.get(name, str(default)))


def get_env_bool(name, default=False):
    default_val = "1" if default else "0"
    return os.environ.get(name, default_val) == "1"


def main():
    configure_tf()

    training_name = os.environ.get("TRAINING_NAME", "hybrid_materials")
    dataset_name = "../data/traced_paths/dichasus-dc01"
    dataset_filename = dataset_name + ".tfrecords"
    params_filename = dataset_name + ".json"

    batch_size = get_env_int("BATCH_SIZE", 4)
    learning_rate = get_env_float("LEARNING_RATE", 1e-3)
    num_iterations = get_env_int("NUM_ITERATIONS", 10000)
    seed = get_env_int("RUN_SEED", 42)
    delta = get_env_float("SCALING_EMA", 0.999)
    lambda_ds_loss = get_env_float("LAMBDA_DS_LOSS", 1.0)
    lambda_pow_loss = get_env_float("LAMBDA_POW_LOSS", 1.0)
    lambda_path_loss = get_env_float("LAMBDA_PATH_LOSS", 0.0)
    use_uncertainty_aware_loss = get_env_bool("USE_UNCERTAINTY_AWARE_LOSS", False)
    uncertainty_min_weight = get_env_float("UNCERTAINTY_MIN_WEIGHT", 0.25)
    uncertainty_max_weight = get_env_float("UNCERTAINTY_MAX_WEIGHT", 4.0)
    lambda_residual_reg = get_env_float("LAMBDA_HYBRID_RESIDUAL_REG", 1e-4)
    lambda_gate_reg = get_env_float("LAMBDA_HYBRID_GATE_REG", 5e-4)
    hybrid_freeze_base_steps = get_env_int("HYBRID_FREEZE_BASE_STEPS", 2000)
    hybrid_finetune_base_lr_scale = get_env_float("HYBRID_FINETUNE_BASE_LR_SCALE", 0.2)

    hybrid_embedding_size = get_env_int("HYBRID_EMBEDDING_SIZE", 30)
    hybrid_pos_encoding_size = get_env_int("HYBRID_POS_ENCODING_SIZE", 6)
    hybrid_object_embedding_size = get_env_int("HYBRID_OBJECT_EMBEDDING_SIZE", 8)
    hybrid_hidden_units = get_env_int("HYBRID_HIDDEN_UNITS", 64)
    hybrid_hidden_layers = get_env_int("HYBRID_HIDDEN_LAYERS", 2)
    hybrid_residual_scale_eps = get_env_float("HYBRID_RESIDUAL_SCALE_EPS", 0.15)
    hybrid_residual_scale_sigma = get_env_float("HYBRID_RESIDUAL_SCALE_SIGMA", 0.15)
    hybrid_gate_bias_init = get_env_float("HYBRID_GATE_BIAS_INIT", -2.0)
    hybrid_init_from_learned = get_env_bool("HYBRID_INIT_FROM_LEARNED", True)
    hybrid_base_ckpt = os.environ.get("HYBRID_BASE_CKPT", "")

    validation_set_size = 100
    test_set_size = 4900
    training_set_size = 5000
    dataset_size = 10000
    num_subcarriers = 1024
    bandwidth = 50e6
    frequencies = subcarrier_frequencies(num_subcarriers, bandwidth / num_subcarriers)

    with open(params_filename, "r") as f:
        params = json.load(f)
    scene_name = params["scene_name"]

    dataset = tf.data.TFRecordDataset([dataset_filename]).map(deserialize_paths_as_tensor_dicts)
    training_set, validation_set, _ = split_dataset(
        dataset,
        dataset_size,
        training_set_size,
        validation_set_size,
        test_set_size,
    )

    tf.random.set_seed(seed)
    np.random.seed(seed)
    training_set_iter = iter(training_set.shuffle(256, seed=seed).batch(batch_size).repeat(-1))
    validation_set_iter = iter(validation_set.batch(batch_size).repeat(-1))
    num_validation_iter = max(validation_set_size // batch_size, 1)

    scene = init_scene(scene_name, use_tx_array=True)
    place_transmitter_arrays(scene, [1, 2])
    instantiate_receivers(scene, batch_size)

    hybrid_mat = HybridMaterials(
        scene,
        num_objects=len(scene.objects),
        embedding_size=hybrid_embedding_size,
        pos_encoding_size=hybrid_pos_encoding_size,
        object_embedding_size=hybrid_object_embedding_size,
        residual_hidden_units=hybrid_hidden_units,
        residual_hidden_layers=hybrid_hidden_layers,
        residual_scale_eps=hybrid_residual_scale_eps,
        residual_scale_sigma=hybrid_residual_scale_sigma,
        gate_bias_init=hybrid_gate_bias_init,
        learn_scattering=False,
    )
    hybrid_mat(tf.zeros([1], tf.int32), tf.zeros([1, 3], tf.float32))
    scene.radio_material_callable = hybrid_mat

    optimizer = tf.keras.optimizers.Adam(learning_rate)
    scaling_factor = tf.Variable(6e-9, dtype=tf.float32, trainable=False)

    if hybrid_init_from_learned and hybrid_base_ckpt and os.path.exists(hybrid_base_ckpt):
        scaling_factor.assign(float(hybrid_mat.load_base_from_learned_checkpoint(hybrid_base_ckpt)))
        print(f"[warm-start] loaded base branch from {hybrid_base_ckpt}")
    elif hybrid_init_from_learned:
        print(f"[warm-start] skipped, missing checkpoint: {hybrid_base_ckpt}")
    print(
        "[hybrid-v5] sparse gated residual "
        f"(object_embedding_size={hybrid_object_embedding_size}, "
        f"eps_scale={hybrid_residual_scale_eps}, "
        f"sigma_scale={hybrid_residual_scale_sigma}, "
        f"lambda_residual_reg={lambda_residual_reg}, "
        f"lambda_gate_reg={lambda_gate_reg}, "
        f"gate_bias_init={hybrid_gate_bias_init}, "
        f"freeze_base_steps={hybrid_freeze_base_steps}, "
        f"finetune_base_lr_scale={hybrid_finetune_base_lr_scale})"
    )

    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    train_log_dir = os.path.join("../tb_logs/", training_name, current_time)
    train_summary_writer = tf.summary.create_file_writer(train_log_dir)
    weights_filename = os.path.join("../checkpoints/", training_name)
    residual_vars = hybrid_mat.residual_trainable_variables()
    base_vars = hybrid_mat.base_trainable_variables()
    optimizer.build(residual_vars + base_vars)

    @tf.function
    def _forward_losses(rx_pos, h_meas, traced_paths):
        set_receiver_positions(scene, rx_pos)
        traced_paths = tensor_dicts_to_traced_paths(scene, traced_paths)
        paths = scene.compute_fields(
            *traced_paths,
            scat_random_phases=False,
            check_scene=False,
        )
        a, tau = paths.cir(scattering=False)
        h_rt = cir_to_ofdm_channel(frequencies, a, tau)
        h_rt = tf.squeeze(h_rt, axis=[0, 2, 5])
        h_rt /= tf.complex(tf.sqrt(tf.cast(num_subcarriers, tf.float32)), 0.0)

        scaling_factor.assign(delta * scaling_factor + (1 - delta) * mse_power_scaling_factor(h_rt, h_meas))
        h_meas_scaled = h_meas * tf.complex(tf.sqrt(scaling_factor), 0.0)

        h_rt_flat = sionna.utils.flatten_dims(h_rt, 3, 0)
        h_meas_flat = sionna.utils.flatten_dims(h_meas_scaled, 3, 0)
        loss_main, loss_ds, loss_pow, loss_path, loss_weight_mean = calibration_composite_loss(
            h_rt_flat,
            h_meas_flat,
            lambda_ds=lambda_ds_loss,
            lambda_pow=lambda_pow_loss,
            lambda_path=lambda_path_loss,
            use_uncertainty_aware=use_uncertainty_aware_loss,
            uncertainty_min_weight=uncertainty_min_weight,
            uncertainty_max_weight=uncertainty_max_weight,
        )
        loss_residual_reg = hybrid_mat.residual_parameter_l2()
        loss_gate_reg = hybrid_mat.gate_parameter_l1()
        loss_total = loss_main + lambda_residual_reg * loss_residual_reg + lambda_gate_reg * loss_gate_reg
        return loss_total, loss_ds, loss_pow, loss_path, loss_weight_mean, loss_residual_reg, loss_gate_reg

    @tf.function
    def training_step_residual(rx_pos, h_meas, traced_paths):
        with tf.GradientTape() as tape:
            losses = _forward_losses(rx_pos, h_meas, traced_paths)

        grads = tape.gradient(losses[0], residual_vars, unconnected_gradients=tf.UnconnectedGradients.ZERO)
        optimizer.apply_gradients(zip(grads, residual_vars))
        return (*losses, tf.identity(scaling_factor))

    @tf.function
    def training_step_finetune(rx_pos, h_meas, traced_paths):
        with tf.GradientTape(persistent=True) as tape:
            losses = _forward_losses(rx_pos, h_meas, traced_paths)

        residual_grads = tape.gradient(losses[0], residual_vars, unconnected_gradients=tf.UnconnectedGradients.ZERO)
        base_grads = tape.gradient(losses[0], base_vars, unconnected_gradients=tf.UnconnectedGradients.ZERO)
        del tape
        if hybrid_finetune_base_lr_scale != 1.0:
            base_grads = [
                None if g is None else g * hybrid_finetune_base_lr_scale
                for g in base_grads
            ]
        optimizer.apply_gradients(
            list(zip(residual_grads, residual_vars)) + list(zip(base_grads, base_vars))
        )
        return (*losses, tf.identity(scaling_factor))

    @tf.function
    def evaluation_step(rx_pos, h_meas, traced_paths, scaling_factor_value):
        set_receiver_positions(scene, rx_pos)
        traced_paths = tensor_dicts_to_traced_paths(scene, traced_paths)
        paths = scene.compute_fields(
            *traced_paths,
            scat_random_phases=False,
            check_scene=False,
        )
        a, tau = paths.cir(scattering=False)
        h_rt = cir_to_ofdm_channel(frequencies, a, tau)
        h_rt = tf.squeeze(h_rt, axis=[0, 2, 5])
        h_rt /= tf.complex(tf.sqrt(tf.cast(num_subcarriers, tf.float32)), 0.0)

        h_meas_scaled = h_meas * tf.complex(tf.sqrt(scaling_factor_value), 0.0)
        h_rt_flat = sionna.utils.flatten_dims(h_rt, 3, 0)
        h_meas_flat = sionna.utils.flatten_dims(h_meas_scaled, 3, 0)
        loss_ds = delay_spread_loss(h_rt_flat, h_meas_flat)
        loss_pow = power_loss(h_rt_flat, h_meas_flat)
        return loss_ds, loss_pow

    for step in range(num_iterations):
        next_item = next(training_set_iter, None)
        rx_pos, h_meas, traced_paths = next_item[0], next_item[1], next_item[2:]
        if rx_pos.shape[0] != batch_size:
            continue
        traced_paths = batchify(traced_paths)

        in_residual_phase = step < hybrid_freeze_base_steps
        if in_residual_phase:
            tr_out = training_step_residual(rx_pos, h_meas, traced_paths)
        else:
            tr_out = training_step_finetune(rx_pos, h_meas, traced_paths)
        loss_total, loss_ds, loss_pow, loss_path, loss_weight_mean, loss_residual_reg, loss_gate_reg, scaling_factor_value = tr_out

        if (step % 100) == 0:
            with train_summary_writer.as_default():
                tf.summary.scalar("phase_residual_only", float(in_residual_phase), step=step)
                tf.summary.scalar("loss_total_training", loss_total.numpy(), step=step)
                tf.summary.scalar("loss_ds_training", loss_ds.numpy(), step=step)
                tf.summary.scalar("loss_pow_training", loss_pow.numpy(), step=step)
                tf.summary.scalar("loss_path_training", loss_path.numpy(), step=step)
                tf.summary.scalar("loss_weight_mean_training", loss_weight_mean.numpy(), step=step)
                tf.summary.scalar("loss_residual_reg_training", loss_residual_reg.numpy(), step=step)
                tf.summary.scalar("loss_gate_reg_training", loss_gate_reg.numpy(), step=step)
                tf.summary.scalar("scaling_factor", scaling_factor_value.numpy(), step=step)
                save_model(scene.radio_material_callable, weights_filename, scaling_factor=float(scaling_factor_value.numpy()))

        if ((step + 1) % 1000) == 0:
            eval_loss_ds = 0.0
            eval_loss_pow = 0.0
            valid_iters = 0
            for _ in range(num_validation_iter):
                next_item = next(validation_set_iter, None)
                rx_pos, h_meas, traced_paths = next_item[0], next_item[1], next_item[2:]
                if rx_pos.shape[0] != batch_size:
                    continue
                traced_paths = batchify(traced_paths)
                loss_ds_eval, loss_pow_eval = evaluation_step(rx_pos, h_meas, traced_paths, scaling_factor_value)
                eval_loss_ds += loss_ds_eval
                eval_loss_pow += loss_pow_eval
                valid_iters += 1
            if valid_iters > 0:
                eval_loss_ds /= float(valid_iters)
                eval_loss_pow /= float(valid_iters)
                with train_summary_writer.as_default():
                    tf.summary.scalar("loss_ds_validation", eval_loss_ds.numpy(), step=step)
                    tf.summary.scalar("loss_pow_validation", eval_loss_pow.numpy(), step=step)

    save_model(scene.radio_material_callable, weights_filename, scaling_factor=float(scaling_factor.numpy()))
    print(f"saved: {weights_filename}")


if __name__ == "__main__":
    main()
