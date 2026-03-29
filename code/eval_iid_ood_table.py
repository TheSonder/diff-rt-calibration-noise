import argparse
import json
import os
import pickle
import time

import numpy as np
import tensorflow as tf

from utils import (
    ale,
    deserialize_paths_as_tensor_dicts,
    ds_ray_trace,
    freq2time,
    init_scene,
    instantiate_receivers,
    load_model,
    place_transmitter_arrays,
    relative_abs_error,
    rms_delay_spread,
    split_dataset,
)
from trainable_materials import TrainableMaterials
from neural_materials import NeuralMaterials
from hybrid_materials import HybridMaterials


def evaluate_errors(scene, scaling_factor, params, test_set, batch_size, test_set_size, num_subcarriers, bandwidth, scattering):
    _, h_rt, h_meas = ds_ray_trace(
        scene,
        scaling_factor,
        params,
        test_set,
        batch_size,
        test_set_size,
        num_subcarriers,
        bandwidth,
        scattering,
    )

    powers_errors = []
    delay_spread_errors = []
    for tx in (0, 1):
        h_rt_ = h_rt[:, tx]
        h_meas_ = h_meas[:, tx]

        pow_rt = tf.reduce_sum(tf.square(tf.abs(h_rt_)), axis=-1)
        pow_meas = tf.reduce_sum(tf.square(tf.abs(h_meas_)), axis=-1)
        powers_errors.append(ale(pow_rt, pow_meas))

        h_rt_t, t_rt = freq2time(h_rt_)
        ds_rt = rms_delay_spread(h_rt_t, t_rt * 1e9)

        h_meas_t, t_meas = freq2time(h_meas_)
        ds_meas = rms_delay_spread(h_meas_t, t_meas * 1e9)
        delay_spread_errors.append(relative_abs_error(ds_rt, ds_meas))

    powers_errors = tf.concat(powers_errors, axis=0).numpy()
    delay_spread_errors = tf.concat(delay_spread_errors, axis=0).numpy()
    return powers_errors, delay_spread_errors


def summarize_errors(power_err, ds_err):
    return {
        "power_ale_mean_db": float(np.mean(power_err)),
        "power_ale_median_db": float(np.median(power_err)),
        "power_ale_p90_db": float(np.percentile(power_err, 90)),
        "ds_rae_mean": float(np.mean(ds_err)),
        "ds_rae_median": float(np.median(ds_err)),
        "ds_rae_p90": float(np.percentile(ds_err, 90)),
    }


def load_test_set(dataset_filename, dataset_size, training_set_size, validation_set_size, test_set_size, split_mode, shuffle_seed, spatial_axis):
    dataset = tf.data.TFRecordDataset([dataset_filename]).map(deserialize_paths_as_tensor_dicts)
    _, _, test_set = split_dataset(
        dataset,
        dataset_size,
        training_set_size,
        validation_set_size,
        test_set_size,
        shuffle_seed=shuffle_seed,
        split_mode=split_mode,
        spatial_axis=spatial_axis,
        spatial_train_side="low",
        position_item_index=0,
    )
    return test_set


def eval_itu(params, test_set, args):
    scene = init_scene(params["scene_name"], use_tx_array=True)
    place_transmitter_arrays(scene, [1, 2])
    instantiate_receivers(scene, args.batch_size)

    with open(os.path.join(args.checkpoints_dir, "itu_materials"), "rb") as f:
        scaling_factor = pickle.load(f)

    power_err, ds_err = evaluate_errors(
        scene,
        scaling_factor,
        params,
        test_set,
        args.batch_size,
        args.test_set_size,
        args.num_subcarriers,
        args.bandwidth,
        scattering=False,
    )
    return summarize_errors(power_err, ds_err)


def eval_learned(params, test_set, args):
    scene = init_scene(params["scene_name"], use_tx_array=True)
    place_transmitter_arrays(scene, [1, 2])
    instantiate_receivers(scene, args.batch_size)

    num_objects = len(scene.objects)
    learned_mat = TrainableMaterials(scene, num_objects, embedding_size=30, learn_scattering=False)
    learned_mat(tf.zeros([1], tf.int32), tf.zeros([1, 3], tf.float32))
    scaling_factor = load_model(learned_mat, os.path.join(args.checkpoints_dir, "learned_materials"))
    scene.radio_material_callable = learned_mat

    power_err, ds_err = evaluate_errors(
        scene,
        scaling_factor,
        params,
        test_set,
        args.batch_size,
        args.test_set_size,
        args.num_subcarriers,
        args.bandwidth,
        scattering=False,
    )
    return summarize_errors(power_err, ds_err)


def eval_neural(params, test_set, args):
    scene = init_scene(params["scene_name"], use_tx_array=True)
    place_transmitter_arrays(scene, [1, 2])
    instantiate_receivers(scene, args.batch_size)

    neural_mat = NeuralMaterials(scene, learn_scattering=False)
    neural_mat(tf.zeros([1], tf.int32), tf.zeros([1, 3]))
    scaling_factor = load_model(neural_mat, os.path.join(args.checkpoints_dir, "neural_materials"))
    scene.radio_material_callable = neural_mat

    power_err, ds_err = evaluate_errors(
        scene,
        scaling_factor,
        params,
        test_set,
        args.batch_size,
        args.test_set_size,
        args.num_subcarriers,
        args.bandwidth,
        scattering=False,
    )
    return summarize_errors(power_err, ds_err)


def eval_hybrid(params, test_set, args):
    scene = init_scene(params["scene_name"], use_tx_array=True)
    place_transmitter_arrays(scene, [1, 2])
    instantiate_receivers(scene, args.batch_size)

    num_objects = len(scene.objects)
    hybrid_mat = HybridMaterials(
        scene,
        num_objects=num_objects,
        embedding_size=args.hybrid_embedding_size,
        pos_encoding_size=args.hybrid_pos_encoding_size,
        object_embedding_size=args.hybrid_object_embedding_size,
        residual_hidden_units=args.hybrid_hidden_units,
        residual_hidden_layers=args.hybrid_hidden_layers,
        residual_scale_eps=args.hybrid_residual_scale_eps,
        residual_scale_sigma=args.hybrid_residual_scale_sigma,
        gate_bias_init=args.hybrid_gate_bias_init,
        learn_scattering=False,
    )
    hybrid_mat(tf.zeros([1], tf.int32), tf.zeros([1, 3], tf.float32))
    scaling_factor = load_model(hybrid_mat, os.path.join(args.checkpoints_dir, args.hybrid_checkpoint_name))
    scene.radio_material_callable = hybrid_mat

    power_err, ds_err = evaluate_errors(
        scene,
        scaling_factor,
        params,
        test_set,
        args.batch_size,
        args.test_set_size,
        args.num_subcarriers,
        args.bandwidth,
        scattering=False,
    )
    return summarize_errors(power_err, ds_err)


def to_markdown_table(rows):
    headers = [
        "split",
        "model",
        "power_ale_mean_db",
        "power_ale_median_db",
        "ds_rae_mean",
        "ds_rae_median",
    ]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(r["split"]),
                    str(r["model"]),
                    f"{r['power_ale_mean_db']:.4f}",
                    f"{r['power_ale_median_db']:.4f}",
                    f"{r['ds_rae_mean']:.4f}",
                    f"{r['ds_rae_median']:.4f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-filename", type=str, default="../data/traced_paths/dichasus-dc01.tfrecords")
    p.add_argument("--params-filename", type=str, default="../data/traced_paths/dichasus-dc01.json")
    p.add_argument("--checkpoints-dir", type=str, default="../checkpoints")
    p.add_argument("--out-dir", type=str, default="../results/measurements")

    p.add_argument("--dataset-size", type=int, default=10000)
    p.add_argument("--training-set-size", type=int, default=5000)
    p.add_argument("--validation-set-size", type=int, default=100)
    p.add_argument("--test-set-size", type=int, default=4900)

    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-subcarriers", type=int, default=1024)
    p.add_argument("--bandwidth", type=float, default=50e6)

    p.add_argument("--shuffle-seed", type=int, default=42)
    p.add_argument("--spatial-axis", type=int, default=1)
    p.add_argument("--hybrid-checkpoint-name", type=str, default="")
    p.add_argument("--hybrid-embedding-size", type=int, default=30)
    p.add_argument("--hybrid-pos-encoding-size", type=int, default=6)
    p.add_argument("--hybrid-object-embedding-size", type=int, default=8)
    p.add_argument("--hybrid-hidden-units", type=int, default=64)
    p.add_argument("--hybrid-hidden-layers", type=int, default=2)
    p.add_argument("--hybrid-residual-scale-eps", type=float, default=0.15)
    p.add_argument("--hybrid-residual-scale-sigma", type=float, default=0.15)
    p.add_argument("--hybrid-gate-bias-init", type=float, default=-2.0)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.params_filename, "r") as f:
        params = json.load(f)

    split_cfg = {
        "IID-random": "random",
        "OOD-spatial": "spatial",
    }

    model_fns = {
        "ITU Materials": eval_itu,
        "Learned Materials": eval_learned,
        "Neural Materials": eval_neural,
    }
    if args.hybrid_checkpoint_name:
        model_fns["Hybrid Materials"] = eval_hybrid

    rows = []
    for split_name, split_mode in split_cfg.items():
        print(f"[split] {split_name} ({split_mode})")
        test_set = load_test_set(
            args.dataset_filename,
            args.dataset_size,
            args.training_set_size,
            args.validation_set_size,
            args.test_set_size,
            split_mode,
            args.shuffle_seed,
            args.spatial_axis,
        )

        for model_name, fn in model_fns.items():
            print(f"  [model] {model_name}")
            t0 = time.time()
            metrics = fn(params, test_set, args)
            dt = time.time() - t0
            row = {
                "split": split_name,
                "split_mode": split_mode,
                "model": model_name,
                "runtime_sec": float(dt),
            }
            row.update(metrics)
            rows.append(row)
            print(f"    done in {dt:.1f}s | power_ale_mean={row['power_ale_mean_db']:.4f}, ds_rae_mean={row['ds_rae_mean']:.4f}")

    out_json = os.path.join(args.out_dir, "iid_ood_main_table.json")
    out_csv = os.path.join(args.out_dir, "iid_ood_main_table.csv")
    out_md = os.path.join(args.out_dir, "iid_ood_main_table.md")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    with open(out_csv, "w", encoding="utf-8") as f:
        headers = list(rows[0].keys())
        f.write(",".join(headers) + "\n")
        for r in rows:
            f.write(",".join(str(r[h]) for h in headers) + "\n")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write(to_markdown_table(rows))

    print("saved:", out_json)
    print("saved:", out_csv)
    print("saved:", out_md)


if __name__ == "__main__":
    main()
