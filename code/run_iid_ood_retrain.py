import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.stats as stats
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


@dataclass
class ModelCfg:
    key: str
    train_target: str
    train_kind: str
    base_name: str
    batch_size: int


BASE_MODEL_CFGS = [
    ModelCfg(key="itu", train_target="ITU_Materials.ipynb", train_kind="notebook", base_name="itu_materials", batch_size=8),
    ModelCfg(key="learned", train_target="Learned_Materials.ipynb", train_kind="notebook", base_name="learned_materials", batch_size=8),
    ModelCfg(key="neural", train_target="Neural_Materials.ipynb", train_kind="notebook", base_name="neural_materials", batch_size=4),
]

HYBRID_MODEL_CFG = ModelCfg(
    key="hybrid",
    train_target="train_hybrid_materials.py",
    train_kind="script",
    base_name="hybrid_materials",
    batch_size=4,
)


def build_model_cfgs(include_hybrid: bool):
    cfgs = list(BASE_MODEL_CFGS)
    if include_hybrid:
        cfgs.append(HYBRID_MODEL_CFG)
    return cfgs


def filter_model_cfgs(model_cfgs, models_arg):
    if not models_arg.strip():
        return model_cfgs

    selected_keys = {part.strip().lower() for part in models_arg.split(",") if part.strip()}
    cfgs = [cfg for cfg in model_cfgs if cfg.key in selected_keys]
    if not cfgs:
        raise ValueError(f"--models selected no known models: {models_arg}")

    missing = selected_keys - {cfg.key for cfg in cfgs}
    if missing:
        raise ValueError(f"--models contains unknown models: {sorted(missing)}")
    return cfgs


def run_cmd(cmd, cwd=None, env=None):
    print("[cmd]", " ".join(cmd), flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=cwd, env=env, check=True)
    print(f"[done] {time.time()-t0:.1f}s", flush=True)


def execute_notebook(notebooks_dir, notebook_name, env):
    jupyter_bin = env.get("JUPYTER_BIN", "jupyter")
    cmd = [
        jupyter_bin,
        "nbconvert",
        "--to",
        "notebook",
        "--execute",
        "--inplace",
        notebook_name,
        "--ExecutePreprocessor.timeout=-1",
    ]
    run_cmd(cmd, cwd=str(notebooks_dir), env=env)


def execute_python_script(code_dir, script_name, env):
    python_bin = env.get("PYTHON_BIN", sys.executable or "python")
    cmd = [python_bin, script_name]
    run_cmd(cmd, cwd=str(code_dir), env=env)


def hybrid_model_kwargs_from_args(args):
    return {
        "embedding_size": args.hybrid_embedding_size,
        "pos_encoding_size": args.hybrid_pos_encoding_size,
        "object_embedding_size": args.hybrid_object_embedding_size,
        "residual_hidden_units": args.hybrid_hidden_units,
        "residual_hidden_layers": args.hybrid_hidden_layers,
        "residual_scale_eps": args.hybrid_residual_scale_eps,
        "residual_scale_sigma": args.hybrid_residual_scale_sigma,
        "gate_bias_init": args.hybrid_gate_bias_init,
        "learn_scattering": False,
    }


def build_test_set(dataset_filename, dataset_size, training_set_size, validation_set_size, test_set_size, split_mode, shuffle_seed, spatial_axis):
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


def evaluate_errors(scene, scaling_factor, params, test_set, batch_size, test_set_size, num_subcarriers, bandwidth):
    _, h_rt, h_meas = ds_ray_trace(
        scene,
        scaling_factor,
        params,
        test_set,
        batch_size,
        test_set_size,
        num_subcarriers,
        bandwidth,
        scattering=False,
    )

    # Keep metric post-processing on CPU to avoid GPU OOM when evaluating
    # the full test set (e.g., 4900 examples).
    with tf.device("/CPU:0"):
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

        power_err = tf.concat(powers_errors, axis=0).numpy()
        ds_err = tf.concat(delay_spread_errors, axis=0).numpy()

    return {
        "power_ale_mean_db": float(np.mean(power_err)),
        "power_ale_median_db": float(np.median(power_err)),
        "power_ale_p90_db": float(np.percentile(power_err, 90)),
        "ds_rae_mean": float(np.mean(ds_err)),
        "ds_rae_median": float(np.median(ds_err)),
        "ds_rae_p90": float(np.percentile(ds_err, 90)),
    }


def eval_model(model_key, ckpt_path, params, test_set, eval_batch_size, test_set_size, num_subcarriers, bandwidth, hybrid_kwargs):
    scene = init_scene(params["scene_name"], use_tx_array=True)
    place_transmitter_arrays(scene, [1, 2])
    instantiate_receivers(scene, eval_batch_size)

    if model_key == "itu":
        with open(ckpt_path, "rb") as f:
            scaling_factor = json.load(f) if ckpt_path.endswith('.json') else None
        if scaling_factor is None:
            with open(ckpt_path, "rb") as f:
                import pickle
                scaling_factor = pickle.load(f)
    elif model_key == "learned":
        num_objects = len(scene.objects)
        mat = TrainableMaterials(scene, num_objects, embedding_size=30, learn_scattering=False)
        mat(tf.zeros([1], tf.int32), tf.zeros([1, 3], tf.float32))
        scaling_factor = load_model(mat, ckpt_path)
        scene.radio_material_callable = mat
    elif model_key == "neural":
        mat = NeuralMaterials(scene, learn_scattering=False)
        mat(tf.zeros([1], tf.int32), tf.zeros([1, 3]))
        scaling_factor = load_model(mat, ckpt_path)
        scene.radio_material_callable = mat
    elif model_key == "hybrid":
        num_objects = len(scene.objects)
        mat = HybridMaterials(scene, num_objects=num_objects, **hybrid_kwargs)
        mat(tf.zeros([1], tf.int32), tf.zeros([1, 3], tf.float32))
        scaling_factor = load_model(mat, ckpt_path)
        scene.radio_material_callable = mat
    else:
        raise ValueError(model_key)

    return evaluate_errors(scene, scaling_factor, params, test_set, eval_batch_size, test_set_size, num_subcarriers, bandwidth)


def paired_significance(iid_values, ood_values, bootstrap_iters=5000, seed=42):
    iid = np.asarray(iid_values, dtype=np.float64)
    ood = np.asarray(ood_values, dtype=np.float64)
    diff = ood - iid

    t_stat, p_value = stats.ttest_rel(ood, iid)

    rng = np.random.default_rng(seed)
    n = len(diff)
    bs_means = np.empty(bootstrap_iters, dtype=np.float64)
    for i in range(bootstrap_iters):
        idx = rng.integers(0, n, size=n)
        bs_means[i] = diff[idx].mean()
    ci_low, ci_high = np.percentile(bs_means, [2.5, 97.5])

    return {
        "mean_diff_ood_minus_iid": float(diff.mean()),
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "bootstrap_ci95": [float(ci_low), float(ci_high)],
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=str, default="/home/sonder/Project/diff-rt-calibration-noise")
    p.add_argument("--seeds", type=str, default="1,2")
    p.add_argument("--base-iterations", type=int, default=10000)
    p.add_argument("--equal-sample-budget", action="store_true", default=True)
    p.add_argument("--shuffle-seed", type=int, default=42)

    p.add_argument("--dataset-size", type=int, default=10000)
    p.add_argument("--training-set-size", type=int, default=5000)
    p.add_argument("--validation-set-size", type=int, default=100)
    p.add_argument("--test-set-size", type=int, default=4900)

    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--num-subcarriers", type=int, default=1024)
    p.add_argument("--bandwidth", type=float, default=50e6)
    p.add_argument("--spatial-axis", type=int, default=1)

    p.add_argument("--lambda-ds-loss", type=float, default=1.0)
    p.add_argument("--lambda-pow-loss", type=float, default=1.0)
    p.add_argument("--lambda-path-loss", type=float, default=0.0)
    p.add_argument("--use-uncertainty-aware-loss", action="store_true")
    p.add_argument("--uncertainty-min-weight", type=float, default=0.25)
    p.add_argument("--uncertainty-max-weight", type=float, default=4.0)
    p.add_argument("--include-hybrid", action="store_true")
    p.add_argument("--models", type=str, default="")
    p.add_argument("--hybrid-init-from-learned", action="store_true", default=True)
    p.add_argument("--hybrid-no-init-from-learned", dest="hybrid_init_from_learned", action="store_false")
    p.add_argument("--hybrid-embedding-size", type=int, default=30)
    p.add_argument("--hybrid-pos-encoding-size", type=int, default=6)
    p.add_argument("--hybrid-object-embedding-size", type=int, default=8)
    p.add_argument("--hybrid-hidden-units", type=int, default=64)
    p.add_argument("--hybrid-hidden-layers", type=int, default=2)
    p.add_argument("--hybrid-residual-scale-eps", type=float, default=0.15)
    p.add_argument("--hybrid-residual-scale-sigma", type=float, default=0.15)
    p.add_argument("--hybrid-gate-bias-init", type=float, default=-2.0)
    p.add_argument("--hybrid-lambda-residual-reg", type=float, default=1e-4)
    p.add_argument("--hybrid-lambda-gate-reg", type=float, default=5e-4)
    p.add_argument("--hybrid-freeze-base-steps", type=int, default=2000)
    p.add_argument("--hybrid-finetune-base-lr-scale", type=float, default=0.2)

    p.add_argument("--output-dir", type=str, default="/home/sonder/Project/rt_diffusion_cir/outputs/diff_rt_retrain")
    p.add_argument("--training-tag", type=str, default="")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    repo = Path(args.repo)
    # utils.init_scene uses relative paths (../scenes/...), so anchor cwd at code/.
    os.chdir(str(repo / "code"))
    notebooks_dir = repo / "notebooks"
    code_dir = repo / "code"
    ckpt_dir = repo / "checkpoints"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cfgs = filter_model_cfgs(build_model_cfgs(args.include_hybrid), args.models)
    hybrid_kwargs = hybrid_model_kwargs_from_args(args)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    dataset_filename = str(repo / "data" / "traced_paths" / "dichasus-dc01.tfrecords")
    params_filename = str(repo / "data" / "traced_paths" / "dichasus-dc01.json")

    with open(params_filename, "r") as f:
        params = json.load(f)

    split_modes = ["random", "spatial"]
    tag = args.training_tag.strip()
    if tag and any(c.isspace() for c in tag):
        raise ValueError("--training-tag must not contain whitespace")
    tag_part = f"_{tag}" if tag else ""

    plan_rows = []
    for split_mode in split_modes:
        for seed in seeds:
            for cfg in model_cfgs:
                bs = cfg.batch_size
                if args.equal_sample_budget:
                    steps = int(round(args.base_iterations * (8.0 / bs)))
                else:
                    steps = args.base_iterations
                train_name = f"{cfg.base_name}{tag_part}_{split_mode}_s{seed}"
                ckpt_path = ckpt_dir / train_name
                plan_rows.append({
                    "split_mode": split_mode,
                    "seed": seed,
                    "model": cfg.key,
                    "training_name": train_name,
                    "train_kind": cfg.train_kind,
                    "train_target": cfg.train_target,
                    "batch_size": bs,
                    "num_iterations": steps,
                    "lambda_ds_loss": args.lambda_ds_loss,
                    "lambda_pow_loss": args.lambda_pow_loss,
                    "lambda_path_loss": args.lambda_path_loss,
                    "use_uncertainty_aware_loss": bool(args.use_uncertainty_aware_loss),
                    "uncertainty_min_weight": args.uncertainty_min_weight,
                    "uncertainty_max_weight": args.uncertainty_max_weight,
                    "hybrid_lambda_residual_reg": args.hybrid_lambda_residual_reg,
                    "hybrid_lambda_gate_reg": args.hybrid_lambda_gate_reg,
                    "hybrid_freeze_base_steps": args.hybrid_freeze_base_steps,
                    "hybrid_finetune_base_lr_scale": args.hybrid_finetune_base_lr_scale,
                    "ckpt_path": str(ckpt_path),
                })

    (out_dir / "train_plan.json").write_text(json.dumps(plan_rows, indent=2, ensure_ascii=False))

    if not args.skip_train:
        for row in plan_rows:
            ckpt_path = Path(row["ckpt_path"])
            if ckpt_path.exists() and (not args.force):
                print(f"[skip train] exists: {ckpt_path}")
                continue

            env = os.environ.copy()
            env["DIFF_RT_SPLIT_MODE"] = row["split_mode"]
            env["RUN_SEED"] = str(row["seed"])
            env["NUM_ITERATIONS"] = str(row["num_iterations"])
            env["BATCH_SIZE"] = str(row["batch_size"])
            env["TRAINING_NAME"] = row["training_name"]
            env["LAMBDA_DS_LOSS"] = str(row["lambda_ds_loss"])
            env["LAMBDA_POW_LOSS"] = str(row["lambda_pow_loss"])
            env["LAMBDA_PATH_LOSS"] = str(row["lambda_path_loss"])
            env["USE_UNCERTAINTY_AWARE_LOSS"] = "1" if row["use_uncertainty_aware_loss"] else "0"
            env["UNCERTAINTY_MIN_WEIGHT"] = str(row["uncertainty_min_weight"])
            env["UNCERTAINTY_MAX_WEIGHT"] = str(row["uncertainty_max_weight"])
            env["HYBRID_INIT_FROM_LEARNED"] = "1" if args.hybrid_init_from_learned else "0"
            env["HYBRID_EMBEDDING_SIZE"] = str(args.hybrid_embedding_size)
            env["HYBRID_POS_ENCODING_SIZE"] = str(args.hybrid_pos_encoding_size)
            env["HYBRID_OBJECT_EMBEDDING_SIZE"] = str(args.hybrid_object_embedding_size)
            env["HYBRID_HIDDEN_UNITS"] = str(args.hybrid_hidden_units)
            env["HYBRID_HIDDEN_LAYERS"] = str(args.hybrid_hidden_layers)
            env["HYBRID_RESIDUAL_SCALE_EPS"] = str(args.hybrid_residual_scale_eps)
            env["HYBRID_RESIDUAL_SCALE_SIGMA"] = str(args.hybrid_residual_scale_sigma)
            env["HYBRID_GATE_BIAS_INIT"] = str(args.hybrid_gate_bias_init)
            env["LAMBDA_HYBRID_RESIDUAL_REG"] = str(args.hybrid_lambda_residual_reg)
            env["LAMBDA_HYBRID_GATE_REG"] = str(args.hybrid_lambda_gate_reg)
            env["HYBRID_FREEZE_BASE_STEPS"] = str(args.hybrid_freeze_base_steps)
            env["HYBRID_FINETUNE_BASE_LR_SCALE"] = str(args.hybrid_finetune_base_lr_scale)
            if row["model"] == "hybrid":
                env["HYBRID_BASE_CKPT"] = str(ckpt_dir / f"learned_materials_{row['split_mode']}_s{row['seed']}")
            env["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"
            env["TF_CPP_MIN_LOG_LEVEL"] = "2"

            print("[train]", row, flush=True)
            cfg = next(c for c in model_cfgs if c.key == row["model"])
            if cfg.train_kind == "notebook":
                execute_notebook(notebooks_dir, cfg.train_target, env)
            elif cfg.train_kind == "script":
                execute_python_script(code_dir, cfg.train_target, env)
            else:
                raise ValueError(f"unsupported train kind: {cfg.train_kind}")

    eval_rows = []
    for split_mode in split_modes:
        test_set = build_test_set(
            dataset_filename,
            args.dataset_size,
            args.training_set_size,
            args.validation_set_size,
            args.test_set_size,
            split_mode,
            args.shuffle_seed,
            args.spatial_axis,
        )

        for seed in seeds:
            for cfg in model_cfgs:
                train_name = f"{cfg.base_name}{tag_part}_{split_mode}_s{seed}"
                ckpt_path = ckpt_dir / train_name
                if not ckpt_path.exists():
                    print(f"[warn] missing ckpt for eval: {ckpt_path}")
                    continue

                t0 = time.time()
                metrics = eval_model(
                    cfg.key,
                    str(ckpt_path),
                    params,
                    test_set,
                    args.eval_batch_size,
                    args.test_set_size,
                    args.num_subcarriers,
                    args.bandwidth,
                    hybrid_kwargs,
                )
                dt = time.time() - t0
                row = {
                    "split_mode": split_mode,
                    "seed": seed,
                    "model": cfg.key,
                    "training_name": train_name,
                    "runtime_sec": float(dt),
                }
                row.update(metrics)
                eval_rows.append(row)
                print("[eval]", row, flush=True)

    eval_csv = out_dir / "iid_ood_eval_runs.csv"
    if eval_rows:
        with open(eval_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
            writer.writeheader()
            writer.writerows(eval_rows)

    # significance across seeds: OOD(spatial) vs IID(random)
    sig_rows = []
    metrics_to_test = ["power_ale_mean_db", "ds_rae_mean"]

    for model in [c.key for c in model_cfgs]:
        model_rows = [r for r in eval_rows if r["model"] == model]
        by_seed = {}
        for r in model_rows:
            by_seed.setdefault(r["seed"], {})[r["split_mode"]] = r

        common_seeds = sorted([s for s, d in by_seed.items() if "random" in d and "spatial" in d])
        if len(common_seeds) < 2:
            continue

        for metric in metrics_to_test:
            iid_vals = [by_seed[s]["random"][metric] for s in common_seeds]
            ood_vals = [by_seed[s]["spatial"][metric] for s in common_seeds]
            sig = paired_significance(iid_vals, ood_vals, seed=42)
            sig_rows.append({
                "model": model,
                "metric": metric,
                "n_seeds": len(common_seeds),
                "iid_mean": float(np.mean(iid_vals)),
                "ood_mean": float(np.mean(ood_vals)),
                **sig,
            })

    sig_json = out_dir / "iid_vs_ood_significance.json"
    sig_csv = out_dir / "iid_vs_ood_significance.csv"
    with open(sig_json, "w", encoding="utf-8") as f:
        json.dump(sig_rows, f, ensure_ascii=False, indent=2)

    if sig_rows:
        with open(sig_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(sig_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sig_rows)

    summary = {
        "output_dir": str(out_dir),
        "num_runs": len(plan_rows),
        "num_eval_rows": len(eval_rows),
        "num_sig_rows": len(sig_rows),
        "train_loss_config": {
            "lambda_ds_loss": args.lambda_ds_loss,
            "lambda_pow_loss": args.lambda_pow_loss,
            "lambda_path_loss": args.lambda_path_loss,
            "use_uncertainty_aware_loss": bool(args.use_uncertainty_aware_loss),
            "uncertainty_min_weight": args.uncertainty_min_weight,
            "uncertainty_max_weight": args.uncertainty_max_weight,
            "hybrid_lambda_residual_reg": args.hybrid_lambda_residual_reg,
            "hybrid_lambda_gate_reg": args.hybrid_lambda_gate_reg,
            "hybrid_freeze_base_steps": args.hybrid_freeze_base_steps,
            "hybrid_finetune_base_lr_scale": args.hybrid_finetune_base_lr_scale,
        },
        "include_hybrid": bool(args.include_hybrid),
        "hybrid_config": hybrid_kwargs,
        "hybrid_init_from_learned": bool(args.hybrid_init_from_learned),
        "training_tag": tag,
        "eval_csv": str(eval_csv),
        "sig_json": str(sig_json),
        "sig_csv": str(sig_csv),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
