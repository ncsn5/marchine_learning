# 实验脚本：循环训练进行噪声（实验3）和缺失模态（实验4）实验
# 支持 --type baseline | improved，输出到 outputs/experiments/{type}/

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
EXPERIMENT_BASE = CODE_DIR / "outputs" / "experiments"

MODALITIES = ["imu", "gesture", "audio", "text", "scene"]
NOISE_RATIOS = [0.2, 0.4, 0.6]


def get_output_dir(exp_type, name):
    d = EXPERIMENT_BASE / exp_type / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def run(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[run] {' '.join(cmd)}")
    with open(log_path, "w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=7200)
    if result.returncode != 0:
        print(f"  [FAIL] returncode={result.returncode}")
    else:
        print(f"  [OK]")
    return result.returncode


def run_noise(exp_type):
    for mod in MODALITIES:
        for r in NOISE_RATIOS:
            name = f"noise_{mod}_{int(r*100)}pct"
            out_dir = get_output_dir(exp_type, name)
            log = out_dir / "run.log"
            if exp_type == "baseline":
                cmd = [
                    sys.executable, str(CODE_DIR / "baseline_real_scene.py"),
                    "--skip-extraction",
                ]
                env = os.environ.copy()
                env["SMART_AR_NOISE_MODALITY"] = mod
                env["SMART_AR_NOISE_RATIO"] = str(r)
                env["SMART_AR_MODEL_OUTPUT_DIR"] = str(out_dir)
                with open(log, "w") as f:
                    result = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=7200)
                if result.returncode != 0:
                    print(f"  [FAIL] returncode={result.returncode}")
                else:
                    print(f"  [OK]")
            else:
                model_flag = ["--model", "v3"] if exp_type == "improved_v3" else []
                cmd = [
                    sys.executable, str(CODE_DIR / "train.py"),
                    *model_flag,
                    "--noise-modality", mod,
                    "--noise-ratio", str(r),
                    "--output-dir", str(out_dir),
                    "--skip-extraction",
                ]
                run(cmd, log)


def run_drop(exp_type):
    # 单模态
    for mod in MODALITIES:
        name = f"drop_{mod}"
        out_dir = get_output_dir(exp_type, name)
        log = out_dir / "run.log"
        if exp_type == "baseline":
            cmd = [sys.executable, str(CODE_DIR / "baseline_real_scene.py"), "--skip-extraction"]
            env = os.environ.copy()
            env["SMART_AR_DROP_MODALITIES"] = mod
            env["SMART_AR_MODEL_OUTPUT_DIR"] = str(out_dir)
            with open(log, "w") as f:
                subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=7200)
        else:
            model_flag = ["--model", "v3"] if exp_type == "improved_v3" else []
            cmd = [
                sys.executable, str(CODE_DIR / "train.py"),
                *model_flag,
                "--drop-modalities", mod,
                "--output-dir", str(out_dir),
                "--skip-extraction",
            ]
            run(cmd, log)

    # 双模态
    for i, m1 in enumerate(MODALITIES):
        for m2 in MODALITIES[i+1:]:
            name = f"drop_{m1}_{m2}"
            out_dir = get_output_dir(exp_type, name)
            log = out_dir / "run.log"
            if exp_type == "baseline":
                cmd = [sys.executable, str(CODE_DIR / "baseline_real_scene.py"), "--skip-extraction"]
                env = os.environ.copy()
                env["SMART_AR_DROP_MODALITIES"] = f"{m1},{m2}"
                env["SMART_AR_MODEL_OUTPUT_DIR"] = str(out_dir)
                with open(log, "w") as f:
                    subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=7200)
            else:
                model_flag = ["--model", "v3"] if exp_type == "improved_v3" else []
                cmd = [
                    sys.executable, str(CODE_DIR / "train.py"),
                    *model_flag,
                    "--drop-modalities", m1, m2,
                    "--output-dir", str(out_dir),
                    "--skip-extraction",
                ]
                run(cmd, log)


def run_clean(exp_type):
    name = "clean"
    out_dir = get_output_dir(exp_type, name)
    log = out_dir / "run.log"
    if exp_type == "baseline":
        cmd = [sys.executable, str(CODE_DIR / "baseline_real_scene.py"), "--skip-extraction"]
        env = os.environ.copy()
        env["SMART_AR_MODEL_OUTPUT_DIR"] = str(out_dir)
        with open(log, "w") as f:
            subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=7200)
    else:
        model_flag = ["--model", "v3"] if exp_type == "improved_v3" else []
        cmd = [
            sys.executable, str(CODE_DIR / "train.py"),
            *model_flag,
            "--output-dir", str(out_dir),
            "--skip-extraction",
        ]
        run(cmd, log)


def collect_results(exp_type):
    results = {}
    base_dir = EXPERIMENT_BASE / exp_type
    if not base_dir.exists():
        return results
    for d in sorted(base_dir.iterdir()):
        if d.is_dir():
            rp = d / "metrics.json"
            if rp.exists():
                data = json.load(open(rp))
                fm = data.get("final_metrics", {})
                results[f"{exp_type}/{d.name}"] = {
                    "test_joint_acc": fm.get("test_joint_acc", 0),
                    "test_intent_acc": fm.get("test_intent_acc", 0),
                    "test_scene_acc": fm.get("test_scene_acc", 0),
                }
    return results


def main():
    parser = argparse.ArgumentParser(description="Run baseline experiments")
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--drop", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--type", choices=["baseline", "improved", "improved_v3", "all"], default="all",
                        help="Model type to experiment with")
    args = parser.parse_args()

    types = ["baseline", "improved", "improved_v3"] if args.type == "all" else [args.type]

    for t in types:
        print(f"\n{'='*60}")
        print(f"Running {t} experiments")
        print(f"{'='*60}")
        if args.all or args.clean:
            run_clean(t)
        if args.all or args.noise:
            run_noise(t)
        if args.all or args.drop:
            run_drop(t)

    # 汇总全部结果
    all_results = {}
    for t in types:
        all_results.update(collect_results(t))

    summary_path = EXPERIMENT_BASE / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    for name, r in sorted(all_results.items()):
        print(f"  {name:45s} joint={r['test_joint_acc']*100:.2f}%  intent={r['test_intent_acc']*100:.2f}%  scene={r['test_scene_acc']*100:.2f}%")
    print(f"\n[saved] {summary_path}")


if __name__ == "__main__":
    main()
