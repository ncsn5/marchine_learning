# 实验脚本：循环调用 train.py 进行噪声（实验3）和缺失模态（实验4）实验

import argparse
import json
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
OUTPUT_BASE = CODE_DIR / "outputs" / "experiments"
OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

MODALITIES = ["imu", "gesture", "audio", "text", "scene"]
NOISE_RATIOS = [0.2, 0.4, 0.6]


def run(cmd, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[run] {' '.join(cmd)}")
    with open(log_path, "w") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=7200)
    if result.returncode != 0:
        print(f"  [FAIL] returncode={result.returncode}")
    else:
        print(f"  [OK] log={log_path}")
    return result.returncode


def run_noise():
    for mod in MODALITIES:
        for r in NOISE_RATIOS:
            name = f"noise_{mod}_{int(r*100)}pct"
            out_dir = OUTPUT_BASE / name
            log = OUTPUT_BASE / f"{name}.log"
            cmd = [
                sys.executable, str(CODE_DIR / "train.py"),
                "--noise-modality", mod,
                "--noise-ratio", str(r),
                "--output-dir", str(out_dir),
                "--skip-extraction",
            ]
            run(cmd, log)


def run_drop():
    # 单模态
    for mod in MODALITIES:
        name = f"drop_{mod}"
        out_dir = OUTPUT_BASE / name
        log = OUTPUT_BASE / f"{name}.log"
        cmd = [
            sys.executable, str(CODE_DIR / "train.py"),
            "--drop-modalities", mod,
            "--output-dir", str(out_dir),
            "--skip-extraction",
        ]
        run(cmd, log)

    # 双模态
    for i, m1 in enumerate(MODALITIES):
        for m2 in MODALITIES[i+1:]:
            name = f"drop_{m1}_{m2}"
            out_dir = OUTPUT_BASE / name
            log = OUTPUT_BASE / f"{name}.log"
            cmd = [
                sys.executable, str(CODE_DIR / "train.py"),
                "--drop-modalities", m1, m2,
                "--output-dir", str(out_dir),
                "--skip-extraction",
            ]
            run(cmd, log)


def collect_results():
    results = {}
    for d in sorted(OUTPUT_BASE.iterdir()):
        if d.is_dir():
            rp = d / "metrics.json"
            if rp.exists():
                data = json.load(open(rp))
                fm = data.get("final_metrics", {})
                results[d.name] = {
                    "test_joint_acc": fm.get("test_joint_acc", 0),
                    "test_intent_acc": fm.get("test_intent_acc", 0),
                    "test_scene_acc": fm.get("test_scene_acc", 0),
                }
    return results


def main():
    parser = argparse.ArgumentParser(description="Run baseline experiments")
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--drop", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.all or args.noise:
        run_noise()
    if args.all or args.drop:
        run_drop()

    results = collect_results()
    summary_path = OUTPUT_BASE / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    for name, r in sorted(results.items()):
        print(f"  {name:30s} joint={r['test_joint_acc']*100:.2f}%  intent={r['test_intent_acc']*100:.2f}%  scene={r['test_scene_acc']*100:.2f}%")
    print(f"\n[saved] {summary_path}")


if __name__ == "__main__":
    main()
