"""Feature extraction pipeline: calls original feature_extraction/ scripts with correct paths."""

import os
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
DATASET_DIR = Path("/share/home/tm1078571822880000/a1086439550/test1/dataset")
FISHEYE_DIR = DATASET_DIR / "fisheye"
HOLOLENS_DIR = DATASET_DIR / "HoloLens"
AR_PROCESS_DIR = DATASET_DIR / "AR_Data_Process3.0"
PROCESSED_DIR = CODE_DIR / "processed_data"
FEATURE_EXTRACTION_DIR = CODE_DIR / "feature_extraction"

os.makedirs(PROCESSED_DIR, exist_ok=True)

VIDEO_NAMES = [
    "interaction_20260306_072344.mp4",
    "interaction_20260227_122606.mp4",
    "interaction_20260227_122952.mp4",
    "interaction_20260227_123354.mp4",
    "interaction_20260227_124559.mp4",
    "interaction_20260227_123745.mp4",
    "interaction_20260131_120024.mp4",
    "interaction_20260227_132951.mp4",
    "interaction_20260227_133408.mp4",
    "interaction_20260131_114156.mp4",
    "interaction_20260131_115150.mp4",
    "interaction_20260131_114852.mp4",
    "interaction_20260301_073041.mp4",
    "interaction_20260301_064753.mp4",
    "interaction_20260306_072721.mp4",
    "interaction_20260301_071948.mp4",
    "interaction_20260131_121548.mp4",
    "interaction_20260301_073435.mp4",
    "interaction_20260301_072503.mp4",
    "interaction_20260131_071552.mp4",
    "interaction_20260131_072412.mp4",
    "interaction_20260131_084300.mp4",
    "interaction_20260131_084732.mp4",
    "interaction_20260131_085207.mp4",
    "interaction_20260131_085611.mp4",
    "interaction_20260131_090139.mp4",
    "interaction_20260131_065459.mp4",
    "interaction_20260131_070722.mp4",
    "interaction_20260131_090541.mp4",
    "interaction_20260131_090917.mp4",
    "interaction_20260131_091249.mp4",
    "interaction_20260131_091657.mp4",
    "interaction_20260306_082346.mp4",
    "interaction_20260306_083107.mp4",
    "interaction_20260306_083434.mp4",
    "interaction_20260306_084406.mp4",
    "interaction_20260306_084853.mp4",
    "interaction_20260306_085830.mp4",
    "interaction_20260306_090441.mp4",
]


def check_features_exist(video_names):
    """Check if feature files already exist for all videos."""
    for name in video_names:
        stem = Path(name).stem
        required = [
            PROCESSED_DIR / "strong_gesture_features" / f"strong_gesture_features_{stem}.npy",
            PROCESSED_DIR / "imu_features" / f"imu_features_{stem}.npy",
            PROCESSED_DIR / "audio_features" / f"audio_features_{stem}.npy",
            PROCESSED_DIR / "text_features" / f"text_features_{stem}.npy",
        ]
        for path in required:
            if not path.exists():
                return False
    return True


def run_get_timestamp(video_names):
    """Run timestamp extraction via subprocess."""
    script = FEATURE_EXTRACTION_DIR / "get_timestamp.py"
    env = os.environ.copy()
    env["VIDEO_DIR"] = str(HOLOLENS_DIR)
    env["SAVE_DIR"] = str(PROCESSED_DIR)
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env, capture_output=True, text=True, timeout=3600,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"[extract] get_timestamp.py stderr: {result.stderr}")


def run_strong_gesture(video_names):
    """Run gesture feature extraction via subprocess."""
    script = FEATURE_EXTRACTION_DIR / "strong_gesture2.0.py"
    env = os.environ.copy()
    env["FISHEYE_VIDEO_DIR"] = str(FISHEYE_DIR)
    env["INPUT_DATA_DIR"] = str(PROCESSED_DIR)
    env["OUTPUT_DIR"] = str(PROCESSED_DIR / "strong_gesture_features")
    env["CLIP_MODEL_PATH"] = str(CODE_DIR / "models" / "clip_teacher_model")
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env, capture_output=True, text=True, timeout=7200,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"[extract] strong_gesture.py stderr: {result.stderr}")


def run_mfcc(video_names):
    """Run audio feature extraction via subprocess."""
    script = FEATURE_EXTRACTION_DIR / "mfcc.py"
    env = os.environ.copy()
    env["BASE_DIR"] = str(HOLOLENS_DIR)
    env["DATA_DIR"] = str(PROCESSED_DIR)
    env["SAVE_DATA_DIR"] = str(PROCESSED_DIR / "audio_features")
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env, capture_output=True, text=True, timeout=7200,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"[extract] mfcc.py stderr: {result.stderr}")


def run_asr(video_names):
    """Run ASR + text feature extraction via subprocess."""
    script = FEATURE_EXTRACTION_DIR / "ASR.py"
    env = os.environ.copy()
    env["HOLOLENS_VIDEO_DIR"] = str(HOLOLENS_DIR)
    env["DATA_DIR"] = str(PROCESSED_DIR)
    env["TEXT_OUT_DIR"] = str(PROCESSED_DIR / "text_features")
    env["LOCAL_SENTENCE_MODEL"] = str(CODE_DIR / "models" / "all-MiniLM-L6-v2")
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env, capture_output=True, text=True, timeout=7200,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"[extract] ASR.py stderr: {result.stderr}")


def run_imu(video_names):
    """Run IMU feature extraction via subprocess."""
    script = FEATURE_EXTRACTION_DIR / "imu.py"
    env = os.environ.copy()
    env["BASE_DIR"] = str(DATASET_DIR)
    env["INPUT_META_DIR"] = str(PROCESSED_DIR)
    env["OUTPUT_IMU_DIR"] = str(PROCESSED_DIR / "imu_features")
    result = subprocess.run(
        [sys.executable, str(script)],
        env=env, capture_output=True, text=True, timeout=3600,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"[extract] imu.py stderr: {result.stderr}")


def extract_all(video_names, skip_if_exist=True):
    """Run the full feature extraction pipeline."""
    if skip_if_exist and check_features_exist(video_names):
        print("[extract] All feature files already exist, skipping extraction.")
        return

    print("[extract] Step 1/5: Timestamp extraction")
    run_get_timestamp(video_names)

    print("[extract] Step 2/5: Gesture feature extraction")
    run_strong_gesture(video_names)

    print("[extract] Step 3/5: Audio MFCC extraction")
    run_mfcc(video_names)

    print("[extract] Step 4/5: ASR + Text embedding")
    run_asr(video_names)

    print("[extract] Step 5/5: IMU feature extraction")
    run_imu(video_names)

    print("[extract] Feature extraction complete.")


if __name__ == "__main__":
    extract_all(VIDEO_NAMES)
