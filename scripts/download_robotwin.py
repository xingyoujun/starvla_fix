"""Resilient per-task downloader for StarVLA/RoboTwin-Randomized (Clean + Randomized).

The repo has ~110k files, which blows past HF's 2500-req/5min metadata limit when
fetched in one snapshot_download. This script instead pulls one task folder at a
time (allow_patterns scoped to that task), checks completeness locally, sleeps
between tasks to stay under the rate limit, and retries with backoff on 429s.
Fully resumable: complete tasks are skipped on rerun.
"""
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download

REPO = "StarVLA/RoboTwin-Randomized"
ROOT = Path("playground/Datasets/RoboTwin")
SPLITS = ["Clean", "Randomized"]

# 50 tasks (from data_config.robotwin_all). Each split has all of them.
TASKS = [
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size",
    "click_alarmclock", "click_bell", "dump_bin_bigbin", "grab_roller", "handover_block",
    "handover_mic", "hanging_mug", "lift_pot", "move_can_pot", "move_pillbottle_pad",
    "move_playingcard_away", "move_stapler_pad", "open_laptop", "open_microwave",
    "pick_diverse_bottles", "pick_dual_bottles", "place_a2b_left", "place_a2b_right",
    "place_bread_basket", "place_bread_skillet", "place_burger_fries", "place_can_basket",
    "place_cans_plasticbox", "place_container_plate", "place_dual_shoes", "place_empty_cup",
    "place_fan", "place_mouse_pad", "place_object_basket", "place_object_scale",
    "place_object_stand", "place_phone_stand", "place_shoe", "press_stapler",
    "put_bottles_dustbin", "put_object_cabinet", "rotate_qrcode", "scan_object",
    "shake_bottle", "shake_bottle_horizontally", "stack_blocks_three", "stack_blocks_two",
    "stack_bowls_three", "stack_bowls_two", "stamp_seal", "turn_switch",
]


def is_complete(task_dir: Path) -> bool:
    """A task is complete if it has meta/ + matching parquet and 3x videos."""
    if not (task_dir / "meta" / "info.json").exists():
        return False
    parquet = list((task_dir / "data").rglob("*.parquet")) if (task_dir / "data").exists() else []
    videos = list((task_dir / "videos").rglob("*.mp4")) if (task_dir / "videos").exists() else []
    return len(parquet) > 0 and len(videos) == 3 * len(parquet)


def fetch_task(split: str, task: str, max_retries: int = 8) -> bool:
    task_dir = ROOT / split / task
    if is_complete(task_dir):
        print(f"[skip] {split}/{task} already complete", flush=True)
        return True
    for attempt in range(1, max_retries + 1):
        try:
            snapshot_download(
                repo_id=REPO, repo_type="dataset", local_dir=str(ROOT),
                allow_patterns=[f"{split}/{task}/*"], max_workers=4,
            )
            if is_complete(task_dir):
                print(f"[done] {split}/{task}", flush=True)
                return True
            print(f"[warn] {split}/{task} incomplete after fetch (attempt {attempt})", flush=True)
        except Exception as e:  # noqa: BLE001
            wait = min(30 * attempt, 240)
            print(f"[retry] {split}/{task} attempt {attempt}: {type(e).__name__} -> sleep {wait}s", flush=True)
            time.sleep(wait)
    print(f"[FAIL] {split}/{task} after {max_retries} attempts", flush=True)
    return False


def main():
    total = len(SPLITS) * len(TASKS)
    ok = 0
    for split in SPLITS:
        for task in TASKS:
            if fetch_task(split, task):
                ok += 1
            time.sleep(3)  # gentle pacing between tasks to respect rate limits
    print(f"ALL_DONE ok={ok}/{total}", flush=True)


if __name__ == "__main__":
    main()
