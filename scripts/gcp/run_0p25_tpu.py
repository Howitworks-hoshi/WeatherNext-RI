#!/usr/bin/env python3
"""GCP Cloud TPU VM (v6e-1) 正式 0.25° WeatherNext 集合推演启动器。

复用 `scripts/colab/run_0p25_experiments.py` 中的 `WORKER_CODE`（已内置：
- 预物化 41216x41216 共享布尔掩膜 + 跨 24 层缓存 `_make_splash_mha`，追踪耗时 ~11.1 s；
- 官方 `Bfloat16Cast` 混合精度，适配单芯 v6e-1 31.24 GiB 可用 HBM；
- 逐成员流式裁剪、即时 `direct_tracker` 解码与 `part_model{1..4}` Spot 断点续跑）。

使用前提：已在 TPU VM 上执行过 `bash setup_tpu_env.sh` 创建 `$HOME/wn_work/venv`。
用法示例（2024 台风“山陀儿” Krathon 两组严格样本外 WNC <2024 推演）：
  python3 run_0p25_tpu.py \
    --model wnc --init-time 2024-09-28T12:00:00 --experiments ctrl \
    --num-members 32 --lead-steps 20 --fgn-seed 20240928 \
    --storm-tag krathon_2024 --region-tag wnp \
    --crop-lat-min 8 --crop-lat-max 38 --crop-lon-min 108 --crop-lon-max 138 \
    --save-era5-scs --era5-start 2024-09-28T00:00:00 --era5-end 2024-10-04T18:00:00 \
    --ibtracs-start 2024-09-26 --ibtracs-end 2024-10-06 \
    --precision bf16 --tpu-block-size 256 --out-dir "$HOME/wn_work/out/krathon_2024"
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    this_dir = Path(__file__).resolve().parent
    # 支持在仓库目录或上传到 TPU VM 的扁平目录中运行
    candidates = [
        this_dir.parent / "colab" / "run_0p25_experiments.py",
        this_dir / "run_0p25_experiments.py",
    ]
    src_path = next((p for p in candidates if p.exists()), None)
    if src_path is None:
        raise FileNotFoundError(
            "Cannot locate run_0p25_experiments.py next to run_0p25_tpu.py or in ../colab/."
        )

    ns: dict = {}
    exec(compile(src_path.read_text(encoding="utf-8"), str(src_path), "exec"), ns)
    worker_code = ns["WORKER_CODE"]

    work_dir = Path(os.environ.get("WN_WORK_DIR", str(Path.home() / "wn_work")))
    venv_py = work_dir / "venv" / "bin" / "python"
    if not venv_py.exists():
        raise FileNotFoundError(
            f"TPU virtualenv python not found at {venv_py}. Run setup_tpu_env.sh first."
        )

    worker_file = work_dir / "wn_0p25_tpu_worker.py"
    work_dir.mkdir(parents=True, exist_ok=True)
    worker_file.write_text(worker_code, encoding="utf-8")

    worker_args = list(sys.argv[1:])
    if "--out-dir" not in worker_args:
        worker_args.extend(["--out-dir", str(work_dir / "out")])

    cmd = [str(venv_py), "-u", str(worker_file), *worker_args]
    child_env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    print("[tpu-runner] Executing:", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, env=child_env)
    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
