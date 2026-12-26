"""Unified CLI entrypoint for WeatherNext NVIDIA GPU & Cloud TPU deployment, rollout, and fine-tuning."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .backends import probe_jax_hardware
from .benchmark import BenchmarkConfig, run_hardware_benchmark
from .constants import MODEL_SPECS
from .finetune import FineTuneConfig, WeatherNextFineTuner
from .rollout import RolloutConfig, run_ensemble_rollout


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wn-runtime",
        description="WeatherNext NVIDIA GPU & Cloud TPU deployment, rollout, benchmark, and fine-tuning CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. info
    sub.add_parser("info", help="Inspect JAX accelerator backend, HBM/VRAM limits, and registered models.")

    # 2. bench
    p_bench = sub.add_parser("bench", help="Benchmark XLA compile time, steady step latency, and peak HBM/VRAM.")
    p_bench.add_argument("--model", choices=sorted(MODEL_SPECS.keys()), default="wnc")
    p_bench.add_argument("--init-time", default="2024-09-03T00:00:00")
    p_bench.add_argument("--bench-steps", type=int, default=3)
    p_bench.add_argument("--precision", choices=["bf16", "fp32", "auto"], default="bf16")
    p_bench.add_argument("--tpu-block-q", type=int, default=1024)
    p_bench.add_argument("--tpu-block-kv", type=int, default=512)
    p_bench.add_argument("--tpu-block-kv-compute", type=int, default=256)
    p_bench.add_argument(
        "--tpu-sweep-blocks",
        default="",
        help="Comma-separated block_q sizes to benchmark in isolated subprocesses on Cloud TPU (e.g. '1024,512,256').",
    )
    p_bench.add_argument("--edge-remat-block-size", type=int, default=0)
    p_bench.add_argument("--no-tracker", action="store_true")
    p_bench.add_argument("--cache-dir", default="/tmp/wn_cache")
    p_bench.add_argument("--out-json", default="./bench_result.json")

    # 3. rollout
    p_roll = sub.add_parser("rollout", help="Run streaming WeatherNext ensemble rollout with regional cropping & tracker.")
    p_roll.add_argument("--config", default="", help="Optional YAML case configuration file.")
    p_roll.add_argument("--model", choices=sorted(MODEL_SPECS.keys()), default=None)
    p_roll.add_argument("--init-time", default=None)
    p_roll.add_argument("--experiments", default=None, help="Comma-separated tags, e.g. 'ctrl,dry20,shear5,shear10'.")
    p_roll.add_argument("--num-members", type=int, default=None)
    p_roll.add_argument("--lead-steps", type=int, default=None)
    p_roll.add_argument("--fgn-seed", type=int, default=None)
    p_roll.add_argument("--models-to-use", default=None, help="Comma-separated checkpoint slots, e.g. '1,2,3,4'.")
    p_roll.add_argument("--precision", choices=["bf16", "fp32", "auto"], default="bf16")
    p_roll.add_argument("--tpu-block-q", type=int, default=1024)
    p_roll.add_argument("--tpu-block-kv", type=int, default=512)
    p_roll.add_argument("--tpu-block-kv-compute", type=int, default=256)
    p_roll.add_argument("--edge-remat-block-size", type=int, default=0)
    p_roll.add_argument("--crop-lat-min", type=float, default=None)
    p_roll.add_argument("--crop-lat-max", type=float, default=None)
    p_roll.add_argument("--crop-lon-min", type=float, default=None)
    p_roll.add_argument("--crop-lon-max", type=float, default=None)
    p_roll.add_argument("--region-tag", default=None)
    p_roll.add_argument("--case-tag", default=None)
    p_roll.add_argument("--save-era5-benchmark", action="store_true")
    p_roll.add_argument("--era5-start", default=None)
    p_roll.add_argument("--era5-end", default=None)
    p_roll.add_argument("--ibtracs-start", default=None)
    p_roll.add_argument("--ibtracs-end", default=None)
    p_roll.add_argument("--no-tracker", action="store_true")
    p_roll.add_argument("--drop-raw-cyclone-vars", action="store_true")
    p_roll.add_argument("--out-dir", default="./wn_out")
    p_roll.add_argument("--sync-dir", default="")
    p_roll.add_argument("--cache-dir", default="/tmp/wn_cache")
    p_roll.add_argument("--keep-checkpoints-cached", action="store_true")

    # 4. finetune
    p_ft = sub.add_parser("finetune", help="Run selective-layer or full WeatherNext fine-tuning (CRPS / MSE).")
    p_ft.add_argument("--model", choices=sorted(MODEL_SPECS.keys()), default="wnc_mini")
    p_ft.add_argument("--base-slot", type=int, default=1)
    p_ft.add_argument(
        "--trainable-patterns",
        default="mesh_to_grid,readout,cyclone",
        help="Comma-separated regex patterns matching Haiku parameter names to unfreeze (use '.*' for all).",
    )
    p_ft.add_argument("--frozen-patterns", default="")
    p_ft.add_argument("--loss-type", choices=["crps", "mse"], default="crps")
    p_ft.add_argument("--num-fgn-samples", type=int, default=2)
    p_ft.add_argument("--learning-rate", type=float, default=1e-4)
    p_ft.add_argument("--weight-decay", type=float, default=1e-4)
    p_ft.add_argument("--grad-clip-norm", type=float, default=1.0)
    p_ft.add_argument("--max-steps", type=int, default=10)
    p_ft.add_argument("--precision", choices=["bf16", "fp32", "auto"], default="bf16")
    p_ft.add_argument("--no-grad-checkpoint", action="store_true")
    p_ft.add_argument("--multi-device-pmap", action="store_true")
    p_ft.add_argument("--tpu-block-q", type=int, default=1024)
    p_ft.add_argument("--tpu-block-kv", type=int, default=512)
    p_ft.add_argument("--train-init-times", default="2024-09-03T00:00:00")
    p_ft.add_argument("--cache-dir", default="/tmp/wn_cache")
    p_ft.add_argument("--out-dir", default="./wn_finetune_out")
    p_ft.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run a fast local JAX dry-run verifying parameter partitioning, CRPS gradients, and AdamW updates.",
    )

    return parser


def build_rollout_config_from_args(args: argparse.Namespace) -> RolloutConfig:
    cfg = RolloutConfig.from_yaml(args.config) if args.config else RolloutConfig()
    if args.model is not None:
        cfg.model = args.model
    if args.init_time is not None:
        cfg.init_time = args.init_time
    if args.experiments is not None:
        cfg.experiments = tuple(x.strip() for x in args.experiments.split(",") if x.strip())
    if args.num_members is not None:
        cfg.num_members = args.num_members
    if args.lead_steps is not None:
        cfg.lead_steps = args.lead_steps
    if args.fgn_seed is not None:
        cfg.fgn_seed = args.fgn_seed
    if args.models_to_use is not None:
        cfg.models_to_use = tuple(int(x.strip()) for x in args.models_to_use.split(",") if x.strip())
    cfg.precision = args.precision
    cfg.tpu_block_q = args.tpu_block_q
    cfg.tpu_block_kv = args.tpu_block_kv
    cfg.tpu_block_kv_compute = args.tpu_block_kv_compute
    cfg.edge_remat_block_size = args.edge_remat_block_size

    if args.crop_lat_min is not None:
        cfg.crop_lat_min = args.crop_lat_min
    if args.crop_lat_max is not None:
        cfg.crop_lat_max = args.crop_lat_max
    if args.crop_lon_min is not None:
        cfg.crop_lon_min = args.crop_lon_min
    if args.crop_lon_max is not None:
        cfg.crop_lon_max = args.crop_lon_max
    if args.region_tag is not None:
        cfg.region_tag = args.region_tag
    if args.case_tag is not None:
        cfg.case_tag = args.case_tag

    if args.save_era5_benchmark:
        cfg.save_era5_benchmark = True
    if args.era5_start is not None:
        cfg.era5_start = args.era5_start
    if args.era5_end is not None:
        cfg.era5_end = args.era5_end
    if args.ibtracs_start is not None:
        cfg.ibtracs_start = args.ibtracs_start
    if args.ibtracs_end is not None:
        cfg.ibtracs_end = args.ibtracs_end
    if args.no_tracker:
        cfg.run_cyclone_tracker = False
    if args.drop_raw_cyclone_vars:
        cfg.drop_raw_cyclone_vars = True

    cfg.out_dir = args.out_dir
    cfg.sync_dir = args.sync_dir
    cfg.cache_dir = args.cache_dir
    cfg.keep_checkpoints_cached = args.keep_checkpoints_cached
    return cfg


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        hw = probe_jax_hardware()
        payload = {
            "hardware": hw,
            "registered_models": {
                k: {
                    "resolution_deg": v.resolution_deg,
                    "default_slots": list(v.default_slots),
                    "description": v.description,
                }
                for k, v in MODEL_SPECS.items()
            },
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if args.command == "bench":
        sweep = tuple(int(x.strip()) for x in args.tpu_sweep_blocks.split(",") if x.strip())
        b_cfg = BenchmarkConfig(
            model=args.model,
            init_time=args.init_time,
            bench_steps=args.bench_steps,
            precision=args.precision,
            tpu_block_q=args.tpu_block_q,
            tpu_block_kv=args.tpu_block_kv,
            tpu_block_kv_compute=args.tpu_block_kv_compute,
            tpu_sweep_block_sizes=sweep,
            edge_remat_block_size=args.edge_remat_block_size,
            run_tracker=not args.no_tracker,
            cache_dir=args.cache_dir,
            out_json=args.out_json,
        )
        run_hardware_benchmark(b_cfg)
        return 0

    if args.command == "rollout":
        r_cfg = build_rollout_config_from_args(args)
        run_ensemble_rollout(r_cfg)
        return 0

    if args.command == "finetune":
        t_pats = tuple(x.strip() for x in args.trainable_patterns.split(",") if x.strip())
        f_pats = tuple(x.strip() for x in args.frozen_patterns.split(",") if x.strip())
        inits = tuple(x.strip() for x in args.train_init_times.split(",") if x.strip())
        ft_cfg = FineTuneConfig(
            model=args.model,
            base_slot=args.base_slot,
            trainable_patterns=t_pats,
            frozen_patterns=f_pats,
            loss_type=args.loss_type,
            num_fgn_samples=args.num_fgn_samples,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            grad_clip_norm=args.grad_clip_norm,
            max_steps=args.max_steps,
            precision=args.precision,
            use_grad_checkpoint=not args.no_grad_checkpoint,
            multi_device_pmap=args.multi_device_pmap,
            tpu_block_q=args.tpu_block_q,
            tpu_block_kv=args.tpu_block_kv,
            train_init_times=inits,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            synthetic_smoke=args.synthetic_smoke,
        )
        summary = WeatherNextFineTuner(ft_cfg).run()
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
