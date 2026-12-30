"""Write the five T45 benchmark configs (train_flex.py --model_name best_1b --config X.json).

Each config is the T44 winner "v2_t44_combo" (BlaGPT v2 Fast Core, head-wise
Q/K Aurora, Sinkhorn embeddings). The arms differ only in "attention" and
"run_name". The kernel chunk size is the same for all recurrent arms.

    python make_configs.py OUT_DIR --steps 60                       # probe
    python make_configs.py OUT_DIR --arm-steps falcon1=900 ...      # 45 min runs
"""
import argparse
import json
from pathlib import Path

ARMS = {
    "fastcore": "regular",
    "delta_unshifted": "delta_unshifted",
    "falcon1": "falcon1",
    "inner_unshifted": "inner_unshifted",
    "falcon1a": "falcon1a",
}

COMMON = {
    "compile_model": True,
    "sequence_length": 4096,
    "block_size": 4096,
    "batch_size": 256,
    "device_batch_size": 8,
    "warmup_iters": 50,
    "warmdown_iters": 0,
    "final_lr_frac": 0.0,
    "context_schedule": "",
    "slm_data_dir": "/data/tts/erogol/blagpt-atlantic-1b/slm_10b",
    "slm_keep_ratio": 1.0,
    "use_hf_streaming": True,
    "hf_cache_val_tokens": True,
    "hf_val_cache_dir": "/nvme/hf_val_cache",
    "val_loss_every": 125,
    "save_every": 0,
    "keep_last_n_checkpoints": 1,
    "save_milestone_every": 0,
    "save_best_model": False,
    "z_loss_weight": 1e-4,
    "grad_clip": 1.0,
    "optimizer_name": "Aurora",
    "learning_rate": 0.01,
    "weight_decay": 0.008,
    "optimizer_args": {
        "weight_decay": 0.008,
        "mu": 0.95,
        "nesterov": True,
        "pp_iterations": 2,
        "pp_beta": 0.5,
        "headwise_qk_aurora": True,
        "sinkhorn_emb": True,
        "sinkhorn_gamma": 0.0221,
        "sinkhorn_beta": 0.95,
        "sinkhorn_k": 11,
        "sinkhorn_tau": 1e-3,
        "sinkhorn_eps": 1e-20,
    },
    "n_layer": 18,
    "n_embd": 2048,
    "n_head": 16,
    "n_kv_head": 4,
    "vocab_size": 49152,
    "bias": False,
    "activation": "primer",
    "mlp_expand": 6,
    "norm_layer": "rmsnorm",
    "rmsnorm_before_qk": True,
    "pos_encoding": "rotary",
    "rope_theta": 1000000,
    "tie_embed_weights": True,
    "zero_init_proj_layers": True,
    "rove": False,
    "hisa": False,
    "use_goat_sink_prior": False,
    "use_composable_gated_attn": False,
    "use_gated_norm": False,
    "use_hybrid_norm": False,
    "use_attn_res": False,
    "attn_res_block_size": 0,
    "attn_res_split_qkv": False,
    "attn_res_split_qkv_triton": False,
    "lattice_enabled": False,
    "lattice_layers": [],
    "lattice_adamw": False,
    "use_engram": False,
    "engram_layers": [],
    "use_value_residual": True,
    "use_unet_skips": True,
    "unet_skip_init": 0.25,
    "use_depth_mup": True,
    "depth_mup_alpha": 1.0,
    "depth_mup_scale_lr": False,
    "use_tapered_mlp": False,
    "use_canon_layers": False,
    "use_per_layer_token_emb": False,
    "n_predict": 1,
    "fp32_lm_head": False,
    "gated_attn_head_rmsnorm": False,
    "falcon_chunk_size": 128,
    "falcon_horizon_min": 16.0,
    "falcon_horizon_max": 4096.0,
    "falcon_checkpoint": True,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--steps", type=int, help="num_iterations for every arm")
    parser.add_argument("--arm-steps", nargs="*", default=[], metavar="ARM=N")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--slm-data-dir", default=COMMON["slm_data_dir"], help="default: the T44 runner path")
    args = parser.parse_args(argv)
    steps = {arm: args.steps for arm in ARMS}
    for item in args.arm_steps:
        arm, _, count = item.partition("=")
        if arm not in ARMS:
            parser.error(f"unknown arm {arm!r}")
        steps[arm] = int(count)
    missing = [arm for arm, count in steps.items() if not count]
    if missing:
        parser.error(f"no step count for: {', '.join(missing)}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for arm, attention in ARMS.items():
        config = {
            **COMMON,
            "attention": attention,
            "slm_data_dir": args.slm_data_dir,
            "falcon_chunk_size": args.chunk_size,
            "seed": args.seed,
            "num_iterations": steps[arm],
            "run_name": f"t45_{arm}_s{args.seed}",
        }
        (args.out_dir / f"{arm}.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
