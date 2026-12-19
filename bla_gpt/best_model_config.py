from dataclasses import dataclass, field
from typing import Optional

from coqpit import Coqpit

from bla_gpt import GPTConfig


@dataclass
class BestConfig(GPTConfig):
    """Best model configuration for BLA-GPT.
    """

    block_size: int = 1024
    vocab_size: int = 50304  # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 10
    n_head: int = 12
    n_embd: int = 768
    n_latentd: int = 0  # 192  # only for MultiHeadLatentAttention
    dropout: float = 0.0
    bias: bool = True  # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster

    # New multi-token prediction parameters
    n_predict: int = 1  # Number of future tokens to predict (1 = standard GPT)
    share_prediction_heads: bool = (
        False  # Whether to share parameters between prediction heads
    )

    # Transformer parameters
    norm_layer: str = "rmsnorm"  # type of normalization layer to use
    attention: str = "xsa"  # attention type in `get_attention()`
    activation: str = "primer"  # activation type in `get_mlp()`
    use_soft_logit_capping: bool = False
    n_kv_head: int = 12  # Number of heads for the key and value (Grouped Query Attention), if n_kv_head == n_head, it is full attention
    tie_embed_weights: bool = True
    zero_init_proj_layers: bool = True
    rmsnorm_before_qk: bool = True
    pos_encoding: str = "rotary"
    rove: bool = True  # RoVE: rotary value embeddings (E7b)
    use_res_weights: bool = False
    use_qkv_bias: bool = False  # from Qwen, for better length generalization. Not an issue with block_size=1024
    use_pre_post_norm: bool = False  # from Qwen, for better training stability
    rope_theta: float = 1000000  # 1000000.0 in llama3 models
    rope_variant: str = "standard"
    hisa: bool = True  # F110A: HiSA exact per-pair RoPE sparsity (arXiv 2611.26363)
    hisa_angle_deg: float = 90.0
    use_per_token_output_bias: bool = (
        False  # use an embedding layer to add a bias to each token prediction
    )
    use_softpick: bool = False  # use softpick instead of softmax in attention block - https://arxiv.org/html/2504.20966v1
    # when True model defaults to vanilla attention instead of flash attention

    # Multi-token attention parameters
    use_key_query_conv = (True,)
    query_kernel_size = (6,)
    key_kernel_size = (11,)
    pre_softmax_key_query = (True,)
    use_head_conv = (True,)
    head_kernel_size = (2,)
    pre_softmax_head = (False,)
    use_group_norm = (True,)
    apply_key_query_every_n_layers = 4

    # Canon layer parameters
    use_canon_layers: bool = False  # Whether to use Canon layers before MLP and Attention blocks (Configs A and C in the paper)

    # Parallel Transformer (like PaLM) block parameters
    use_parallel_blocks: bool = False  # Whether to apply attention and mlp blocks in parallel instead of sequentially

    use_per_layer_token_emb: bool = False  # Whether to add token embedding to the block input
    per_layer_token_emb_dim: int = 256  # Dimension of the per-layer token embedding, if use_per_layer_token_emb is True

    # Using TOP loss
    use_top: bool = False
    top_window_size: int = 1024  # Window size for TOP target construction (should be <= block_size)
    top_loss_weight: float = 1.0

    # # engram config
    use_engram: bool = True
    engram_layers: list[int] = field(default_factory=lambda: [1, 2, 3, 4, 5, 6])
    engram_ngram: int = 3
    engram_vocab_mult: int = 5
    engram_share_embedding: bool = True
    engram_variant: str = "minimal"

    # Dilated attention parameters
    segment_sizes: list[int] = field(default_factory=lambda: [64, 128, 256, 512, 1024])
    dilation_rates: list[int] = field(default_factory=lambda: [1, 2, 4, 6, 12])

    # GRAPE-A query-gated positional encoding
    grape_omega_init: float = 1.0
    grape_v_l2_norm: bool = True

    # Architecture: depth/width
    mlp_expand: int = 10

    # GatedNorm
    use_gated_norm: bool = True
    gated_norm_rank: int = 16

    # HybridNorm
    use_hybrid_norm: bool = True

    # GOAT sink prior + composable gated attention
    use_goat_sink_prior: bool = True
    use_composable_gated_attn: bool = True

    # Value residual + attention residual + U-net skips
    use_value_residual: bool = True
    use_attn_res: bool = True
    attn_res_split_qkv: bool = True  # F111A: 3-way AttnRes split Q/K/V depth routing (arXiv:2502.06785)
    attn_res_split_qkv_triton: bool = True  # F111 speed option: fused Triton 3-way AttnRes kernel (same math, -35ms/step)
    use_unet_skips: bool = True
    unet_skip_init: float = 0.25

    # Depth-uP residual branch scaling (F113A, arXiv:2310.02244)
    use_depth_mup: bool = True
    depth_mup_alpha: float = 1.0
    depth_mup_scale_lr: bool = False

    # PolyNorm
    polycom_order: int = 3

    # Hyper connections
    use_hyper_connections: bool = False
    hyper_dynamic: bool = True
    hyper_num_streams: int = 4
    hyper_tanh: bool = True

    # Latent Lattice F107b (arXiv:2611.21608)
    lattice_enabled: bool = True
    lattice_layers: list[int] = field(default_factory=lambda: [2, 3, 4, 5, 6, 7])
    lattice_dr: int = 256
    lattice_inj: bool = True
    lattice_film_after_qknorm: bool = True
    lattice_adamw: bool = True
    lattice_lr: float = 1e-3
    lattice_wd: float = 0.1
    lattice_vstream: bool = True
    lattice_scan_impl: str = "triton"  # F107e speed option (no recompile at seq switch)
    lattice_film_impl: str = "bf16cat"  # F107e speed option

    # KDA (off but configured)
    use_kda_interleaving: bool = False
    kda_chunk_size: int = 64
    kda_interleave_ratio: int = 4
    kda_interleave_with: str = "regular"
    kda_use_short_conv: bool = True
    kda_decay_rank: int | None = None

    # Sequence curriculum
    seq_curriculum_len: int = 384
    seq_curriculum_steps: int = 1200
    warmup_iters: int = 100

    # STEM (off)
    use_stem: bool = False
    stem_layers: list = field(default_factory=list)
    stem_ratio: float | None = None

    # Weight sharing (off)
    enable_weight_sharing: bool = False
    weight_sharing_groups: int = 1
    weight_sharing_pattern: list = field(default_factory=list)

    # TOP (off but configured)
    top_force_optimized: bool = True

    # Learning rate override (F99: Aurora eta)
    learning_rate: float = 0.03

    """About z-loss: instability occurs
    when the logits diverge and become very negative, as
    illustrated in Figure 4 for a 2.4M parameter model at
    learning rate 0.1. In contrast to the attention logit
    growth instability, this divergence occurs towards the
    end of training. The mitigation proposed by Chowdhery et al.
    [6] is to encourage log Z to remain close to
    zero."""

    z_loss_weight: float = 0.0  # 1e-4 from deepmind paper

    # optimizer - overriding Hyperparameters
    optimizer_name: str = (
        "Aurora"  # check get_optimizer() in bla_gpt/optimizers/__init__.py
    )
    optimizer_args: dict = field(
        default_factory=lambda: {
            "weight_decay": 0.025,
            "mu": 0.95,
            "nesterov": True,
            "pp_iterations": 2,
            "pp_beta": 0.5,
        }
    )


@dataclass
class Best1BConfig(BestConfig):
    """Locked 1B-active BlaGPT configuration for Atlantic-CC v1.0 streaming."""

    block_size: int = 4096
    vocab_size: int = 49152  # HuggingFaceTB/cosmo2-tokenizer (exact multiple of 64)
    n_layer: int = 18
    n_head: int = 16
    n_kv_head: int = 16
    n_embd: int = 2048
    mlp_expand: int = 4  # d_ff = 8192
    rope_theta: float = 1_000_000

    # Middle layers proportional to 18L (shared Engram table + Latent Lattice)
    engram_layers: list[int] = field(
        default_factory=lambda: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    )
    lattice_layers: list[int] = field(
        default_factory=lambda: [4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
    )

    # Tokenizer & streaming training defaults (50B tokens @ 1M tok/step)
    tokenizer_backend: str = "huggingface"
    tokenizer_name: str = "HuggingFaceTB/cosmo2-tokenizer"
    hf_dataset: str = "commoncrawl/atlantic-cc-v1.0"
    hf_dataset_config: Optional[str] = "default"
    hf_val_samples: int = 2000
    hf_cache_val_tokens: bool = True
    hf_val_name: str = "atlantic_cc"
    hf_val2_dataset: Optional[str] = "HuggingFaceFW/fineweb"
    hf_val2_dataset_config: Optional[str] = "sample-10BT"
    hf_val2_split: str = "train"
    hf_val2_samples: int = 2000
    hf_val2_name: str = "fineweb"
    # PRETRAINING.md best practices (Rules 2.2, 2.5, 3.7)
    z_loss_weight: float = 1e-4
    optimizer_args: dict = field(
        default_factory=lambda: {
            "weight_decay": 0.008,  # Rule 2.2: step-scaled for 47,684 steps @ lr=0.01
            "mu": 0.95,
            "nesterov": True,
            "pp_iterations": 2,
            "pp_beta": 0.5,
        }
    )

    sequence_length: int = 2048
    batch_size: int = 512  # 512 * 2048 = 1,048,576 tokens/step
    num_iterations: int = 47684  # ~50B tokens
    warmup_iters: int = 1000
    warmdown_iters: int = 9537  # final 20% WSD cooldown (Rule 2.5)
    final_lr_frac: float = 0.0
    context_schedule: str = "0:512,2000:2048,38147:4096"
    seq_curriculum_steps: int = 0  # superseded by context_schedule
    val_loss_every: int = 1000
    save_every: int = 2000
    keep_last_n_checkpoints: int = 3
    save_milestone_every: int = 10000
    grad_clip: float = 1.0


@dataclass
class BlaGPTV2Config(Best1BConfig):
    """Locked BlaGPT v2 configuration (T39/T43/T44 winner, Qwen3 151,936 vocab, 1.41B active)."""

    block_size: int = 4096
    vocab_size: int = 151936  # Qwen/Qwen3-1.7B tokenizer
    n_layer: int = 18
    n_head: int = 16
    n_kv_head: int = 4  # 4:1 GQA
    n_embd: int = 2048
    bias: bool = False
    attention: str = "regular"
    activation: str = "primer"
    mlp_expand: int = 6  # d_ff = 12288
    norm_layer: str = "rmsnorm"
    rmsnorm_before_qk: bool = True
    pos_encoding: str = "rotary"
    rope_theta: float = 1_000_000
    tie_embed_weights: bool = True
    zero_init_proj_layers: bool = True
    fp32_lm_head: bool = False

    # Kept v2 core features
    use_value_residual: bool = True
    use_unet_skips: bool = True
    unet_skip_init: float = 0.25
    use_depth_mup: bool = True
    depth_mup_alpha: float = 1.0
    depth_mup_scale_lr: bool = False

    # Cut v1 blocks for >=40% MFU
    rove: bool = False
    hisa: bool = False
    use_goat_sink_prior: bool = False
    use_composable_gated_attn: bool = False
    use_gated_norm: bool = False
    use_hybrid_norm: bool = False
    use_attn_res: bool = False
    attn_res_split_qkv: bool = False
    attn_res_split_qkv_triton: bool = False
    lattice_enabled: bool = False
    lattice_layers: list[int] = field(default_factory=list)
    lattice_adamw: bool = False
    use_engram: bool = False
    engram_layers: list[int] = field(default_factory=list)

    # Tokenizer & training defaults (300B WSD: 240B trunk + 60B cooldown)
    tokenizer_backend: str = "huggingface"
    tokenizer_name: str = "Qwen/Qwen3-1.7B"
    z_loss_weight: float = 1e-4
    grad_clip: float = 1.0
    learning_rate: float = 0.01
    optimizer_name: str = "Aurora"
    optimizer_args: dict = field(
        default_factory=lambda: {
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
        }
    )

    sequence_length: int = 4096
    batch_size: int = 256  # 256 * 4096 = 1,048,576 tokens/step
    device_batch_size: int = 8
    context_schedule: str = ""
    num_iterations: int = 228882  # 240B constant-LR trunk
    warmup_iters: int = 1000
    warmdown_iters: int = 0
    final_lr_frac: float = 0.0
