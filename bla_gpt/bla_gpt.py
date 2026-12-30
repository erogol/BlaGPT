"""
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import inspect
import math
from dataclasses import dataclass, field, replace

import torch
import torch.nn as nn

from attentions import (Attention, ComposableGatedAttention, DilatedAttention, ExclusiveSelfAttention, ForgettingAttention,
                        GatedAttention, GOATSinkAttention, KDAAttention, KVShiftingAttention,
                        MultiheadDiffAttn, MultiheadDiffAttnv2, MultiHeadLatentAttention,
                        MultiTokenAttention, PattentionSelfAttention, soft_cap)
from coqpit import Coqpit
from losses import compute_fsp_loss, compute_top_loss, compute_topk_kl_loss, compute_z_loss
from mlps import (MLP, GeGLU_MLP, Maxout_MLP, Negout_MLP, PolyNorm_MLP,
                  PolyReLU_MLP, Primer_MLP, STEM_MLP, SwiGLU_MLP, tapered_mlp_dims)
from modules.canon_layer import CanonLayer
from modules.pattention import Pattention
from norms import DyTNorm, GatedNorm, LayerNorm, PreAffineRMSNorm, RMSNorm
from torch.nn import functional as F
try:
    from kernels.attn_res_triton import attn_res_mix_3way_triton
except ImportError:
    attn_res_mix_3way_triton = None

#
# Model Configs
#


@dataclass
class GPTConfig(Coqpit):
    """Default values for the best performed model so far"""

    block_size: int = 1024
    vocab_size: int = 50304  # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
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

    # Token Order Prediction (TOP) parameters
    use_top: bool = False  # Whether to use Token Order Prediction auxiliary loss
    top_window_size: int = 1024  # Window size for TOP target construction (should be <= block_size)
    top_loss_weight: float = 1.0  # Weight for TOP loss in combined loss
    top_force_optimized: bool = True  # Force optimized Triton implementation, fail if not available

    # Future Summary Prediction (FSP) parameters.
    # Mahajan et al., "Beyond Multi-Token Prediction: Pretraining LLMs with
    # Future Summaries" (arXiv:2510.14751). Handcrafted bag-of-words variant
    # (paper's "FSP-BCE"), Eq. 9-10. 0.0 = disabled, exact NTP-only behavior,
    # no extra parameters.
    fsp_weight: float = 0.0  # Weight for the FSP auxiliary loss; 0.0 disables it entirely
    fsp_horizon: int = 100  # tau: future window is (x_{t+2}, ..., x_{t+tau}); paper Table 3 tests tau=12 and tau=100 (long-range), we use 100
    fsp_eot_token_id: int = 50256  # GPT-2 tiktoken <|endoftext|> id used to keep the FSP window from crossing document boundaries (see data/fineweb.py)

    # Transformer parameters
    norm_layer: str = "rmsnorm"  # type of normalization layer to use
    attention: str = "regular"  # attention type in `get_attention()`
    activation: str = "polynorm"  # activation type in `get_mlp()`
    polycom_order: int = 3  # order of polynomial for PolyCom activations (polyrelu/polynorm)
    use_soft_logit_capping: bool = False
    n_kv_head: int = 4  # Number of heads for the key and value (Grouped Query Attention), if n_kv_head == n_head, it is full attention
    tie_embed_weights: bool = True
    zero_init_proj_layers: bool = True
    rmsnorm_before_qk: bool = True
    pos_encoding: bool = "rotary"
    use_res_weights: bool = False
    use_qkv_bias: bool = False  # from Qwen, for better length generalization. Not an issue with block_size=1024
    use_pre_post_norm: bool = False  # from Qwen, for better training stability
    rope_theta: float = 10000  # 1000000.0 in llama3 models
    rope_variant: str = "standard"  # Options: "standard" (2D rotations) or "simplified" (concatenation)
    # RoVE: rotary value embeddings (arXiv:2606.11275). Rotates each value by
    # its own position before aggregation, and inverts the rotation on the
    # attention output before the output projection. Off by default; when
    # off, behavior is exactly unchanged. Supported with pos_encoding=="rotary"
    # (rope_variant=="standard" only) and, as a hybrid, with
    # pos_encoding=="grape_a_qgate".
    rove: bool = False
    # GRAPE-A query-gated additive position bias (arXiv:2512.07805),
    # active only when pos_encoding == "grape_a_qgate" (replaces RoPE)
    grape_omega_init: float = 1.0  # initial per-head decay rate (softplus-parameterized)
    grape_v_init_std: float = None  # gate vector init std; None => 1/sqrt(head_dim)
    grape_v_l2_norm: bool = True  # L2-normalize the gate vector v_h
    use_per_token_output_bias: bool = (
        False  # use an embedding layer to add a bias to each token prediction
    )
    use_softpick: bool = False  # use softpick instead of softmax in attention block - https://arxiv.org/html/2504.20966v1
    # when True model defaults to vanilla attention instead of flash attention

    # T45 Falcon fast-weight memory (arXiv:2608.27763v1), used when attention is
    # "delta_unshifted", "falcon1", "inner_unshifted" or "falcon1a" (see falcon.py).
    # The chunk size changes memory and speed only, not the result.
    falcon_chunk_size: int = 128
    falcon_horizon_min: float = 16.0  # initial memory horizon (tokens), first KV head
    falcon_horizon_max: float = 4096.0  # initial memory horizon (tokens), last KV head
    falcon_checkpoint: bool = True  # recompute the Falcon kernel in backward to save VRAM
    # T46: replace only these zero-based depths with the selected Falcon layer.
    falcon_layers: list[int] = field(default_factory=list)
    falcon_layer_variant: str = "falcon1"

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

    # Hyper-Connections parameters
    use_hyper_connections: bool = False  # Replace residual connections with Hyper-Connections streams
    hyper_num_streams: int = 4  # Expansion rate n from the paper, DHCx4 by default
    hyper_dynamic: bool = True  # Use dynamic input-dependent HC matrices
    hyper_tanh: bool = True  # Apply tanh to dynamic HC deltas

    # Transformer block with token embedding parameters
    # no paper AFAIK but hinted in Gemma3n
    use_per_layer_token_emb: bool = (
        False  # Whether to add token embedding to the block input
    )
    per_layer_token_emb_dim: int = 256  # Dimension of the per-layer token embedding, if use_per_layer_token_emb is True

    # Sequence-length curriculum (experiment: seq-curriculum)
    seq_curriculum_steps: int = 0
    seq_curriculum_len: int = 512
    warmup_iters: int = 250  # LR warmup steps (reachable from experiment configs)
    device_batch_size: int = 32  # per-device batch size (reachable from experiment configs)
    mlp_expand: int = 4  # MLP hidden expansion factor (Primer_MLP)
    use_tapered_mlp: bool = False  # Tapered LMs (arXiv:2606.23670): cosine-taper per-layer Primer MLP width, budget-preserving
    use_attn_res: bool = False  # Attention Residuals (Kimi/MoonshotAI): softmax attention over prior layer outputs instead of additive residual stream
    attn_res_heads: int = 1  # Multi-Head Attention Residuals (arXiv:2607.27230): split the depth-routing query into H groups, each with its own softmax over depth. H=1 is exactly the original single-head routing.
    attn_res_split_qkv: bool = False  # F111: 3-way AttnRes split Q/K/V depth routing (inspired by DeepCrossAttention arXiv:2502.06785). Default off.
    attn_res_split_qkv_triton: bool = False  # F111 speed option: fused Triton kernel for 3-way AttnRes depth mix (CUDA, H=1). Default off.
    use_goat_sink_prior: bool = False  # GOAT key-only sink prior (arXiv:2601.15380, Litman & Guo, 2026)
    use_pre_affine_norm: bool = False  # PreAffineRMSNorm: Qiu et al. 2026 (arXiv:2601.22966) Sec.3.3
    use_gated_norm: bool = False  # GatedNorm: Qiu et al. 2026 (arXiv:2601.22966) Sec.3.4
    gated_norm_rank: int = 16  # bottleneck rank r for GatedNorm low-rank gate
    affine_attn_momentum: float = 0.95  # EMA momentum rho for affine-scaled attention alpha_ma
    use_hybrid_norm: bool = False  # HybridNorm (arXiv:2503.04598): QKV-norm in attention + Post-Norm in FFN
    use_composable_gated_attn: bool = False  # Composable Gated Attention (arXiv:2505.06708) on top of GOAT sink
    attn_res_block_size: int = 0  # Block AttnRes: attend over block-level sums (0 = full per-layer AttnRes)
    use_value_residual: bool = False  # Value Residual Learning (arXiv:2410.17897): learnable-plus mix of first-layer V into deeper layers
    use_embed_value_residual: bool = False  # F103 (Ripple-65B valres): each layer projects V from lerp(normed token embedding, normed hidden, sigmoid(lam_l)), lam_l init 0
    use_affine_scaled_attn: bool = False  # Affine-Scaled Attention (arXiv:2602.23057): [alpha*softmax + beta] @ V with EMA-tracked beta
    affine_attn_momentum: float = 0.95  # EMA momentum rho for alpha_ma in affine-scaled attention
    use_unet_skips: bool = False  # U-net long skips (F87, modded-nanogpt lineage): decoder layer i adds w_i * encoder(n-1-i) output
    unet_skip_init: float = 0.25  # init for U-net skip scalars (chain-20 best: 0.25)
    muddformer_mix: bool = False  # MUDDformer residual mix (arXiv:2502.12147): blends a stored reference-layer hidden state into later layers via a per-layer learned scalar
    muddformer_ref_layer: int = 0  # which layer's post-block hidden state to store and mix into later layers
    use_oasis_depth_softmax1: bool = False  # OASIS depth-Softmax1 null route for AttnResidual (arXiv:2605.17887), default off
    # F107 Lattice of Latents (arXiv:2611.21608): per-layer horizontal latent with affine scan, FiLM on q/k/v, MLP shift. Default off.
    lattice_enabled: bool = False
    lattice_layers: list[int] = field(default_factory=list)  # empty = paper E4/L16/D4 ratio: skip round(n_layer/6) layers at each end
    lattice_dr: int = 256  # horizontal latent width d_r
    lattice_inj: bool = True  # input injection (App. A.2.2): normed token embedding into Delta and c
    # F107b fixes, each default off (F107 behaviour unchanged).
    lattice_film_after_qknorm: bool = False  # fix 1: FiLM q/k after the per-head QK RMSNorm, before RoPE
    lattice_adamw: bool = False  # fix 2: all Lattice params in separate AdamW groups (not Aurora)
    lattice_lr: float = 1e-3  # fix 2: peak lr of the Lattice AdamW groups (same schedule as the rest)
    lattice_wd: float = 0.1  # fix 2: decay on Lattice weights, r_0, norm gains; none on biases, a_log
    lattice_vstream: bool = False  # fix 3: depth-wise readout stream (Sec. 3.2.2)
    lattice_scan_impl: str = "hs"  # F107c: "hs" (Hillis-Steele) or "triton" (CUDA; no recompile at seq switch)
    lattice_film_impl: str = "fp32"  # F107d: "fp32" (default), "bf16" (bf16 FiLM math) or "bf16cat" (bf16 + MLP shift in c_fc)
    # F108 Multi-Branch Transformer (arXiv:2611.19800): prelude -> mbt_branches parallel branches
    # (same input H, own weights) -> concat fusion -> coda. 0 = off (bit-identical base model).
    mbt_branches: int = 0  # 0 (off) or 2
    mbt_prelude: int = 3  # shared prelude blocks h[0..mbt_prelude-1]
    mbt_branch_depth: int = 2  # blocks per branch; coda = n_layer - mbt_prelude - mbt_branches * mbt_branch_depth
    # F109 latent feedback (arXiv:2611.20404; LoRM lorm/model/feedback.py): u_t = e_t + W rms(h_{t-1}),
    # h = top state before ln_f. Train: 1 pass w.p. latent_feedback_p1, else a no-grad pass then a fed pass. Default off.
    latent_feedback: bool = False
    latent_feedback_p1: float = 0.15  # LoRM configs/feedback.yaml pass_mix [0.15, 0.85]
    # F110 HiSA (arXiv 2611.26363): keep RoPE pair l of the QK dot product only while (i-j)*theta_l < Phi.
    # Exact per-pair rule (Triton kernel, head_dim 64). Default off (bit-identical base model).
    hisa: bool = False
    hisa_angle_deg: float = 90.0

    # Engram: N-gram hash memory lookup
    # Variants: "ngram_lambda" (model-level lambda mixing), "simple" (SimpleEngram), "minimal" (MinimalEngram)
    use_engram: bool = False
    engram_variant: str = "ngram_lambda"  # "ngram_lambda", "simple", or "minimal"
    engram_ngram: int = 3  # N-gram size (2=bigrams, 3=trigrams, etc.)
    engram_vocab_mult: int = 5  # Hash table size multiplier (table_size = mult * vocab_size)
    engram_share_embedding: bool = True  # Share embedding across layers
    engram_normalize_tokens: bool = False  # Normalize tokens to a shared class before n-gram hashing (PR #375 style), reduces hash collisions

    # Dilated attention parameters
    segment_sizes: list[int] = field(default_factory=lambda: [64, 128, 256, 512, 1024])
    dilation_rates: list[int] = field(default_factory=lambda: [1, 2, 4, 6, 12])

    # KDA (Kimi Delta Attention) parameters
    kda_chunk_size: int = 64  # Chunk size for KDA chunkwise computation
    kda_use_short_conv: bool = True  # Whether to use short convolutions in KDA
    kda_decay_rank: int = None  # Rank for low-rank decay projection (defaults to head_dim)

    # KDA interleaving parameters (like Kimi-Linear's 3:1 KDA-to-full-attention ratio)
    use_kda_interleaving: bool = False  # Enable KDA/full attention interleaving
    kda_interleave_with: str = "regular"  # Attention type for non-KDA layers ("regular", "latent", etc.)
    kda_interleave_ratio: int = 4  # Use full attention every N layers (4 = 3:1 ratio like Kimi-Linear)

    # Weight sharing parameters
    enable_weight_sharing: bool = False  # Whether to enable weight sharing between layers
    weight_sharing_pattern: list[int] = field(default_factory=lambda: [])  # Pattern for weight sharing: [0, 0, 1, 1] means layers 0&1 share weights, layers 2&3 share weights
    weight_sharing_groups: int = 1  # Number of weight sharing groups (alternative to pattern specification)

    # STEM (Scaling Transformers with Embedding Modules) parameters
    use_stem: bool = False  # Enable STEM: replace up-projection with token-indexed embeddings
    stem_ratio: str = None  # "1/3", "1/2", or "full" - auto-compute which layers use STEM
    stem_layers: list[int] = field(default_factory=list)  # Or specify exact layer indices

    """About z-loss: instability occurs
    when the logits diverge and become very negative, as
    illustrated in Figure 4 for a 2.4M parameter model at
    learning rate 0.1. In contrast to the attention logit
    growth instability, this divergence occurs towards the
    end of training. The mitigation proposed by Chowdhery et al.
    [6] is to encourage log Z to remain close to
    zero."""

    z_loss_weight: float = 0.0  # 1e-4 from deepmind paper
    slm_keep_ratio: float = 1.0  # Rho-1 SLM: fraction of highest excess-loss tokens kept during training (1.0 = disabled)
    kd_alpha: float = 0.0  # Online logit KD weight in (1 - alpha) * CE + alpha * T^2 * KL (0.0 = disabled)
    kd_temperature: float = 1.0  # Softmax temperature for online logit KD
    fp32_lm_head: bool = False  # Run lm_head projection in FP32 with autocast disabled (POSTTRAINING 2.7)

    # optimizer - overriding Hyperparameters
    optimizer_name: str = (
        "Muon"  # check get_optimizer() in bla_gpt/optimizers/__init__.py
    )
    optimizer_args: dict = field(
        default_factory=lambda: {
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "weight_decay": 0.0,
        }
    )

    # F112: LoomFormer (arXiv:2611.30634) dual-stream rewirable circuits
    use_loom: bool = False
    loom_d_k: int = 24
    loom_d_r: int = 144
    loom_rope_dim: int = 16
    loom_m_shift: bool = True
    loom_ffn_x_dim: int = 0
    loom_ffn_m_dim: int = 0
    loom_last_ffn_x_dim: int = 0
    loom_ffn_m_ratio: float = 1.0 / 3.0
    loom_init_std: float = 0.006
    loom_read_gate_init: float = 0.05
    loom_static_read_gate_init: float = 0.99
    loom_write_gate_init: float = 0.1
    loom_m_shift_init: float = 0.5
    loom_read_key_scale: float = 0.1
    loom_read_key_eps: float = 1e-4
    loom_write_eps: float = 1e-6
    loom_rms_eps: float = 1e-6
    loom_clone_vo_init: bool = True
    loom_adamw: bool = True
    loom_lr: float = 1e-3
    loom_wd: float = 0.1

    # F113: Depth-uP (Yang et al., 2023, arXiv:2310.02244).
    # Scales each residual branch by depth_mup_alpha / sqrt(n_layer) and (when
    # depth_mup_scale_lr=True) hidden 2D matrix LRs by 1 / sqrt(n_layer).
    # Default off (bit-identical).
    use_depth_mup: bool = False
    depth_mup_alpha: float = 1.0
    depth_mup_scale_lr: bool = True

    # This is dumb and needs to change 🧑‍🔬
    def is_kda_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.kda_interleave_ratio != 0

    def get_layer_attention_type(self, layer_idx: int) -> str:
        if self.is_kda_layer(layer_idx):
            return "kda"
        return self.kda_interleave_with

    def is_stem_layer(self, layer_idx: int) -> bool:
        """Check if layer should use STEM based on config"""
        if not self.use_stem:
            return False

        # Never replace first layer (critical for initial processing)
        if layer_idx == 0:
            return False

        # Explicit layer list
        if self.stem_layers:
            return layer_idx in self.stem_layers

        # Auto-compute based on ratio
        if self.stem_ratio == "1/3":
            return (layer_idx + 1) % 3 == 0
        elif self.stem_ratio == "1/2":
            return (layer_idx + 1) % 2 == 0
        elif self.stem_ratio == "full":
            return True

        return False

    def __post_init__(self):
        from falcon import FALCON_VARIANTS

        if self.falcon_layer_variant not in FALCON_VARIANTS:
            raise ValueError(f"Unknown falcon_layer_variant: {self.falcon_layer_variant}")
        if len(set(self.falcon_layers)) != len(self.falcon_layers):
            raise ValueError("falcon_layers must not contain duplicates")
        if any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < self.n_layer
               for i in self.falcon_layers):
            raise ValueError(f"falcon_layers indexes must be integers in [0, {self.n_layer - 1}]")

        # check one of use_canon_layers or use_parallel_blocks or use_per_layer_token_emb is True or None is true
        if (
            self.use_canon_layers
            or self.use_parallel_blocks
            or self.use_per_layer_token_emb
        ) and not (
            self.use_canon_layers
            ^ self.use_parallel_blocks
            ^ self.use_per_layer_token_emb
        ):
            raise ValueError(
                "Exactly one of use_canon_layers, use_parallel_blocks, or use_per_layer_token_emb must be True"
            )

        # Validate weight sharing parameters
        if self.enable_weight_sharing:
            if self.weight_sharing_pattern and len(self.weight_sharing_pattern) != self.n_layer:
                raise ValueError(
                    f"weight_sharing_pattern length ({len(self.weight_sharing_pattern)}) must match n_layer ({self.n_layer})"
                )
            if not self.weight_sharing_pattern and self.weight_sharing_groups <= 0:
                raise ValueError("weight_sharing_groups must be positive when weight_sharing_pattern is not provided")
            if not self.weight_sharing_pattern and self.weight_sharing_groups > self.n_layer:
                raise ValueError("weight_sharing_groups cannot exceed n_layer")

            # Generate pattern from groups if pattern not provided
            if not self.weight_sharing_pattern:
                layers_per_group = self.n_layer // self.weight_sharing_groups
                self.weight_sharing_pattern = []
                for i in range(self.n_layer):
                    group_id = i // layers_per_group
                    # Ensure we don't exceed the number of groups
                    group_id = min(group_id, self.weight_sharing_groups - 1)
                    self.weight_sharing_pattern.append(group_id)

        # Validate rope_variant when rotary encoding is used
        if self.pos_encoding == "rotary":
            if self.rope_variant not in ['standard', 'simplified']:
                raise ValueError(f"rope_variant must be 'standard' or 'simplified', got {self.rope_variant}")

        # Validate rove (RoVE, rotary value embeddings)
        if self.rove:
            if self.pos_encoding == "rotary":
                if self.rope_variant != "standard":
                    raise ValueError(
                        "rove=True requires rope_variant='standard' "
                        f"(RoVE needs an invertible 2D rotation); got {self.rope_variant!r}."
                    )
            elif self.pos_encoding != "grape_a_qgate":
                raise ValueError(
                    "rove=True is only supported with pos_encoding='rotary' "
                    "(rope_variant='standard') or pos_encoding='grape_a_qgate' "
                    f"(RoVE hybrid); got {self.pos_encoding!r}."
                )

        # Validate TOP configuration
        if self.use_top and self.top_window_size > self.block_size:
            raise ValueError(
                f"TOP window size ({self.top_window_size}) cannot be larger than block size ({self.block_size})"
            )

        # Validate FSP configuration
        if self.fsp_weight > 0.0:
            if self.fsp_horizon < 2:
                raise ValueError(
                    f"fsp_horizon ({self.fsp_horizon}) must be >= 2 (window is x_{{t+2}}..x_{{t+tau}})"
                )
            if self.fsp_horizon > self.block_size:
                raise ValueError(
                    f"fsp_horizon ({self.fsp_horizon}) cannot be larger than block size ({self.block_size})"
                )


@dataclass
class TokenformerConfig(GPTConfig):
    """Default values for the best performed model so far"""

    block_size: int = 1024
    vocab_size: int = 50304  # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 8
    n_embd: int = 128
    dropout: float = 0.0
    bias: bool = False  # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster

    # New multi-token prediction parameters
    n_predict: int = 1  # Number of future tokens to predict (1 = standard GPT)
    share_prediction_heads: bool = (
        False  # Whether to share parameters between prediction heads
    )

    norm_layer: str = "rmsnorm"
    attention: str = "pattention"
    activation: str = "pattention"
    use_soft_logit_capping: bool = False
    n_kv_head: int = 8  # Number of heads for the key and value (Grouped Query Attention), if n_kv_head == n_head, it is full attention
    tie_embed_weights: bool = True
    zero_init_proj_layers: bool = False
    rmsnorm_before_qk: bool = True
    pos_encoding: bool = "rotary"
    use_res_weights: bool = False
    use_pre_post_norm: bool = True

    # pattention parameters
    param_token_num: int = 4096


#
# Builders
#


def get_attention(config, depth=None):
    if (config.attention == "regular" and depth is not None
            and depth in getattr(config, "falcon_layers", [])):
        from falcon import FalconAttention
        return FalconAttention(replace(config, attention=config.falcon_layer_variant))

    # Support layer-specific attention when interleaving is enabled
    attn_type = config.attention
    if depth is not None and config.use_kda_interleaving:
        attn_type = config.get_layer_attention_type(depth)

    if attn_type == "regular":
        return Attention(config)
    elif attn_type == "xsa":
        if getattr(config, "use_affine_scaled_attn", False):
            from attentions import AffineScaledAttention
            return AffineScaledAttention(config)
        if getattr(config, "use_composable_gated_attn", False):
            return ComposableGatedAttention(config)
        if getattr(config, "use_goat_sink_prior", False):
            return GOATSinkAttention(config)
        return ExclusiveSelfAttention(config)
    if attn_type == "latent":
        return MultiHeadLatentAttention(config)
    elif attn_type == "DiffAttn":
        return MultiheadDiffAttn(config, depth)
    elif attn_type == "pattention":
        return PattentionSelfAttention(config)
    elif attn_type == "kvshifting":
        return KVShiftingAttention(config)
    elif attn_type == "dilated":
        return DilatedAttention(config)
    elif attn_type == "forgetting":
        return ForgettingAttention(config)
    elif attn_type == "multi-token":
        return MultiTokenAttention(config)
    elif attn_type == "kda":
        return KDAAttention(config)
    elif attn_type == "pope":
        from attentions import PoPEAttention
        return PoPEAttention(config)
    elif attn_type == "gated":
        return GatedAttention(config)
    elif attn_type in ("delta_unshifted", "falcon1", "inner_unshifted", "falcon1a"):
        from falcon import FalconAttention
        return FalconAttention(config)
    elif attn_type == "DiffAttnv2":
        return MultiheadDiffAttnv2(config)
    raise ValueError(f"Unrecognized attention type {attn_type}")


def get_norm(config):
    if config.norm_layer == "rmsnorm":
        if getattr(config, "use_gated_norm", False):
            return GatedNorm(config.n_embd, rank=getattr(config, "gated_norm_rank", 16))
        if getattr(config, "use_pre_affine_norm", False):
            return PreAffineRMSNorm(config.n_embd)
        return RMSNorm(config.n_embd)
    elif config.norm_layer == "layernorm":
        return LayerNorm(config.n_embd, config.bias)
    elif config.norm_layer == "dytnorm":
        return DyTNorm(config.n_embd)
    raise ValueError(f"Unrecognized norm type {config.norm_layer}")


def get_mlp(config, layer_idx=None, ff_dim=None):
    # Check if this layer should use STEM
    if layer_idx is not None and config.is_stem_layer(layer_idx):
        return STEM_MLP(config)

    if getattr(config, "use_tapered_mlp", False) and config.activation != "primer":
        raise ValueError("use_tapered_mlp is only supported with activation='primer'")

    # Standard MLP selection
    if config.activation == "gelu":
        return MLP(config, ff_dim=ff_dim)
    elif config.activation == "geglu":
        return GeGLU_MLP(config)
    elif config.activation == "swiglu":
        return SwiGLU_MLP(config)
    elif config.activation == "primer":
        if ff_dim is not None:
            return Primer_MLP(config, ff_dim=ff_dim)
        if getattr(config, "use_tapered_mlp", False) and layer_idx is not None:
            base_d_ff = getattr(config, "mlp_expand", 4) * config.n_embd
            layer_dims = tapered_mlp_dims(base_d_ff, config.n_layer)
            return Primer_MLP(config, ff_dim=layer_dims[layer_idx])
        return Primer_MLP(config)
    elif config.activation == "negout":
        return Negout_MLP(config)
    elif config.activation == "maxout":
        return Maxout_MLP(config)
    elif config.activation == "polyrelu":
        return PolyReLU_MLP(config)
    elif config.activation == "polynorm":
        return PolyNorm_MLP(config)
    elif config.activation == "pattention":
        return Pattention(config)
    raise ValueError(f"Unrecognized activation type {config.activation}")


class MultiTokenPredictionHead(nn.Module):
    """Head for predicting multiple future tokens"""

    def __init__(self, config, head_index):
        super().__init__()
        self.head_index = head_index
        self.norm = get_norm(config)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(self, x):
        x = self.norm(x)
        return self.head(x)


#
# Transformer Block Variants
#


class Block(nn.Module):
    """
    A single Transformer block with attention and MLP layers.
    """

    def __init__(self, config, depth):
        super().__init__()
        self.ln_1 = get_norm(config)
        self.attn = get_attention(config, depth)
        self.ln_2 = get_norm(config)
        self.mlp = get_mlp(config, depth)  # Pass depth for STEM layer selection
        self.use_hybrid_norm = getattr(config, "use_hybrid_norm", False)

        # Optional norm layers as per Gemma2
        self.ln_3 = get_norm(config) if config.use_pre_post_norm else None
        self.ln_4 = get_norm(config) if config.use_pre_post_norm else None

        # Initialize closer to zero for better training stability
        self.res_w1 = nn.Parameter(torch.ones(1)) if config.use_res_weights else None
        self.res_w2 = nn.Parameter(torch.ones(1)) if config.use_res_weights else None

        # F113: Depth-uP branch multiplier alpha / sqrt(L); None when disabled (zero overhead).
        self.depth_mup_scale = (
            float(config.depth_mup_alpha) / math.sqrt(config.n_layer)
            if getattr(config, "use_depth_mup", False)
            else None
        )

    def _process_branch(self, x, ln_pre, branch_fn, ln_post=None, res_weight=None, **kwargs):
        # Process input through branch (attention or MLP)
        branch_out = branch_fn(ln_pre(x), **kwargs)

        # Apply optional post-normalization
        if ln_post is not None:
            branch_out = ln_post(branch_out)

        # F113: Depth-uP residual branch scaling
        if self.depth_mup_scale is not None:
            branch_out = branch_out * self.depth_mup_scale

        # Apply optional residual weight
        if res_weight is not None:
            return res_weight * x + branch_out
        return x + branch_out

    def forward(self, x, x_k=None, x_v=None, kv_cache=None, layer_idx=None, step_ctx=None, **kwargs):
        # Attention branch (only passes x_k/x_v/cache kwargs when active)
        if x_k is None and x_v is None and kv_cache is None:
            x = self._process_branch(x, self.ln_1, self.attn, self.ln_3, self.res_w1)
        else:
            attn_kwargs = {}
            if x_k is not None:
                attn_kwargs["x_k"] = self.ln_1(x_k)
            if x_v is not None:
                attn_kwargs["x_v"] = self.ln_1(x_v)
            if kv_cache is not None:
                attn_kwargs["kv_cache"] = kv_cache
                attn_kwargs["layer_idx"] = layer_idx
                attn_kwargs["step_ctx"] = step_ctx
            x = self._process_branch(x, self.ln_1, self.attn, self.ln_3, self.res_w1, **attn_kwargs)

        # MLP branch - pass kwargs through
        x = self._process_branch(x, self.ln_2, self.mlp, self.ln_4, self.res_w2, **kwargs)

        return x


class HyperConnection(nn.Module):
    """Hyper-Connection wrapper for one residual branch.

    Keeps multiple residual streams H and replaces x + T(x) with the paper's
    A_m/A_r/B stream mixing. Static matrices follow layer-wise initialization;
    optional dynamic deltas are zero-initialized so the model starts from the
    static schedule.
    """

    def __init__(self, config, depth):
        super().__init__()
        self.num_streams = config.hyper_num_streams
        self.dynamic = config.hyper_dynamic
        self.use_tanh = config.hyper_tanh

        if self.num_streams < 1:
            raise ValueError("hyper_num_streams must be >= 1")

        b = torch.ones(self.num_streams)
        a_m = torch.zeros(self.num_streams)
        a_m[depth % self.num_streams] = 1.0
        a_r = torch.eye(self.num_streams)

        self.B = nn.Parameter(b)
        self.A_m = nn.Parameter(a_m)
        self.A_r = nn.Parameter(a_r)
        self.B._no_weight_decay = True
        self.A_m._no_weight_decay = True
        self.A_r._no_weight_decay = True

        if self.dynamic:
            self.dynamic_norm = get_norm(config)
            self.dynamic_beta_scale = nn.Parameter(torch.ones(()) * 1e-2)
            self.dynamic_alpha_scale = nn.Parameter(torch.ones(()) * 1e-2)
            self.W_beta = nn.Linear(config.n_embd, 1, bias=False)
            self.W_m = nn.Linear(config.n_embd, 1, bias=False)
            self.W_r = nn.Linear(config.n_embd, self.num_streams, bias=False)
            nn.init.zeros_(self.W_beta.weight)
            nn.init.zeros_(self.W_m.weight)
            nn.init.zeros_(self.W_r.weight)
        else:
            self.dynamic_norm = None
            self.W_beta = None
            self.W_m = None
            self.W_r = None

    def _dynamic_matrices(self, streams):
        # streams: [B, T, S, C]
        if not self.dynamic:
            return self.B, self.A_m, self.A_r

        normed = self.dynamic_norm(streams)
        b_delta = self.W_beta(normed).squeeze(-1)  # [B, T, S]
        m_delta = self.W_m(normed).squeeze(-1)  # [B, T, S]
        r_delta = self.W_r(normed)  # [B, T, S, S]
        if self.use_tanh:
            b_delta = torch.tanh(b_delta)
            m_delta = torch.tanh(m_delta)
            r_delta = torch.tanh(r_delta)
        b_delta = b_delta * self.dynamic_beta_scale
        m_delta = m_delta * self.dynamic_alpha_scale
        r_delta = r_delta * self.dynamic_alpha_scale
        return self.B + b_delta, self.A_m + m_delta, self.A_r + r_delta

    def forward(self, streams, branch_fn, ln_pre, ln_post=None, res_weight=None, **kwargs):
        B, A_m, A_r = self._dynamic_matrices(streams)

        branch_in = torch.einsum("btsc,bts->btc", streams, A_m) if self.dynamic else torch.einsum("btsc,s->btc", streams, A_m)
        pre = getattr(self, "_lattice_pre", None)
        if pre is not None:
            # F107 Sec. 3.3: one latent per layer, read from the mixed input.
            mod, holder, key = pre
            mod.step(holder, key, branch_in)
        branch_out = branch_fn(ln_pre(branch_in), **kwargs)

        if ln_post is not None:
            branch_out = ln_post(branch_out)
        if res_weight is not None:
            branch_out = res_weight * branch_in + branch_out

        carried = torch.einsum("btsc,btus->btuc", streams, A_r.transpose(-1, -2)) if self.dynamic else torch.einsum("btsc,su->btuc", streams, A_r)
        injected = branch_out.unsqueeze(2) * B.unsqueeze(-1) if self.dynamic else branch_out.unsqueeze(2) * B.view(1, 1, -1, 1)
        return carried + injected


class HyperBlock(Block):
    """Block variant that replaces residual connections with Hyper-Connections."""

    def __init__(self, config, depth):
        super().__init__(config, depth)
        self.attn_hyper = HyperConnection(config, depth * 2)
        self.mlp_hyper = HyperConnection(config, depth * 2 + 1)

    def forward(self, x, **kwargs):
        x = self.attn_hyper(x, self.attn, self.ln_1, self.ln_3, self.res_w1)
        x = self.mlp_hyper(x, self.mlp, self.ln_2, self.ln_4, self.res_w2, **kwargs)
        return x


class BlockWithTokenEmbedding(Block):
    """
    Based on the explanation in https://old.reddit.com/r/LocalLLaMA/comments/1kuy45r/gemma_3n_architectural_innovations_speculation/
    """

    def __init__(self, config, depth):
        super().__init__(config, depth)
        # Add token embedding layer
        self.token_embedding = nn.Embedding(
            config.vocab_size, config.per_layer_token_emb_dim
        )
        self.emb_proj_down = nn.Linear(
            config.n_embd, config.per_layer_token_emb_dim, bias=config.bias
        )
        self.emb_proj_up = nn.Linear(
            config.per_layer_token_emb_dim, config.n_embd, bias=config.bias
        )

    def forward(self, x, **kwargs):
        # Pass kwargs through to parent (includes token_ids)
        x = super().forward(x, **kwargs)

        # Extract idx from kwargs for token embedding lookup
        idx = kwargs.get('token_ids')
        if idx is None:
            raise ValueError("BlockWithTokenEmbedding requires token_ids in kwargs")

        # Residual down projection
        x_down = self.emb_proj_down(x)
        x_down = torch.nn.functional.gelu(x_down)

        # Add token embedding to the block input
        x_down = x_down * self.token_embedding(idx)

        # Residual up projection
        return x + self.emb_proj_up(x_down)


class ParallelBlock(Block):
    """
    A Transformer block that runs Attention and MLP branches in parallel
    with causal constraints.
    """

    def _process_branch(self, x, ln_pre, branch_fn, ln_post=None, **kwargs):
        # Process input through branch (attention or MLP)
        branch_out = branch_fn(ln_pre(x), **kwargs)

        # Apply optional post-normalization
        if ln_post is not None:
            branch_out = ln_post(branch_out)
        return branch_out

    def forward(self, x, **kwargs):
        # Attention branch (doesn't need kwargs)
        x1 = self._process_branch(x, self.ln_1, self.attn, self.ln_3)

        # MLP branch - pass kwargs through
        x2 = self._process_branch(x, self.ln_2, self.mlp, self.ln_4, **kwargs)

        # Zero out future influences - each position only influenced by current and past tokens
        return x + x1 + x2


class CanonBlock(Block):
    """
    A Transformer block that applies a CanonLayer before both attention and MLP operations.
    Inherits from the standard Block class and adds causal 1D convolution layers.

    """

    # NOTE: For some reason, there is future leakage in the CanonBlock, getting very low training loss very fast.

    def __init__(self, config, depth, canon_kernel_size=4):
        super().__init__(config, depth)

        # Add CanonLayers before attention and MLP
        self.canon_attn = CanonLayer(
            hidden_dim=config.n_embd, kernel_size=canon_kernel_size
        )
        self.canon_mlp = CanonLayer(
            hidden_dim=config.n_embd, kernel_size=canon_kernel_size
        )

    def _process_branch(
        self, x, ln_pre, branch_fn, canon_fn, ln_post=None, res_weight=None, **kwargs
    ):
        # Pre-norm
        branch_out = ln_pre(x)

        # Apply Canon layer
        branch_out = branch_out + canon_fn(branch_out)

        # Apply branch function (attention or MLP)
        branch_out = branch_fn(branch_out, **kwargs)

        # Apply optional post-normalization
        if ln_post is not None:
            branch_out = ln_post(branch_out)

        # Apply optional residual weight
        if res_weight is not None:
            return res_weight * x + branch_out

        # Residual connection
        return x + branch_out

    def forward(self, x, **kwargs):
        # Attention branch (doesn't need kwargs)
        x = self._process_branch(
            x, self.ln_1, self.attn, self.canon_attn, self.ln_3, self.res_w1
        )

        # MLP branch - pass kwargs through
        x = self._process_branch(
            x, self.ln_2, self.mlp, self.canon_mlp, self.ln_4, self.res_w2, **kwargs
        )

        return x


#
# Core Model
#


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config
        self.soft_cap = 30.0 if config.use_soft_logit_capping else 0.0
        self.zero_init_proj_layers = config.zero_init_proj_layers

        _Block = Block
        if config.use_hyper_connections:
            _Block = HyperBlock
        elif "use_parallel_blocks" in config and config.use_parallel_blocks:
            _Block = ParallelBlock
        elif "use_canon_layer" in config and config.use_canon_layers:
            _Block = CanonBlock
        elif "use_per_layer_token_emb" in config and config.use_per_layer_token_emb:
            _Block = BlockWithTokenEmbedding

        # Create transformer blocks (LoomFormer or standard with weight sharing)
        self.loom_embed_write = None
        if getattr(config, "use_loom", False):
            from loom import LoomBlock, LoomEmbedWrite, resolve_loom_ffn_dims

            assert not config.enable_weight_sharing, "use_loom is incompatible with enable_weight_sharing"
            assert not config.use_hyper_connections, "use_loom is incompatible with use_hyper_connections"
            assert not getattr(config, "use_attn_res", False), "use_loom is incompatible with use_attn_res"
            assert not getattr(config, "use_unet_skips", False), "use_loom is incompatible with use_unet_skips"
            assert not getattr(config, "use_value_residual", False), "use_loom is incompatible with use_value_residual"
            assert getattr(config, "mbt_branches", 0) == 0, "use_loom is incompatible with mbt_branches"
            ffn_x_dim, ffn_m_dim, last_ffn_x_dim = resolve_loom_ffn_dims(config)
            blocks = []
            for d in range(config.n_layer):
                is_last = d == config.n_layer - 1
                ffn_x = get_mlp(config, d, ff_dim=last_ffn_x_dim if is_last else ffn_x_dim)
                ffn_m = None if is_last else get_mlp(config, d, ff_dim=ffn_m_dim)
                blocks.append(LoomBlock(config, d, get_norm(config), get_norm(config), ffn_x, ffn_m))
            self.loom_embed_write = LoomEmbedWrite(config)
        elif config.enable_weight_sharing:
            # Create unique blocks for each group
            unique_blocks = {}
            for group_id in set(config.weight_sharing_pattern):
                unique_blocks[group_id] = _Block(config, group_id)

            # Create the layer list with shared references
            blocks = []
            for layer_idx in range(config.n_layer):
                group_id = config.weight_sharing_pattern[layer_idx]
                blocks.append(unique_blocks[group_id])
        else:
            blocks = [_Block(config, d) for d in range(config.n_layer)]

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd)
                if not config.pos_encoding not in [None, "none"]
                else None,
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList(blocks),
                ln_f=get_norm(config),
            )
        )

        if config.n_predict == 1:
            self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        else:
            # Independent parameters for each head
            self.prediction_heads = nn.ModuleList(
                [MultiTokenPredictionHead(config, i) for i in range(config.n_predict)]
            )

        # Token Order Prediction head
        if config.use_top:
            self.top_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Future Summary Prediction (FSP) auxiliary head. Only built when
        # fsp_weight > 0.0, so fsp_weight == 0.0 adds no parameters.
        if config.fsp_weight > 0.0:
            self.fsp_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        if config.tie_embed_weights and config.n_predict == 1:
            self.transformer.wte.weight = (
                self.lm_head.weight
            )  # https://paperswithcode.com/method/weight-tying

        # optional per token bias
        if config.use_per_token_output_bias:
            self.output_bias_emb = nn.Embedding(config.vocab_size, config.n_embd)

        # Engram: N-gram hash memory lookup
        self.engram = None
        self.engram_variant = config.engram_variant if config.use_engram else None
        if config.use_engram:
            from engram import create_engram
            self.engram = create_engram(
                variant=config.engram_variant,
                hidden_size=config.n_embd,
                vocab_size=config.vocab_size,
                num_layers=config.n_layer,
                ngram=config.engram_ngram,
                vocab_mult=config.engram_vocab_mult,
                normalize_tokens=config.engram_normalize_tokens,
            )

        # U-net long skips (F87): one learnable scalar per encoder/decoder pair
        if getattr(config, "use_unet_skips", False):
            self.skip_weights = nn.Parameter(torch.full((config.n_layer // 2,), float(config.unet_skip_init)))

        # MUDDformer residual mix (arXiv:2502.12147): one learnable scalar per
        # layer, init 0 so muddformer_mix=True is a no-op at init.
        if getattr(config, "muddformer_mix", False):
            self.muddformer_mix_coef = nn.Parameter(torch.zeros(config.n_layer))

        # F107 Lattice of Latents: one LatticeLayer per Lattice layer.
        self.lattice = None
        if getattr(config, "lattice_enabled", False):
            self._init_lattice()

        # F108 Multi-Branch Transformer (arXiv:2611.19800 Eq. 4): per-branch
        # RMSNorm, concat, bias-free projection. Not named c_proj, so
        # zero_init_proj_layers does not zero it.
        _mbt_k = getattr(config, "mbt_branches", 0)
        assert _mbt_k in (0, 2), f"mbt_branches must be 0 or 2, got {_mbt_k}"
        if _mbt_k > 0:
            bad = [n for n, on in (
                ("use_hyper_connections", config.use_hyper_connections),
                ("lattice_enabled", getattr(config, "lattice_enabled", False)),
                ("muddformer_mix", getattr(config, "muddformer_mix", False)),
                ("attn_res_block_size > 0", getattr(config, "attn_res_block_size", 0) > 0),
                ("enable_weight_sharing", config.enable_weight_sharing),
            ) if on]
            assert not bad, f"mbt_branches > 0 is incompatible with: {bad}"
            _coda = config.n_layer - config.mbt_prelude - _mbt_k * config.mbt_branch_depth
            assert config.mbt_prelude >= 0 and config.mbt_branch_depth > 0 and _coda >= 0, (
                "mbt_prelude + mbt_branches * mbt_branch_depth must fit in n_layer"
            )
            # U-net pairs that touch branch blocks are dropped; the kept coda
            # pairs must read prelude outputs only (F108: 2->7, 1->8, 0->9).
            assert not getattr(config, "use_unet_skips", False) or (
                _coda <= config.mbt_prelude <= config.n_layer // 2
            ), "mbt with use_unet_skips needs coda <= mbt_prelude <= n_layer // 2"
            self.mbt_fuse_norms = nn.ModuleList(RMSNorm(config.n_embd, eps=1e-5) for _ in range(_mbt_k))
            self.mbt_fuse_proj = nn.Linear(_mbt_k * config.n_embd, config.n_embd, bias=False)

        # F109 latent feedback fusion W (LoRM FeedbackTransformer.fusion); N(0, 0.02) via _init_weights.
        if getattr(config, "latent_feedback", False):
            self.lf_fusion = nn.Linear(config.n_embd, config.n_embd, bias=False)

        # init all weights
        self.apply(self._init_weights)
        if self.lattice is not None:
            for mod in self.lattice.values():
                mod.reset_lattice_parameters()
        self._init_attn_res()
        self._init_value_residual()
        self._init_embed_value_residual()
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith("alpha_proj.weight"):
                # Affine-Scaled Attention (F81): zero-init (alpha=0.5) must
                # survive the global _init_weights pass, per arXiv:2602.23057.
                torch.nn.init.zeros_(p)
            elif pn.endswith("c_proj.weight"):
                if self.zero_init_proj_layers:
                    torch.nn.init.zeros_(p)
                else:
                    hyper_scale = math.sqrt(config.hyper_num_streams) if config.use_hyper_connections else 1.0
                    depth_init_scale = (
                        1.0
                        if getattr(config, "use_depth_mup", False)
                        else (1.0 / math.sqrt(2 * config.n_layer))
                    )
                    torch.nn.init.normal_(
                        p, mean=0.0, std=(0.02 * depth_init_scale) * hyper_scale
                    )
        # T45: Falcon gate init (zero weight, horizon bias) after the global init.
        for block in self.transformer.h:
            if hasattr(getattr(block, "attn", None), "reset_falcon_parameters"):
                block.attn.reset_falcon_parameters()
        if _mbt_k > 0:
            # Paper App. A.8: output-layer init 0.02/sqrt(2L), after the global init.
            torch.nn.init.normal_(self.mbt_fuse_proj.weight, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
        if self.loom_embed_write is not None:
            # F112: restore LoomFormer Appendix D.1 port/gate init after global _init_weights.
            self.loom_embed_write.reset_loom_parameters()
            for block in self.transformer.h:
                block.reset_loom_parameters()

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.

        When weight sharing is enabled, counts unique parameters only (shared parameters
        are counted once rather than multiple times).
        """
        if self.config.enable_weight_sharing:
            # Count unique parameters only when weight sharing is enabled
            unique_params = set()
            for p in self.parameters():
                unique_params.add(id(p))
            n_params = sum(p.numel() for p in self.parameters() if id(p) in unique_params)
        else:
            # Standard parameter counting when no weight sharing
            n_params = sum(p.numel() for p in self.parameters())

        if non_embedding and self.transformer.wpe is not None:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def get_weight_sharing_info(self):
        """
        Return detailed information about weight sharing in the model.
        Returns a dictionary with sharing statistics and patterns.
        """
        if not self.config.enable_weight_sharing:
            return {
                "enabled": False,
                "total_layers": self.config.n_layer,
                "unique_layers": self.config.n_layer,
                "sharing_pattern": None,
                "parameter_reduction": 0.0
            }

        unique_groups = len(set(self.config.weight_sharing_pattern))
        total_params_without_sharing = self.config.n_layer * sum(
            p.numel() for p in self.transformer.h[0].parameters()
        )
        total_params_with_sharing = unique_groups * sum(
            p.numel() for p in self.transformer.h[0].parameters()
        )
        parameter_reduction = 1.0 - (total_params_with_sharing / total_params_without_sharing)

        return {
            "enabled": True,
            "total_layers": self.config.n_layer,
            "unique_layers": unique_groups,
            "sharing_pattern": self.config.weight_sharing_pattern.copy(),
            "parameter_reduction": parameter_reduction,
            "layers_per_group": [
                self.config.weight_sharing_pattern.count(i) for i in range(unique_groups)
            ]
        }

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_attn_res(self):
        if getattr(self.config, "use_attn_res", False):
            self.attn_res_w = nn.Parameter(torch.zeros(self.config.n_layer + 1, self.config.n_embd))
            if getattr(self.config, "attn_res_split_qkv", False):
                self.attn_res_w_k = nn.Parameter(torch.zeros(self.config.n_layer, self.config.n_embd))
                self.attn_res_w_v = nn.Parameter(torch.zeros(self.config.n_layer, self.config.n_embd))

    def _attn_res_route(self, scores):
        # OASIS depth-Softmax1 (Luo et al., 2026; arXiv:2605.17887):
        # add an explicit zero-vector null branch to AttnResidual depth routing.
        # Gate-off is the original depth softmax exactly.
        if not getattr(self.config, "use_oasis_depth_softmax1", False):
            return scores.softmax(dim=0)
        m = scores.max(dim=0, keepdim=True).values
        weights = torch.exp(scores - m)
        null_weight = torch.exp(-m)
        return weights / (null_weight + weights.sum(dim=0, keepdim=True))

    def _attn_res_mix(self, _srcs, _w):
        # Multi-Head Attention Residuals (Luo, Cai, Hu 2026; arXiv:2607.27230):
        # split the depth-routing query into H groups of width D/H, each with
        # its own softmax over the depth (source) axis, then concat the H
        # routed slices back to width D. H=1 is byte-identical to the
        # original single-head attention-residual routing (Kimi/MoonshotAI).
        H = getattr(self.config, "attn_res_heads", 1)
        D = _w.size(-1)
        assert D % H == 0, (
            f"n_embd ({D}) must be divisible by attn_res_heads ({H})"
        )
        if H == 1:
            _scores = torch.stack(
                [(F.rms_norm(v, (v.size(-1),)) * _w).sum(-1) for v in _srcs], dim=0
            )  # (N, b, t)
            _alpha = self._attn_res_route(_scores)
            x = _srcs[0] * _alpha[0].unsqueeze(-1)
            for _i in range(1, len(_srcs)):
                x = x + _srcs[_i] * _alpha[_i].unsqueeze(-1)
            return x
        Dh = D // H
        _w_h = _w.view(H, Dh)  # reshape only, zero new parameters
        _V = torch.stack(_srcs, dim=0)  # (N, b, t, D)
        _N, _B, _T = _V.size(0), _V.size(1), _V.size(2)
        _Vh = _V.view(_N, _B, _T, H, Dh)  # per-head source slices
        _Vh_n = F.rms_norm(_Vh, (Dh,))  # RMSNorm within each head's slice
        _scores = torch.einsum("he,nbthe->nbth", _w_h, _Vh_n)  # (N, b, t, H)
        _alpha = self._attn_res_route(_scores)  # H independent softmaxes over depth
        _mixed = torch.einsum("nbth,nbthe->bthe", _alpha, _Vh)
        return _mixed.reshape(_B, _T, D)

    def _init_value_residual(self):
        # Value Residual Learning (arXiv:2410.17897), learnable-plus variant:
        # lambda1 = softmax(per-layer logits) * scale (scale init = n_layer),
        # lambda2 = per-layer learnable, init 0.5. V1 kept in autograd graph
        # (paper-faithful; repo's standalone ResFormer detaches it).
        if not getattr(self.config, "use_value_residual", False):
            return
        n = self.config.n_layer
        self.v_res_logits = nn.Parameter(torch.randn(n - 1) * 0.1)
        self.v_res_scale = nn.Parameter(torch.tensor(float(n)))
        self.v_res_lambda2 = nn.Parameter(torch.full((n - 1,), 0.5))
        self._v_res_holder = {"v1": None, "lam1": None, "lam2": None}
        for i, block in enumerate(self.transformer.h):
            block.attn.v_res_holder = self._v_res_holder
            block.attn.v_res_depth = i

    def _init_embed_value_residual(self):
        # F103 embedding value residual (Ripple-65B, ricursiveAI 2026,
        # modeling_ricursive.py): one scalar lam per layer, init 0, so V comes
        # from a 50/50 blend of embedding and hidden state at init.
        if not getattr(self.config, "use_embed_value_residual", False):
            return
        self._ev_res_holder = {}
        for block in self.transformer.h:
            if type(block.attn)._project_kv is not Attention._project_kv:
                raise ValueError("use_embed_value_residual needs the base Attention._project_kv")
            block.attn.ev_res_holder = self._ev_res_holder
            block.attn.ev_res_lambda = nn.Parameter(torch.zeros(1))

    def lattice_layer_ids(self):
        cfg = self.config
        if cfg.lattice_layers:
            return sorted(int(i) for i in cfg.lattice_layers)
        skip = max(1, round(cfg.n_layer / 6))  # paper E4/L16/D4 ratio
        return list(range(skip, cfg.n_layer - skip))

    def _init_lattice(self):
        from lattice import LatticeLayer, attach_lattice
        cfg = self.config
        if cfg.enable_weight_sharing:
            raise ValueError("lattice_enabled does not support weight sharing")
        self._lattice_holder = {}
        mods = {}
        for i in self.lattice_layer_ids():
            block = self.transformer.h[i]
            attn, mlp = block.attn, block.mlp
            if not isinstance(attn, Attention) or not isinstance(mlp, Primer_MLP):
                raise ValueError("lattice needs Attention-based attn and Primer_MLP")
            q_dim = attn.q_proj.out_features
            kv_dim = attn.kv_proj.out_features // 2
            if cfg.lattice_film_after_qknorm and not hasattr(attn, "q_norm"):
                raise ValueError("lattice_film_after_qknorm needs rmsnorm_before_qk")
            mod = LatticeLayer(
                cfg.n_embd, cfg.lattice_dr, q_dim, kv_dim, mlp.c_fc.size(0),
                inj=cfg.lattice_inj,
                film_after_qknorm=cfg.lattice_film_after_qknorm,
                vstream=cfg.lattice_vstream,
                scan_impl=getattr(cfg, "lattice_scan_impl", "hs"),
                film_impl=getattr(cfg, "lattice_film_impl", "fp32"),
            )
            mods[str(i)] = mod
            attach_lattice(attn, mlp, mod, self._lattice_holder, str(i))
            if cfg.use_hyper_connections:
                # Sec. 3.3: the update reads the mixed (A_m) attention input.
                object.__setattr__(block.attn_hyper, "_lattice_pre", (mod, self._lattice_holder, str(i)))
        self.lattice = nn.ModuleDict(mods)

    def create_kv_cache(self, batch_size, max_seq_len=None, device=None, dtype=None):
        """Allocate a pre-allocated KVCache sized for this model."""
        from kv_cache import KVCache

        return KVCache.from_model(
            self,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            device=device,
            dtype=dtype,
        )

    def _lattice_update(self, key, x, kv_cache=None, step_ctx=None):
        if kv_cache is None:
            self.lattice[key].step(self._lattice_holder, key, x)
        else:
            r_prev = kv_cache.lattice_states.get(key)
            r_last = self.lattice[key].step(
                self._lattice_holder,
                key,
                x,
                r_prev=r_prev,
                attention_mask=step_ctx.step_mask if step_ctx is not None else None,
                return_state=True,
            )
            kv_cache.lattice_states[key] = r_last

    def _mbt_forward(self, h, idx, x0=None, x0_ngram=None):
        # F108 MBT (arXiv:2611.19800 Sec. 2.1 Eq. 4; ref code mbt/decoder.py:91-109):
        # every branch starts from the same H and runs its own blocks in order
        # (physical indices kept). F = Linear(concat(RMSNorm_k(Z_k))) replaces
        # the stream: no branch residual. No AttnRes mix or U-net skip inside.
        cfg = self.config
        lo, d = cfg.mbt_prelude, cfg.mbt_branch_depth
        outs = []
        for b in range(cfg.mbt_branches):
            z = h
            for layer_idx in range(lo + b * d, lo + (b + 1) * d):
                if self.engram is not None:
                    if self.engram_variant == "ngram_lambda":
                        z = self.engram.mix_at_layer(z, x0, x0_ngram, layer_idx)
                    else:  # "simple" or "minimal"
                        z = z + self.engram(z, idx)
                z = self.transformer.h[layer_idx](z, token_ids=idx)
            outs.append(self.mbt_fuse_norms[b](z))
        return self.mbt_fuse_proj(torch.cat(outs, dim=-1))

    def forward(
        self,
        idx,
        targets=None,
        feedback=None,
        return_top=False,
        ref_loss=None,
        kv_cache=None,
        use_cache=False,
        attention_mask=None,
        kd_teacher_topk=None,
    ):
        device = idx.device
        b, t = idx.size()

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx)  # token embeddings of shape (b, t, n_embd)

        if use_cache and kv_cache is None:
            kv_cache = self.create_kv_cache(
                batch_size=b,
                max_seq_len=self.config.block_size,
                device=device,
                dtype=tok_emb.dtype,
            )

        step_ctx = None
        if kv_cache is not None:
            step_ctx = kv_cache.prepare_step(t, attention_mask=attention_mask)
            if self.transformer.wpe is not None:
                pos_emb = self.transformer.wpe(step_ctx.pos_q)
                x = self.transformer.drop(tok_emb + pos_emb)
            else:
                x = self.transformer.drop(tok_emb)
        else:
            assert t <= self.config.block_size, (
                f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
            )
            pos = torch.arange(0, t, dtype=torch.long, device=device)  # shape (t)
            if self.transformer.wpe is not None:
                pos_emb = self.transformer.wpe(
                    pos
                )  # position embeddings of shape (t, n_embd)
                x = self.transformer.drop(tok_emb + pos_emb)
            else:
                x = self.transformer.drop(tok_emb)
        if feedback is not None:
            # F109: e_t + W rms(top_{t-1}); position 0 keeps its embedding (LoRM mix()).
            fed = self.lf_fusion(F.rms_norm(feedback, (feedback.size(-1),), eps=1e-5))
            x = torch.cat([x[:, :1], x[:, 1:] + fed[:, :-1]], 1)

        # Engram: prepare masked ids and previous token window when caching
        engram_prev = None
        engram_ids = idx
        if kv_cache is not None and self.engram is not None:
            engram_prev = kv_cache.engram_window
            if step_ctx.step_mask is not None:
                engram_ids = torch.where(
                    step_ctx.step_mask,
                    idx,
                    torch.full_like(idx, kv_cache.engram_pad_id),
                )

        # Engram: compute n-gram embedding and store initial state for lambda mixing
        x0 = None
        x0_ngram = None
        if self.engram is not None and self.engram_variant == "ngram_lambda":
            x0 = x  # Initial token embedding (after dropout)
            x0_ngram = (
                self.engram.get_ngram_embedding(engram_ids, prev_tokens=engram_prev)
                if kv_cache is not None
                else self.engram.get_ngram_embedding(idx)
            )  # N-gram hash embedding

        if self.lattice is not None:
            # F107 inj: parameter-free RMS norm of the token embedding.
            self._lattice_holder["e"] = F.rms_norm(x, (x.size(-1),)) if self.config.lattice_inj else None
            self._lattice_holder["s"] = None  # F107b vstream: zero seed

        M_loom = self.loom_embed_write(x) if self.loom_embed_write is not None else None

        if self.config.use_hyper_connections:
            x = x.unsqueeze(2).expand(-1, -1, self.config.hyper_num_streams, -1).contiguous()

        _attn_res = getattr(self.config, "use_attn_res", False) and not self.config.use_hyper_connections
        _split_qkv = _attn_res and getattr(self.config, "attn_res_split_qkv", False)
        _split_qkv_triton = (
            _split_qkv
            and getattr(self.config, "attn_res_split_qkv_triton", False)
            and x.is_cuda
            and getattr(self.config, "attn_res_heads", 1) == 1
            and not getattr(self.config, "use_oasis_depth_softmax1", False)
        )
        _ar_bs = getattr(self.config, "attn_res_block_size", 0)
        if getattr(self.config, "use_embed_value_residual", False):
            self._ev_res_holder["e"] = F.rms_norm(x, (x.size(-1),))
        if getattr(self.config, "use_value_residual", False):
            self._v_res_holder["v1"] = None
            self._v_res_holder["lam1"] = F.softmax(self.v_res_logits, dim=0) * self.v_res_scale
            self._v_res_holder["lam2"] = self.v_res_lambda2
        if _attn_res:
            if _ar_bs > 0:
                _ar_blocks = []       # completed block sums
                _ar_partial = x       # current block partial (starts with embedding)
                _ar_vs = None
            else:
                _ar_vs = [x]  # v0 = embedding output
        # U-net long skips (F87)
        _unet_skips = [] if getattr(self.config, "use_unet_skips", False) else None
        _n_layers = len(self.transformer.h)
        _muddformer = getattr(self.config, "muddformer_mix", False)
        _muddformer_ref = None
        # F108 MBT: blocks [_mbt_lo, _mbt_hi) form the branch super-block.
        _mbt_k = getattr(self.config, "mbt_branches", 0)
        _mbt_lo = self.config.mbt_prelude if _mbt_k > 0 else -1
        _mbt_hi = (_mbt_lo + _mbt_k * self.config.mbt_branch_depth) if _mbt_k > 0 else -1
        for layer_idx, block in enumerate(self.transformer.h):
            if _mbt_lo <= layer_idx < _mbt_hi:
                if layer_idx == _mbt_lo:
                    if _attn_res:
                        # H = AttnRes mix row _mbt_lo over [emb, d0, ..., d_{lo-1}]
                        x = self._attn_res_mix(_ar_vs, self.attn_res_w[layer_idx])
                    x = self._mbt_forward(x, idx, x0, x0_ngram)
                    if _attn_res:
                        _ar_vs.append(x)  # the source is F itself, not F - H
                continue
            x_k = None
            x_v = None
            if _attn_res:
                _srcs = (_ar_blocks + [_ar_partial]) if _ar_bs > 0 else _ar_vs
                _w = self.attn_res_w[layer_idx]
                if _split_qkv_triton:
                    assert attn_res_mix_3way_triton is not None, "attn_res_triton not available"
                    x, x_k, x_v = attn_res_mix_3way_triton(
                        _srcs, _w, self.attn_res_w_k[layer_idx], self.attn_res_w_v[layer_idx]
                    )
                else:
                    x = self._attn_res_mix(_srcs, _w)
                    if _split_qkv:
                        x_k = self._attn_res_mix(_srcs, self.attn_res_w_k[layer_idx])
                        x_v = self._attn_res_mix(_srcs, self.attn_res_w_v[layer_idx])
            if _unet_skips is not None and layer_idx >= _n_layers // 2:
                _unet_delta = self.skip_weights[layer_idx - _n_layers // 2] * _unet_skips[_n_layers - 1 - layer_idx]
                x = x + _unet_delta
                if _split_qkv:
                    x_k = x_k + _unet_delta
                    x_v = x_v + _unet_delta
            # Apply engram based on variant
            if self.engram is not None:
                if self.config.use_hyper_connections:
                    x_reduced = x.sum(dim=2)
                    if self.engram_variant == "ngram_lambda":
                        x_reduced = self.engram.mix_at_layer(x_reduced, x0, x0_ngram, layer_idx)
                    else:  # "simple" or "minimal"
                        x_reduced = x_reduced + self.engram(x_reduced, idx)
                    x = x_reduced.unsqueeze(2).expand(-1, -1, self.config.hyper_num_streams, -1).contiguous()
                elif self.engram_variant == "ngram_lambda":
                    x = self.engram.mix_at_layer(x, x0, x0_ngram, layer_idx)
                    if _split_qkv:
                        x_k = self.engram.mix_at_layer(x_k, x0, x0_ngram, layer_idx)
                        x_v = self.engram.mix_at_layer(x_v, x0, x0_ngram, layer_idx)
                else:  # "simple" or "minimal"
                    _eng_delta = (
                        self.engram(x, engram_ids, prev_tokens=engram_prev)
                        if kv_cache is not None
                        else self.engram(x, idx)
                    )
                    x = x + _eng_delta
                    if _split_qkv:
                        x_k = x_k + _eng_delta
                        x_v = x_v + _eng_delta
            if (
                self.lattice is not None
                and not self.config.use_hyper_connections
                and str(layer_idx) in self.lattice
            ):
                # F107: horizontal update reads the block input h^{l-1}.
                self._lattice_update(str(layer_idx), x, kv_cache=kv_cache, step_ctx=step_ctx)
            if _attn_res:
                _h_in = x
                if kv_cache is not None:
                    if _split_qkv:
                        x = block(
                            x,
                            token_ids=idx,
                            x_k=x_k,
                            x_v=x_v,
                            kv_cache=kv_cache,
                            layer_idx=layer_idx,
                            step_ctx=step_ctx,
                        )
                    else:
                        x = block(
                            x,
                            token_ids=idx,
                            kv_cache=kv_cache,
                            layer_idx=layer_idx,
                            step_ctx=step_ctx,
                        )
                elif _split_qkv:
                    x = block(x, token_ids=idx, x_k=x_k, x_v=x_v)
                else:
                    x = block(x, token_ids=idx)
                if _ar_bs > 0:
                    _ar_partial = _ar_partial + (x - _h_in)
                    if (layer_idx + 1) % _ar_bs == 0:
                        _ar_blocks.append(_ar_partial)
                        _ar_partial = torch.zeros_like(_ar_partial)
                else:
                    _ar_vs.append(x - _h_in)
            elif M_loom is not None:
                x, M_loom = block(x, M_loom, token_ids=idx)
            elif kv_cache is not None:
                x = block(
                    x,
                    token_ids=idx,
                    kv_cache=kv_cache,
                    layer_idx=layer_idx,
                    step_ctx=step_ctx,
                )
            else:
                x = block(x, token_ids=idx)
            if _muddformer:
                if layer_idx == self.config.muddformer_ref_layer:
                    _muddformer_ref = x
                elif layer_idx > self.config.muddformer_ref_layer:
                    x = x + self.muddformer_mix_coef[layer_idx] * _muddformer_ref
            if _unet_skips is not None and layer_idx < _n_layers // 2:
                _unet_skips.append(x)

        if kv_cache is not None:
            kv_cache.update_engram_window(idx, step_mask=step_ctx.step_mask)
            kv_cache.advance(step_ctx)

        if _attn_res:
            _srcs = (_ar_blocks + [_ar_partial]) if _ar_bs > 0 else _ar_vs
            _w = self.attn_res_w[self.config.n_layer]
            x = self._attn_res_mix(_srcs, _w)

        if self.config.use_hyper_connections:
            x = x.sum(dim=2)
        if return_top:
            return x  # F109: top state before ln_f
        x = self.transformer.ln_f(x)

        # TODO: simplify this
        if targets is not None:
            # single token prediction head
            # if we are given some desired targets also calculate the loss
            if hasattr(self, "lm_head"):
                if self.config.use_per_token_output_bias:
                    x = x + self.output_bias_emb(idx)
                logits = self._apply_lm_head(x)
                logits = logits.float()
                if self.soft_cap > 0.0:
                    logits = soft_cap(logits, self.soft_cap)

                aux_losses = {}
                slm_keep_ratio = float(getattr(self.config, "slm_keep_ratio", 1.0))
                if self.training and ref_loss is not None and 0.0 < slm_keep_ratio < 1.0:
                    flat_logits = logits.view(-1, logits.size(-1))
                    flat_targets = targets.view(-1)
                    per_tok_loss = F.cross_entropy(
                        flat_logits, flat_targets, ignore_index=-1, reduction="none"
                    )
                    valid_mask = flat_targets.ne(-1)
                    flat_ref = ref_loss.reshape(-1).float()
                    excess = per_tok_loss.detach() - flat_ref
                    masked_excess = excess.masked_fill(~valid_mask, float("-inf"))

                    # Exact top-k excess-loss selection with zero .item() and zero graph breaks
                    valid_count = valid_mask.sum()
                    k = (valid_count.float() * slm_keep_ratio).long().clamp(min=1)
                    _, sorted_idx = torch.sort(masked_excess, descending=True)
                    ranks = torch.arange(masked_excess.numel(), device=masked_excess.device)
                    keep_sorted = ranks < k
                    slm_mask = torch.zeros_like(valid_mask)
                    slm_mask.scatter_(0, sorted_idx, keep_sorted)
                    slm_mask = slm_mask & valid_mask

                    slm_mask_f = slm_mask.to(per_tok_loss.dtype)
                    kept_denom = slm_mask_f.sum().clamp_min(1.0)
                    valid_denom = valid_mask.to(per_tok_loss.dtype).sum().clamp_min(1.0)
                    ntp_loss = (per_tok_loss * slm_mask_f).sum() / kept_denom
                    aux_losses["slm_keep_frac"] = (slm_mask_f.sum() / valid_denom).detach()
                    aux_losses["slm_excess_mean"] = (
                        (excess * slm_mask_f).sum() / kept_denom
                    ).detach()
                else:
                    ntp_loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
                    )

                # Initialize total loss with NTP loss
                total_loss = ntp_loss

                # Online token-level logit distillation (top-K + tail mass KL)
                kd_alpha = float(getattr(self.config, "kd_alpha", 0.0))
                if self.training and kd_teacher_topk is not None and kd_alpha > 0.0:
                    teacher_topk_idx, teacher_topk_logp = kd_teacher_topk
                    kd_t = float(getattr(self.config, "kd_temperature", 1.0))
                    kl_loss = compute_topk_kl_loss(
                        logits,
                        targets,
                        teacher_topk_idx,
                        teacher_topk_logp,
                        temperature=kd_t,
                    )
                    total_loss = (1.0 - kd_alpha) * ntp_loss + kd_alpha * (kd_t * kd_t) * kl_loss
                    aux_losses["ce_loss"] = ntp_loss
                    aux_losses["kl_loss"] = kl_loss

                # Add TOP loss if enabled
                top_loss = compute_top_loss(self, x, idx, targets)
                if top_loss is not None:
                    total_loss = total_loss + self.config.top_loss_weight * top_loss
                    aux_losses["top_loss"] = top_loss

                # Add FSP (Future Summary Prediction) loss if enabled.
                # Training-only: gated on self.training so val loss (computed
                # under model.eval()) stays plain NTP cross-entropy.
                if self.training:
                    fsp_loss = compute_fsp_loss(self, x, idx, targets)
                    if fsp_loss is not None:
                        total_loss = total_loss + self.config.fsp_weight * fsp_loss
                        aux_losses["fsp_loss"] = fsp_loss

                if self.training and self.config.z_loss_weight > 0.0:
                    z_loss = compute_z_loss(logits)
                    total_loss = total_loss + self.config.z_loss_weight * z_loss
                    aux_losses["z_loss"] = z_loss

                if self.training and kd_teacher_topk is not None and kd_alpha > 0.0:
                    aux_losses["total_loss"] = total_loss

                # Return loss dictionary only when auxiliary losses are active.
                # Keep all entries as detached tensors (no .item() inside forward)
                # so torch.compile has zero graph breaks and zero per-microbatch GPU syncs.
                if aux_losses:
                    loss_dict = {"ntp_loss": ntp_loss.detach()}
                    for k, v in aux_losses.items():
                        loss_dict[k] = v.detach()
                    if self.training:
                        loss_dict["logit_norm"] = logits.detach().float().pow(2).mean().sqrt()
                    loss_dict["total"] = total_loss
                    loss = loss_dict
                else:
                    loss = total_loss
            else:
                # multi-token prediction heads
                total_loss = 0
                loss_dict = {}
                logits = []
                for i, head in enumerate(self.prediction_heads):
                    if self.config.use_per_token_output_bias:
                        x = x + self.output_bias_emb(idx)
                    head_logits = head(x)  # (b, t, vocab_size)
                    logits.append(head_logits)

                    if targets is not None:
                        # Shift targets for each prediction head
                        shifted_targets = (
                            targets[:, i:] if i < targets.size(1) else None
                        )
                        if shifted_targets is not None:
                            head_logits = head_logits[
                                :, : shifted_targets.size(1), :
                            ].float()
                            if self.soft_cap > 0.0:
                                head_logits = soft_cap(head_logits, self.soft_cap)
                            loss = F.cross_entropy(
                                head_logits.reshape(-1, head_logits.size(-1)),
                                shifted_targets.reshape(-1),
                                ignore_index=-1,
                            )

                            if self.training and self.config.z_loss_weight > 0.0:
                                z_loss = compute_z_loss(head_logits)
                                loss += self.config.z_loss_weight * z_loss

                            total_loss += loss
                            loss_dict[f"head{i + 1}"] = loss.detach()

                # Average the losses across heads
                loss = total_loss / len(self.prediction_heads)
                loss = {"total": loss}
                loss.update(loss_dict)

        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self._apply_lm_head(
                x[:, [-1], :]
            )  # note: using list [-1] to preserve the time dim
            loss = None

        if use_cache:
            return logits, loss, kv_cache
        return logits, loss

    def _apply_lm_head(self, x: torch.Tensor) -> torch.Tensor:
        """Project final hidden states to vocab logits, optionally in FP32 with autocast disabled."""
        if getattr(self.config, "fp32_lm_head", False):
            dev_type = x.device.type
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                w = self.lm_head.weight.float()
                b = self.lm_head.bias.float() if self.lm_head.bias is not None else None
                return F.linear(x.float(), w, b)
        return self.lm_head(x)

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(
            self.transformer.wpe.weight[:block_size]
        )
        for block in self.transformer.h:
            if hasattr(block.attn, "bias"):
                block.attn.bias = block.attn.bias[:, :, :block_size, :block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}
        override_args = override_args or {}  # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == "dropout" for k in override_args)
        from transformers import GPT2LMHeadModel

        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            "gpt2": dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024),  # 350M params
            "gpt2-large": dict(n_layer=36, n_head=20, n_embd=1280),  # 774M params
            "gpt2-xl": dict(n_layer=48, n_head=25, n_embd=1600),  # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args["vocab_size"] = 50257  # always 50257 for GPT model checkpoints
        config_args["block_size"] = 1024  # always 1024 for GPT model checkpoints
        config_args["bias"] = True  # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if "dropout" in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args["dropout"] = override_args["dropout"]
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [
            k for k in sd_keys if not k.endswith(".attn.bias")
        ]  # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [
            k for k in sd_keys_hf if not k.endswith(".attn.masked_bias")
        ]  # ignore these, just a buffer
        sd_keys_hf = [
            k for k in sd_keys_hf if not k.endswith(".attn.bias")
        ]  # same, just the mask (buffer)
        transposed = [
            "attn.c_attn.weight",
            "attn.c_proj.weight",
            "mlp.c_fc.weight",
            "mlp.c_proj.weight",
        ]
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), (
            f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        )
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        if getattr(self.config, "use_depth_mup", False) and getattr(self.config, "depth_mup_scale_lr", True):
            depth_lr_scale = 1.0 / math.sqrt(self.config.n_layer)
            def _is_hidden(name: str) -> bool:
                return name.removeprefix("_orig_mod.").startswith("transformer.h.")
            hidden_decay_params = [
                p for n, p in param_dict.items()
                if p.dim() >= 2 and not getattr(p, "_no_weight_decay", False) and _is_hidden(n)
            ]
            other_decay_params = [
                p for n, p in param_dict.items()
                if p.dim() >= 2 and not getattr(p, "_no_weight_decay", False) and not _is_hidden(n)
            ]
            nodecay_params = [
                p for n, p in param_dict.items()
                if p.dim() < 2 or getattr(p, "_no_weight_decay", False)
            ]
            decay_params = hidden_decay_params + other_decay_params
            optim_groups = [
                {"params": other_decay_params, "weight_decay": weight_decay, "lr": learning_rate},
                {"params": hidden_decay_params, "weight_decay": weight_decay, "lr": learning_rate * depth_lr_scale},
                {"params": nodecay_params, "weight_decay": 0.0, "lr": learning_rate},
            ]
        else:
            decay_params = [
                p for n, p in param_dict.items()
                if p.dim() >= 2 and not getattr(p, "_no_weight_decay", False)
            ]
            nodecay_params = [
                p for n, p in param_dict.items()
                if p.dim() < 2 or getattr(p, "_no_weight_decay", False)
            ]
            optim_groups = [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": nodecay_params, "weight_decay": 0.0},
            ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(
            f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
        )
        print(
            f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters"
        )
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas, **extra_args
        )
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS"""
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
        flops_per_token = 6 * N + 12 * L * H * Q * T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0 / dt)  # per second
        flops_promised = 312e12  # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        top_p=None,
        eos_token_id=None,
        stop_token_ids=None,
        attention_mask=None,
        use_cache=True,
    ):
        """Generate up to `max_new_tokens` tokens conditioned on `idx` ([B, T]).

        Uses native KVCache (attention KV + Latent Lattice state + Engram rolling
        window) when `use_cache=True`. Supports greedy decoding (`temperature=0`),
        temperature scaling, top-k, top-p (nucleus) sampling, stop tokens, and
        left-padded batched prompts via `attention_mask`.
        """
        if max_new_tokens <= 0:
            return idx

        stop_ids: set[int] = set()
        if eos_token_id is not None:
            stop_ids.add(int(eos_token_id))
        if stop_token_ids is not None:
            for tid in stop_token_ids:
                stop_ids.add(int(tid))

        can_cache = (
            bool(use_cache)
            and not getattr(self.config, "use_hyper_connections", False)
            and not getattr(self.config, "use_loom", False)
            and getattr(self.config, "mbt_branches", 0) == 0
            and getattr(self.config, "pos_encoding", "rotary") != "relative"
        )

        def _sample_next(step_logits: torch.Tensor) -> torch.Tensor:
            if temperature is None or temperature <= 0.0:
                return step_logits.argmax(dim=-1, keepdim=True)
            scaled = step_logits / float(temperature)
            if top_k is not None:
                v, _ = torch.topk(scaled, min(int(top_k), scaled.size(-1)))
                scaled = scaled.masked_fill(scaled < v[:, [-1]], float("-inf"))
            if top_p is not None and 0.0 < float(top_p) < 1.0:
                sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_remove = cumulative_probs > float(top_p)
                sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
                sorted_remove[..., 0] = False
                remove_mask = torch.zeros_like(sorted_remove).scatter_(
                    -1, sorted_indices, sorted_remove
                )
                scaled = scaled.masked_fill(remove_mask, float("-inf"))
            probs = F.softmax(scaled, dim=-1)
            return torch.multinomial(probs, num_samples=1)

        B = idx.size(0)
        finished = (
            torch.zeros(B, dtype=torch.bool, device=idx.device) if stop_ids else None
        )
        pad_fill = int(eos_token_id) if eos_token_id is not None else (
            next(iter(stop_ids)) if stop_ids else 0
        )

        if can_cache:
            # Crop prompt from the left if prompt + max_new_tokens > block_size
            max_prompt = max(1, self.config.block_size - max_new_tokens)
            idx_prefill = idx[:, -max_prompt:] if idx.size(1) > max_prompt else idx
            mask_prefill = (
                attention_mask[:, -max_prompt:]
                if (attention_mask is not None and attention_mask.size(1) > max_prompt)
                else attention_mask
            )
            max_cache_len = min(
                self.config.block_size, idx_prefill.size(1) + max_new_tokens
            )
            kv_cache = self.create_kv_cache(
                batch_size=B,
                max_seq_len=max_cache_len,
                device=idx.device,
                dtype=self.transformer.wte.weight.dtype,
            )
            logits, _, kv_cache = self(
                idx_prefill,
                kv_cache=kv_cache,
                use_cache=True,
                attention_mask=mask_prefill,
            )
            for step in range(max_new_tokens):
                idx_next = _sample_next(logits[:, -1, :])
                if finished is not None:
                    idx_next = torch.where(
                        finished[:, None],
                        torch.full_like(idx_next, pad_fill),
                        idx_next,
                    )
                    for sid in stop_ids:
                        finished = finished | (idx_next.squeeze(-1) == sid)
                idx = torch.cat((idx, idx_next), dim=1)
                if finished is not None and bool(finished.all().item()):
                    break
                if step + 1 < max_new_tokens and kv_cache.seq_len < kv_cache.max_seq_len:
                    logits, _, kv_cache = self(
                        idx_next, kv_cache=kv_cache, use_cache=True
                    )
            return idx

        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = (
                idx
                if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size :]
            )
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            idx_next = _sample_next(logits[:, -1, :])
            if finished is not None:
                idx_next = torch.where(
                    finished[:, None],
                    torch.full_like(idx_next, pad_fill),
                    idx_next,
                )
                for sid in stop_ids:
                    finished = finished | (idx_next.squeeze(-1) == sid)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)
            if finished is not None and bool(finished.all().item()):
                break

        return idx
