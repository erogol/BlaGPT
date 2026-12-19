import importlib
import math
from typing import List

import torch


def _lattice_adamw_groups(model: torch.nn.Module) -> list:
    """F107b fix 2: AdamW groups for all Lattice params, or [] when off.

    Decay (lattice_wd) on weights, r_0 and the Lattice norm gains; no decay
    on biases (b_Delta = dt_bias, b_r) and a_log (paper App. A.4.1).
    """
    cfg = getattr(model, "config", None)
    if not getattr(cfg, "lattice_adamw", False) or getattr(model, "lattice", None) is None:
        return []
    decay, nodecay = [], []
    for name, p in model.lattice.named_parameters():
        if name.endswith(".bias") or name.endswith("a_log") or getattr(p, "_no_weight_decay", False):
            nodecay.append(p)
        else:
            decay.append(p)
    return [
        dict(params=decay, lr=cfg.lattice_lr, adamw_wd=cfg.lattice_wd, lattice=True),
        dict(params=nodecay, lr=cfg.lattice_lr, adamw_wd=0.0, lattice=True),
    ]


def _loom_adamw_groups(model: torch.nn.Module) -> list:
    """F112: AdamW groups for LoomFormer port/gate params, or [] when off.

    Decay (loom_wd) on 2D port/gate weights; no decay on biases, scales, or
    q_bar (LoomFormer paper App. D.1). Main projection matrices stay on Aurora.
    """
    cfg = getattr(model, "config", None)
    if not getattr(cfg, "use_loom", False) or not getattr(cfg, "loom_adamw", False):
        return []
    decay, nodecay = [], []
    seen = set()
    for name, p in model.named_parameters():
        if not getattr(p, "_loom_adamw", False) or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or name.endswith(".bias") or getattr(p, "_no_weight_decay", False):
            nodecay.append(p)
        else:
            decay.append(p)
    if not decay and not nodecay:
        return []
    groups = []
    if decay:
        groups.append(dict(params=decay, lr=cfg.loom_lr, adamw_wd=cfg.loom_wd, loom=True))
    if nodecay:
        groups.append(dict(params=nodecay, lr=cfg.loom_lr, adamw_wd=0.0, loom=True))
    return groups


def freeze_engram_table(model: torch.nn.Module) -> List[str]:
    """Freeze Engram hash embedding table(s) while keeping projection/gating weights trainable.

    Returns the list of parameter names frozen.
    """
    frozen: List[str] = []
    for name, p in model.named_parameters():
        if "engram" in name and ("embedding" in name or "ngram_embed" in name):
            p.requires_grad = False
            frozen.append(name)
    return frozen


def describe_update_paths(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    name_keys: tuple = ("wte", "embed", "lm_head"),
) -> List[str]:
    """Runtime probe: which update rule touched each embedding-like tensor.

    Call after the first optimizer.step(). The rule is read from the
    optimizer state that the step created: ``sgd_momentum_buffer`` (F102
    SGD-M group), ``momentum_buffer`` (Aurora), ``moment1`` (AdamW backup).
    """
    head = getattr(getattr(model, "lm_head", None), "weight", None)
    lines = []
    for name, p in model.named_parameters():
        if not any(key in name for key in name_keys):
            continue
        state = optimizer.state.get(p, {})
        if "sinkhorn_momentum_buffer" in state:
            path = "sinkhorn"
        elif "sgd_momentum_buffer" in state:
            path = "sgd_m"
        elif "momentum_buffer" in state:
            path = "aurora"
        elif "moment1" in state or "exp_avg" in state:
            path = "adamw"
        else:
            path = "none"
        group = next(
            (g for g in optimizer.param_groups if any(q is p for q in g["params"])),
            None,
        )
        lr_now = None if group is None else group["lr"]
        peak_lr = None if group is None else group.get("initial_lr")
        lines.append(
            f"[update_path_probe step=1] param={name} shape={tuple(p.shape)} "
            f"tied_lm_head={p is head} path={path} state_keys={sorted(state.keys())} "
            f"group_peak_lr={peak_lr} group_lr_now={lr_now}"
        )
    return lines


def get_optimizer(
    optimizer_name: str,
    optimizer_params: dict,
    lr: float,
    model: torch.nn.Module = None,
    parameters: List = None,
) -> torch.optim.Optimizer:
    """Find, initialize and return a Torch optimizer.

    Args:
        optimizer_name (str): Optimizer name.
        optimizer_params (dict): Optimizer parameters.
        lr (float): Initial learning rate.
        model (torch.nn.Module): Model to pass to the optimizer.

    Returns:
        torch.optim.Optimizer: Functional optimizer.
    """
    if model is not None:
        parameters = model.parameters()

    if optimizer_name.lower() == "radam":
        module = importlib.import_module("optimizers.radam")
        optimizer = getattr(module, "RAdam")
    elif optimizer_name.lower() == "palm_soap":
        try:
            from heavyball import PaLMForeachSOAP
        except ImportError:
            raise ImportError(
                "To use PaLMForeachSOAP, please install the heavyball package."
            )

        module = PaLMForeachSOAP
    elif optimizer_name.lower() == "ademamix":
        module = importlib.import_module("optimizers.ademamix")
        optimizer = getattr(module, "AdEMAMix")
    elif optimizer_name.lower() == "adopt":
        module = importlib.import_module("optimizers.adopt")
        optimizer = getattr(module, "ADOPT")
        return optimizer(parameters, lr=lr, **optimizer_params, decoupled=True)
    elif optimizer_name.lower() == "adamw_indep":
        module = importlib.import_module("optimizers.adamw_indep_weight_decay")
        optimizer = getattr(module, "AdamW")
    elif optimizer_name.lower() == "c_adamw":
        module = importlib.import_module("optimizers.c_adamw")
        optimizer = getattr(module, "AdamW")
    elif optimizer_name.lower() == "demo":
        module = importlib.import_module("optimizers.demo")
        optimizer = getattr(module, "DeMo")
    elif optimizer_name.lower() == "adam_mini":
        try:
            from adam_mini import Adam_mini
        except ImportError:
            raise ImportError("To use Adam_mini, please install the adam-mini package.")

        optimizer = Adam_mini(
            named_parameters=model.named_parameters(), lr=lr, **optimizer_params
        )
        optimizer.wqk_names.add("kv_proj")
        optimizer.attn_proj_names.add("c_proj")

        return optimizer
    elif optimizer_name.lower() == "mars":
        module = importlib.import_module("optimizers.mars")
        optimizer = getattr(module, "MARS")
    elif optimizer_name.lower() == "muon":
        module = importlib.import_module("optimizers.muon")
        optimizer = getattr(module, "Muon")
        muon_params = [
            p
            for name, p in model.named_parameters()
            if p.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name
        ]
        adamw_params = [
            p
            for name, p in model.named_parameters()
            if p.ndim < 2 or "embed_tokens" in name or "lm_head"  in name

        ]
        # Extract CWD flag if present
        use_cwd = optimizer_params.pop('use_cautious_weight_decay', False)

        return optimizer(
            lr=lr,
            muon_params=muon_params,
            adamw_params=adamw_params,
            use_cautious_weight_decay=use_cwd,
            **optimizer_params
        )
    elif optimizer_name.lower() == "adamuon":
        module = importlib.import_module("optimizers.adamuon")
        optimizer = getattr(module, "AdaMuon")
        hidden_weights = [p for p in model.parameters() if p.ndim >= 2]
        hidden_gains_biases = [p for p in model.parameters() if p.ndim < 2]
        non_hidden_params = [
            p
            for name, p in model.named_parameters()
            if  "embed_tokens" in name and "lm_head"  in name
        ]

        param_groups = [
            dict(params=hidden_weights, lr=0.02, weight_decay=0.01, use_muon=True),
            dict(
                params=hidden_gains_biases + non_hidden_params,
                lr=3e-4,
                betas=(0.9, 0.95),
                weight_decay=0.01,
                use_muon=False,
            ),
        ]

        return optimizer(param_groups, lr=lr, **optimizer_params)
    elif optimizer_name.lower() == "normuon":
        module = importlib.import_module("optimizers.normuon")
        optimizer = getattr(module, "HybridNorMuon")
        normuon_params = [
            p
            for name, p in model.named_parameters()
            if p.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name
        ]
        adamw_params = [
            p
            for name, p in model.named_parameters()
            if p.ndim < 2 or "embed_tokens" in name or "lm_head" in name
        ]
        return optimizer(
            lr=lr,
            normuon_params=normuon_params,
            adamw_params=adamw_params,
            **optimizer_params
        )

    elif optimizer_name.lower() == "aurora":
        module = importlib.import_module("optimizers.aurora")
        optimizer = getattr(module, "Aurora")
        # F102 (arXiv 2610.38277): optional SGD-M routing for the tied
        # embedding / LM head tensor. Default off = bit-identical Aurora.
        # Copy first: the pops below must not strip the flags from the
        # caller's args.optimizer_args (checkpoints store that dict).
        optimizer_params = dict(optimizer_params)
        lm_head_sgd_m = optimizer_params.pop("lm_head_sgd_m", False)
        lm_head_sgd_lr = optimizer_params.pop("lm_head_sgd_lr", 0.01)
        headwise_qk_aurora = optimizer_params.pop("headwise_qk_aurora", False)
        sinkhorn_emb = optimizer_params.pop("sinkhorn_emb", False)
        sinkhorn_lr = optimizer_params.pop("sinkhorn_lr", None)
        sinkhorn_gamma = optimizer_params.pop("sinkhorn_gamma", 0.18)
        sinkhorn_beta = optimizer_params.pop("sinkhorn_beta", 0.95)
        sinkhorn_k = optimizer_params.pop("sinkhorn_k", 11)
        sinkhorn_tau = optimizer_params.pop("sinkhorn_tau", 1e-3)
        sinkhorn_eps = optimizer_params.pop("sinkhorn_eps", 1e-20)
        adamw_emb = optimizer_params.pop("adamw_emb", False)
        aurora_params = [
            p
            for name, p in model.named_parameters()
            if p.ndim >= 2 and "embed_tokens" not in name and "lm_head" not in name
        ]
        adamw_params = [
            p
            for name, p in model.named_parameters()
            if p.ndim < 2 or "embed_tokens" in name or "lm_head" in name
        ]
        sgd_m_params = []
        sinkhorn_params = []
        # The tied tensor is the lm_head weight object. With weight tying the
        # input embedding (e.g. transformer.wte.weight) shares this object, so
        # named_parameters() yields it once under the embedding's name.
        head_tensor = getattr(getattr(model, "lm_head", None), "weight", None)
        wte_tensor = getattr(getattr(getattr(model, "transformer", None), "wte", None), "weight", None)
        if sinkhorn_emb:
            emb_list = []
            seen_ids = set()
            for t in (wte_tensor, head_tensor):
                if t is not None and id(t) not in seen_ids:
                    seen_ids.add(id(t))
                    emb_list.append(t)
            if not emb_list:
                raise ValueError("sinkhorn_emb=True requires wte or lm_head weight")
            sinkhorn_params = emb_list
            aurora_params = [p for p in aurora_params if id(p) not in seen_ids]
            adamw_params = [p for p in adamw_params if id(p) not in seen_ids]
        elif adamw_emb:
            seen_ids = {id(t) for t in (wte_tensor, head_tensor) if t is not None}
            aurora_params = [p for p in aurora_params if id(p) not in seen_ids]
            existing_adamw = {id(p) for p in adamw_params}
            for t in (wte_tensor, head_tensor):
                if t is not None and id(t) not in existing_adamw:
                    adamw_params.append(t)
                    existing_adamw.add(id(t))
        elif lm_head_sgd_m:
            if head_tensor is None:
                raise ValueError(
                    "lm_head_sgd_m=True requires model.lm_head.weight (the tied head tensor)"
                )
            sgd_m_params = [head_tensor]
            aurora_params = [p for p in aurora_params if p is not head_tensor]
            adamw_params = [p for p in adamw_params if p is not head_tensor]
        # Routing probe (always on, before step 1): report which update rule
        # holds the tied embedding / LM head tensor. Lands in run.log.
        if head_tensor is not None:
            for name, p in model.named_parameters():
                if p is not head_tensor:
                    continue
                if any(p is q for q in sinkhorn_params):
                    eff_lr = lr if sinkhorn_lr is None else sinkhorn_lr
                    rule = (
                        f"sinkhorn(lr={eff_lr}, gamma={sinkhorn_gamma}, beta={sinkhorn_beta}, "
                        f"K={sinkhorn_k}, tau={sinkhorn_tau}, eps={sinkhorn_eps}, wd=0.0)"
                    )
                elif any(p is q for q in sgd_m_params):
                    rule = f"sgd_m(lr={lm_head_sgd_lr}, momentum=0.99)"
                elif any(p is q for q in aurora_params):
                    rule = "aurora"
                else:
                    rule = "adamw"
                print(
                    f"[lm_head_probe] tied lm_head/embedding tensor param_name={name} "
                    f"shape={tuple(head_tensor.shape)} update_rule={rule}"
                )
                break
        # F107b fix 2: Lattice params leave Aurora and the shared AdamW
        # backup and get their own AdamW groups (paper App. A.4.1).
        extra_adamw_groups = _lattice_adamw_groups(model) + _loom_adamw_groups(model)
        if extra_adamw_groups:
            ids = {id(p) for g in extra_adamw_groups for p in g["params"]}
            aurora_params = [p for p in aurora_params if id(p) not in ids]
            adamw_params = [p for p in adamw_params if id(p) not in ids]
        # F113: Depth-uP (Yang et al., 2023, arXiv:2310.02244) scales hidden
        # 2D matrix learning rates by 1 / sqrt(n_layer); embeddings, lm_head,
        # 1D params, and routing params (attn_res, engram, lattice) keep O(1) LR.
        cfg = getattr(model, "config", None)
        use_depth_mup = bool(getattr(cfg, "use_depth_mup", False))
        scale_lr = bool(getattr(cfg, "depth_mup_scale_lr", True))
        hidden_aurora_params = []
        depth_lr_scale = 1.0
        if use_depth_mup:
            if scale_lr:
                depth_lr_scale = 1.0 / math.sqrt(cfg.n_layer)
                hidden_ids = {
                    id(p)
                    for name, p in model.named_parameters()
                    if name.removeprefix("_orig_mod.").startswith("transformer.h.") and p.ndim >= 2
                }
                hidden_aurora_params = [p for p in aurora_params if id(p) in hidden_ids]
                aurora_params = [p for p in aurora_params if id(p) not in hidden_ids]
            print(
                f"[depth_mup] n_layer={cfg.n_layer} alpha={cfg.depth_mup_alpha} "
                f"branch_scale={cfg.depth_mup_alpha / math.sqrt(cfg.n_layer):.6f} "
                f"scale_lr={scale_lr} base_lr={lr} hidden_lr={lr * depth_lr_scale:.6f} "
                f"hidden_2d={len(hidden_aurora_params)} non_hidden_2d={len(aurora_params)} "
                f"adamw={len(adamw_params)}"
            )
        opt = optimizer(
            lr=lr,
            aurora_params=aurora_params,
            adamw_params=adamw_params,
            sgd_m_params=sgd_m_params,
            sgd_m_lr=lm_head_sgd_lr,
            sinkhorn_params=sinkhorn_params,
            sinkhorn_lr=sinkhorn_lr,
            sinkhorn_gamma=sinkhorn_gamma,
            sinkhorn_beta=sinkhorn_beta,
            sinkhorn_k=sinkhorn_k,
            sinkhorn_tau=sinkhorn_tau,
            sinkhorn_eps=sinkhorn_eps,
            **optimizer_params
        )
        if hidden_aurora_params:
            opt.add_param_group(
                dict(params=hidden_aurora_params, lr=lr * depth_lr_scale, depth_mup_hidden=True)
            )
            for p in hidden_aurora_params:
                opt.state[p]["use_aurora"] = True
        for g in extra_adamw_groups:
            opt.add_param_group(g)  # missing keys come from Aurora defaults
            for p in g["params"]:
                opt.state[p]["use_aurora"] = False
        if headwise_qk_aurora:
            n_q, n_kv = 0, 0
            n_head = int(cfg.n_head)
            n_kv_head = int(getattr(cfg, "n_kv_head", n_head))
            head_dim = int(cfg.n_embd) // n_head
            for name, p in model.named_parameters():
                clean = name.removeprefix("_orig_mod.")
                if clean.endswith(".attn.q_proj.weight") and opt.state[p].get("use_aurora", False):
                    opt._headwise_meta[p] = ("q", n_head, head_dim)
                    n_q += 1
                elif clean.endswith(".attn.kv_proj.weight") and opt.state[p].get("use_aurora", False):
                    opt._headwise_meta[p] = ("kv", n_kv_head, head_dim)
                    n_kv += 1
            assert n_q == int(cfg.n_layer) and n_kv == int(cfg.n_layer), (
                f"headwise_qk_aurora expected {cfg.n_layer} q_proj & kv_proj, got q={n_q} kv={n_kv}"
            )
            print(
                f"[headwise_qk_aurora] tagged q_proj={n_q} (H={n_head}, D={head_dim}) "
                f"kv_proj={n_kv} (H_kv={n_kv_head}, D={head_dim})"
            )
        # PRETRAINING.md §2.7: log effective optimizer hyperparameters at start.
        print(
            f"[optimizer_effective_hps] name=Aurora lr={lr} "
            f"wd={opt.param_groups[0]['weight_decay']} mu={opt.param_groups[0]['mu']} "
            f"nesterov={opt.param_groups[0]['nesterov']} "
            f"pp_iterations={opt.param_groups[0]['pp_iterations']} "
            f"pp_beta={opt.param_groups[0]['pp_beta']} "
            f"headwise_qk_aurora={headwise_qk_aurora} sinkhorn_emb={sinkhorn_emb} "
            f"n_groups={len(opt.param_groups)}"
        )
        return opt
    elif optimizer_name.lower() == "adamw":
        valid_keys = {
            "betas",
            "eps",
            "weight_decay",
            "amsgrad",
            "fused",
            "foreach",
            "capturable",
            "differentiable",
        }
        adamw_kwargs = {k: v for k, v in (optimizer_params or {}).items() if k in valid_keys}
        if "betas" in adamw_kwargs and isinstance(adamw_kwargs["betas"], list):
            adamw_kwargs["betas"] = tuple(adamw_kwargs["betas"])
        wd = float(adamw_kwargs.pop("weight_decay", 0.01))
        if model is not None:
            decay_params = []
            nodecay_params = []
            seen = set()
            for name, p in model.named_parameters():
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                if (
                    p.ndim < 2
                    or name.endswith(".bias")
                    or "embed" in name
                    or "wte" in name
                    or "lm_head" in name
                    or "engram" in name
                    or "norm" in name
                    or getattr(p, "_no_weight_decay", False)
                ):
                    nodecay_params.append(p)
                else:
                    decay_params.append(p)
            param_groups = []
            if decay_params:
                param_groups.append({"params": decay_params, "weight_decay": wd})
            if nodecay_params:
                param_groups.append({"params": nodecay_params, "weight_decay": 0.0})
            return torch.optim.AdamW(param_groups, lr=lr, **adamw_kwargs)
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=wd, **adamw_kwargs)
    elif optimizer_name.lower() == "biclip":
        from optimizers.bliclip import BiClipSGD_Full
        return BiClipSGD_Full(parameters, lr=lr, **optimizer_params)
    else:
        optimizer = getattr(torch.optim, optimizer_name)
    return optimizer(parameters, lr=lr, **optimizer_params)
