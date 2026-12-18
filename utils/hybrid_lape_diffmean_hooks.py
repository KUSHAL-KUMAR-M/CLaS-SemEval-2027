import torch
import torch.nn.functional as F


def get_model_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.layers
    raise AttributeError("Could not locate decoder layers on model.")


def _slice_for_tp(indices, full_width, local_width):
    """Slice global neuron indices to the current vLLM tensor-parallel rank."""
    if indices is None or len(indices) == 0:
        return None
    if local_width == full_width:
        return indices
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    rank = get_tensor_model_parallel_rank()
    world = get_tensor_model_parallel_world_size()
    assert full_width % world == 0, f"full_width={full_width} not divisible by tp={world}"
    offset = rank * local_width
    mask = (indices >= offset) & (indices < offset + local_width)
    sliced = indices[mask] - offset
    return sliced if sliced.numel() > 0 else None


def install_hybrid_hooks(model):
    """
    Wrap each decoder layer's `mlp.forward` (to measure LAPE gate activations
    on `F.silu(gate)` BEFORE multiplying by `up`, matching lape_activation.py)
    and `layer.forward` (to add the masked/gated DiffMean residual vector).
    """
    layers = get_model_layers(model)
    for layer in layers:
        if getattr(layer, "_hybrid_installed", False):
            continue

        layer._hybrid_cfg = None
        layer._hybrid_last_gate = None
        layer._hybrid_gate_log = []

        orig_mlp_forward = layer.mlp.forward
        orig_layer_forward = layer.forward

        def make_mlp_forward(_layer, _orig_mlp):
            def wrapped_mlp_forward(x, *args, **kwargs):
                cfg = _layer._hybrid_cfg
                if cfg is None or cfg["mode"] not in ("gated", "hybrid"):
                    return _orig_mlp(x, *args, **kwargs)

                # vLLM fused gate_up_proj MLP
                if hasattr(_layer.mlp, "gate_up_proj"):
                    gate_up = _layer.mlp.gate_up_proj(x)[0]
                    gate, up = gate_up.chunk(2, dim=-1)
                    activated = F.silu(gate)
                    out = _layer.mlp.down_proj(activated * up)[0]
                else:
                    # Standard Hugging Face Llama / Aya MLP
                    gate = _layer.mlp.act_fn(_layer.mlp.gate_proj(x))
                    up = _layer.mlp.up_proj(x)
                    activated = gate
                    out = _layer.mlp.down_proj(gate * up)

                # Observe firing probability on the last token of the current pass
                z = activated[:, -1, :].detach().float() if activated.ndim == 3 else activated[-1:, :].detach().float()
                tgt_idx = cfg["tgt_idx"]
                src_idx = cfg["src_idx"]
                thr = cfg["act_threshold"]

                p_tgt = (z[:, tgt_idx] > thr).float().mean(dim=-1) if tgt_idx is not None else torch.zeros(z.shape[0], device=z.device)
                if src_idx is not None:
                    p_src = (z[:, src_idx] > thr).float().mean(dim=-1)
                    signal = p_src - p_tgt + cfg["gate_bias"]
                else:
                    signal = (0.5 - p_tgt) + cfg["gate_bias"]

                g = torch.sigmoid(cfg["gate_temp"] * signal)
                g = torch.clamp(g, min=cfg["gate_min"], max=1.0)
                _layer._hybrid_last_gate = g
                _layer._hybrid_gate_log.append(float(g.mean().item()))
                return out

            return wrapped_mlp_forward

        def make_layer_forward(_layer, _orig_layer):
            def wrapped_layer_forward(*args, **kwargs):
                cfg = _layer._hybrid_cfg
                _layer._hybrid_last_gate = None
                outputs = _orig_layer(*args, **kwargs)

                if cfg is None:
                    return outputs

                is_tuple = isinstance(outputs, (tuple, list))
                hidden = outputs[0] if is_tuple else outputs
                vec = cfg["vec"]

                if cfg["mode"] in ("gated", "hybrid") and _layer._hybrid_last_gate is not None:
                    g = _layer._hybrid_last_gate.to(device=hidden.device, dtype=hidden.dtype)
                    if hidden.ndim == 3:
                        scale = (cfg["alpha"] * g).view(-1, 1, 1)
                        delta = vec.view(1, 1, -1) * scale
                    else:
                        scale = (cfg["alpha"] * g).view(-1, 1)
                        delta = vec.view(1, -1) * scale
                else:
                    delta = vec * cfg["alpha"]

                if cfg["apply_to"] == "all_tokens" or hidden.ndim == 2:
                    hidden = hidden + delta
                else:
                    hidden = hidden.clone()
                    hidden[:, -1:, :] = hidden[:, -1:, :] + delta

                if is_tuple:
                    return type(outputs)([hidden, *outputs[1:]])
                return hidden

            return wrapped_layer_forward

        layer.mlp.forward = make_mlp_forward(layer, orig_mlp_forward)
        layer.forward = make_layer_forward(layer, orig_layer_forward)
        layer._hybrid_installed = True


def set_hybrid_steering(
    directions,
    tgt_masks,
    src_masks,
    full_width,
    layer_start,
    layer_end,
    mode,
    alpha,
    gate_temp,
    gate_bias,
    gate_min,
    act_threshold,
    apply_to,
    model,
):
    """Enable, update, or disable (directions=None) hybrid steering on layers [layer_start, layer_end)."""
    layers = get_model_layers(model)
    if directions is None:
        for layer in layers:
            layer._hybrid_cfg = None
            layer._hybrid_last_gate = None
            layer._hybrid_gate_log = []
        return

    for idx in range(layer_start, layer_end):
        layer = layers[idx]
        p = next(layer.parameters())
        vec = directions[idx].to(device=p.device, dtype=p.dtype)

        if hasattr(layer.mlp, "gate_up_proj"):
            local_width = layer.mlp.gate_up_proj.weight.shape[0] // 2
        else:
            local_width = layer.mlp.gate_proj.weight.shape[0]

        tgt_idx = tgt_masks[idx] if tgt_masks is not None else None
        src_idx = src_masks[idx] if src_masks is not None else None

        if tgt_idx is not None and len(tgt_idx) > 0:
            tgt_idx = _slice_for_tp(tgt_idx.to(device=p.device, dtype=torch.long), full_width, local_width)
        else:
            tgt_idx = None

        if src_idx is not None and len(src_idx) > 0:
            src_idx = _slice_for_tp(src_idx.to(device=p.device, dtype=torch.long), full_width, local_width)
        else:
            src_idx = None

        layer._hybrid_gate_log = []
        layer._hybrid_cfg = {
            "vec": vec,
            "tgt_idx": tgt_idx,
            "src_idx": src_idx,
            "mode": mode,
            "alpha": float(alpha),
            "gate_temp": float(gate_temp),
            "gate_bias": float(gate_bias),
            "gate_min": float(gate_min),
            "act_threshold": float(act_threshold),
            "apply_to": apply_to,
        }


def get_hybrid_gate_stats(layer_start, layer_end, model):
    """Return mean gate value per steered layer and clear logs."""
    layers = get_model_layers(model)
    stats = {}
    for idx in range(layer_start, layer_end):
        log = layers[idx]._hybrid_gate_log
        stats[idx] = float(sum(log) / len(log)) if log else None
        layers[idx]._hybrid_gate_log = []
    return stats