import torch


def get_model_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model.layers
    raise AttributeError("Could not locate decoder layers on model.")


def install_ccs_hooks(model):
    layers = get_model_layers(model)
    for layer in layers:
        if getattr(layer, "_ccs_installed", False):
            continue
        layer._ccs_cfg = None
        orig_forward = layer.forward

        def make_forward(_layer, _orig):
            def wrapped(*args, **kwargs):
                outputs = _orig(*args, **kwargs)
                cfg = _layer._ccs_cfg
                if cfg is None:
                    return outputs

                is_tuple = isinstance(outputs, (tuple, list))
                hidden = outputs[0] if is_tuple else outputs
                v_hat = cfg["vec"]  # unit vector [d_model]
                alpha = cfg["alpha"]

                if cfg["relative_norm"]:
                    # Eq. (7) of Xenos et al. (2026): h' = h + α * ||h||_2 * v_hat
                    h_norm = hidden.float().norm(dim=-1, keepdim=True).to(hidden.dtype)
                    delta = alpha * h_norm * v_hat
                else:
                    delta = alpha * v_hat

                hidden = hidden + delta
                return type(outputs)([hidden, *outputs[1:]]) if is_tuple else hidden

            return wrapped

        layer.forward = make_forward(layer, orig_forward)
        layer._ccs_installed = True


def set_ccs_steering(directions, layer_start, layer_end, alpha, relative_norm, model):
    layers = get_model_layers(model)
    if directions is None:
        for layer in layers:
            layer._ccs_cfg = None
        return
    for idx in range(layer_start, layer_end):
        p = next(layers[idx].parameters())
        vec = directions[idx].to(device=p.device, dtype=p.dtype)
        layers[idx]._ccs_cfg = {
            "vec": vec,
            "alpha": float(alpha),
            "relative_norm": bool(relative_norm),
        }