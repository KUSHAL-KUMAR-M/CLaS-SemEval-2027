import argparse
import json
import os
from functools import partial
from pathlib import Path

# apply_model() sends Python functions to vLLM workers, which requires this flag
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.hybrid_lape_diffmean_hooks import (
    get_hybrid_gate_stats,
    get_model_layers,
    install_hybrid_hooks,
    set_hybrid_steering,
)
from utils.utils import get_test_questions


def load_mean_vectors(steering_dir: str, lang: str) -> torch.Tensor:
    path = Path(steering_dir) / f"mean.{lang}.pt"
    data = torch.load(path, map_location="cpu", weights_only=False)
    return data["steering_vectors"].float()  # [num_layers, hidden_size]


def load_lape_bundle(mask_path: str):
    masks = torch.load(mask_path, map_location="cpu", weights_only=True)
    meta_path = Path(f"{mask_path}.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return masks, meta


def project_onto_lape_subspace(
    diffmean_vec: torch.Tensor,
    down_proj_weight: torch.Tensor,
    neuron_indices: torch.Tensor,
    max_rank: int = 128,
    preserve_norm: bool = True,
) -> torch.Tensor:
    """Project unit DiffMean vector onto top-r residual subspace written by LAPE target neurons."""
    if neuron_indices is None or neuron_indices.numel() == 0:
        return diffmean_vec

    idx = neuron_indices.to(device=down_proj_weight.device, dtype=torch.long)
    U = down_proj_weight[:, idx].detach().float()  # [d_model, k]
    v = diffmean_vec.to(device=U.device, dtype=torch.float32)

    r = min(max_rank, U.shape[0] - 1, U.shape[1])
    if r <= 0:
        return diffmean_vec

    Q, _, _ = torch.linalg.svd(U, full_matrices=False)
    Q = Q[:, :r]
    v_proj = Q @ (Q.T @ v)
    print(f"proj_norm={v_proj.norm().item():.4f} cos={F.cosine_similarity(v.unsqueeze(0), v_proj.unsqueeze(0)).item():.4f}")
    if preserve_norm and v_proj.norm() > 1e-8:
        v_proj = v_proj * (v.norm() / v_proj.norm())
    return v_proj.cpu()


def apply_subspace_mask(
    directions: torch.Tensor,
    tgt_masks,
    model_or_name: str,
    layer_start: int,
    layer_end: int,
    max_rank: int,
    preserve_norm: bool,
    loaded_model=None,
) -> torch.Tensor:
    """Compute SVD subspace projection using `mlp.down_proj.weight` for layers [layer_start, layer_end)."""
    out = directions.clone()
    if loaded_model is not None:
        layers = get_model_layers(loaded_model)
        for idx in range(layer_start, layer_end):
            out[idx] = project_onto_lape_subspace(
                out[idx],
                layers[idx].mlp.down_proj.weight,
                tgt_masks[idx],
                max_rank=max_rank,
                preserve_norm=preserve_norm,
            )
        return out

    # vLLM path: load CPU weights once to read full down_proj matrices
    temp_model = AutoModelForCausalLM.from_pretrained(
        model_or_name, torch_dtype=torch.float16, device_map="cpu"
    )
    layers = get_model_layers(temp_model)
    for idx in range(layer_start, layer_end):
        out[idx] = project_onto_lape_subspace(
            out[idx],
            layers[idx].mlp.down_proj.weight,
            tgt_masks[idx],
            max_rank=max_rank,
            preserve_norm=preserve_norm,
        )
    del temp_model
    return out


def build_pairs(args):
    if args.pairs:
        return [tuple(p.split(":")) for p in args.pairs]
    if args.track:
        from clas import languages as L
        return [tuple(p) for p in L.pairs(args.track, args.t3_target)]
    return [(args.source_lang, args.target_lang)]


def parse_args():
    ap = argparse.ArgumentParser(description="Hybrid LAPE-Gated Residual DiffMean Steering")
    ap.add_argument("-m", "--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--backend", type=str, default="hf", choices=["hf", "vllm"])
    ap.add_argument("--mode", type=str, default="hybrid", choices=["diffmean", "masked", "gated", "hybrid"])
    ap.add_argument("--steering_dir", type=str, default="steering/data_llama")
    ap.add_argument("--activation_mask", type=str, default="steering/activation_mask/llama.lape5.pt")
    ap.add_argument("--track", type=str, default=None, choices=["t1", "t2", "t3"],
                    help="Run all official language pairs of this track")
    ap.add_argument("--t3_target", type=str, default="ja", help="Target language for track t3")
    ap.add_argument("--output", type=str, default="steering_results_hybrid")
    ap.add_argument("--source_lang", type=str, default="en")
    ap.add_argument("--target_lang", type=str, default="sw")
    ap.add_argument("--pairs", nargs="+", default=None, help="e.g. en:sw en:mt")
    ap.add_argument("--steering_strength", type=float, default=5.0)
    ap.add_argument("--layer_start", type=int, default=20)
    ap.add_argument("--layer_end", type=int, default=21, help="Exclusive")
    ap.add_argument("--k_questions", type=int, default=70)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_subspace_rank", type=int, default=128)
    ap.add_argument("--no_preserve_norm", action="store_true")
    ap.add_argument("--gate_temp", type=float, default=6.0)
    ap.add_argument("--gate_bias", type=float, default=0.0)
    ap.add_argument("--gate_min", type=float, default=0.05)
    ap.add_argument("--act_threshold", type=float, default=0.0)
    ap.add_argument("--apply_to", type=str, default="all_tokens", choices=["all_tokens", "last_token"])
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--skip_existing", action="store_true")
    return ap.parse_args()


def run_hf(args, pairs, masks, meta):
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    install_hybrid_hooks(model)

    test_questions = get_test_questions(k=args.k_questions)

    strength_dir = f"strength_{str(args.steering_strength).replace('.', '_')}"
    out_dir = Path(args.output) / args.mode / strength_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lang_to_idx = meta["language_to_index"]
    full_width = meta["intermediate_size"]

    for src, tgt in pairs:
        out_file = out_dir / f"{src}_to_{tgt}.json"
        if args.skip_existing and out_file.exists():
            print(f"[skip] {out_file}")
            continue
        if src not in test_questions:
            print(f"Warning: No test questions found for {src}")
            continue

        # Match diffmean_generate.py: unit-normalized (target - source)
        raw_diff = load_mean_vectors(args.steering_dir, tgt) - load_mean_vectors(args.steering_dir, src)
        directions = F.normalize(raw_diff, dim=-1)

        tgt_masks = masks[lang_to_idx[tgt]] if tgt in lang_to_idx else None
        src_masks = masks[lang_to_idx[src]] if src in lang_to_idx else None

        if args.mode in ("masked", "hybrid") and tgt_masks is not None:
            directions = apply_subspace_mask(
                directions,
                tgt_masks,
                args.model,
                args.layer_start,
                args.layer_end,
                max_rank=args.max_subspace_rank,
                preserve_norm=not args.no_preserve_norm,
                loaded_model=model,
            )

        prompts = test_questions[src]

        set_hybrid_steering(
            directions, tgt_masks, src_masks, full_width,
            args.layer_start, args.layer_end,
            args.mode, args.steering_strength,
            args.gate_temp, args.gate_bias, args.gate_min, args.act_threshold,
            args.apply_to, model,
        )

        results = []
        try:
            for start in range(0, len(prompts), args.batch_size):
                batch_prompts = prompts[start : start + args.batch_size]
                rendered = [
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": p}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    for p in batch_prompts
                ]
                enc = tokenizer(rendered, return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                in_len = enc["input_ids"].shape[1]
                for i, orig_p in enumerate(batch_prompts):
                    text_out = tokenizer.decode(gen[i, in_len:], skip_special_tokens=True)
                    results.append({
                        "question_idx": start + i,
                        "input": orig_p,
                        "output": text_out,
                        "original_prompt": orig_p,
                    })
            gate_stats = get_hybrid_gate_stats(args.layer_start, args.layer_end, model)
        finally:
            set_hybrid_steering(
                None, None, None, full_width, 0, 0,
                args.mode, 0.0, 1.0, 0.0, 0.0, 0.0, args.apply_to, model,
            )

        payload = {
            "source_language": src,
            "target_language": tgt,
            "model": args.model,
            "method": f"hybrid_lape_diffmean:{args.mode}:alpha={args.steering_strength}",
            "track": args.track or "custom",
            "steering_strength": args.steering_strength,
            "layer_range": f"{args.layer_start}-{args.layer_end - 1}",
            "gate_stats": gate_stats,
            "results": results,
        }
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[saved] {out_file} | gate_stats={gate_stats}")


def run_vllm(args, pairs, masks, meta):
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=torch.cuda.device_count(),
        enforce_eager=True,
        dtype="float16",
        enable_prefix_caching=False,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )
    llm.apply_model(install_hybrid_hooks)
    sampling_params = SamplingParams(
        temperature=0.0,
        repetition_penalty=1.0,
        max_tokens=args.max_new_tokens,
        stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None,
        skip_special_tokens=True,
    )

    test_questions = get_test_questions(k=args.k_questions)

    strength_dir = f"strength_{str(args.steering_strength).replace('.', '_')}"
    out_dir = Path(args.output) / args.mode / strength_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lang_to_idx = meta["language_to_index"]
    full_width = meta["intermediate_size"]

    # Add right before `for src, tgt in pairs:` inside run_vllm()
    down_proj_cache = {}
    if args.mode in ("masked", "hybrid"):
        tmp = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16, device_map="cpu"
        )
        tmp_layers = get_model_layers(tmp)
        for idx in range(args.layer_start, args.layer_end):
            down_proj_cache[idx] = tmp_layers[idx].mlp.down_proj.weight.detach().clone()
        del tmp

    for src, tgt in pairs:
        out_file = out_dir / f"{src}_to_{tgt}.json"
        if args.skip_existing and out_file.exists():
            print(f"[skip] {out_file}")
            continue
        if src not in test_questions:
            print(f"Warning: No test questions found for {src}")
            continue

        raw_diff = load_mean_vectors(args.steering_dir, tgt) - load_mean_vectors(args.steering_dir, src)
        directions = F.normalize(raw_diff, dim=-1)

        tgt_masks = masks[lang_to_idx[tgt]] if tgt in lang_to_idx else None
        src_masks = masks[lang_to_idx[src]] if src in lang_to_idx else None

        if args.mode in ("masked", "hybrid") and tgt_masks is not None:
            for idx in range(args.layer_start, args.layer_end):
                directions[idx] = project_onto_lape_subspace(
                    directions[idx],
                    down_proj_cache[idx],
                    tgt_masks[idx],
                    max_rank=args.max_subspace_rank,
                    preserve_norm=not args.no_preserve_norm,
                )

        prompts = test_questions[src]
        conversations = [[{"role": "user", "content": p}] for p in prompts]

        llm.apply_model(
            partial(
                set_hybrid_steering,
                directions, tgt_masks, src_masks, full_width,
                args.layer_start, args.layer_end,
                args.mode, args.steering_strength,
                args.gate_temp, args.gate_bias, args.gate_min, args.act_threshold,
                args.apply_to,
            )
        )
        try:
            outputs = llm.chat(conversations, sampling_params=sampling_params)
            gate_stats = llm.apply_model(partial(get_hybrid_gate_stats, args.layer_start, args.layer_end))
        finally:
            llm.apply_model(
                partial(
                    set_hybrid_steering,
                    None, None, None, full_width, 0, 0,
                    args.mode, 0.0, 1.0, 0.0, 0.0, 0.0, args.apply_to,
                )
            )

        results = [
            {
                "question_idx": i,
                "input": orig_p,
                "output": out.outputs[0].text,
                "original_prompt": orig_p,
            }
            for i, (orig_p, out) in enumerate(zip(prompts, outputs))
        ]
        payload = {
            "source_language": src,
            "target_language": tgt,
            "model": args.model,
            "method": f"hybrid_lape_diffmean:{args.mode}:alpha={args.steering_strength}",
            "track": args.track or "custom",
            "steering_strength": args.steering_strength,
            "layer_range": f"{args.layer_start}-{args.layer_end - 1}",
            "gate_stats": gate_stats,
            "results": results,
        }
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[saved] {out_file} | gate_stats={gate_stats}")


def main():
    args = parse_args()
    masks, meta = load_lape_bundle(args.activation_mask)
    pairs = build_pairs(args)
    print(f"Running {len(pairs)} pair(s) | mode={args.mode} | backend={args.backend}")
    if args.backend == "hf":
        run_hf(args, pairs, masks, meta)
    else:
        run_vllm(args, pairs, masks, meta)


if __name__ == "__main__":
    main()
