import argparse
import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F


def load_all_means(steering_dir: str) -> Dict[str, torch.Tensor]:
    means = {}
    for p in sorted(Path(steering_dir).glob("mean.*.pt")):
        lang = p.name.split(".")[1]
        data = torch.load(p, map_location="cpu", weights_only=False)
        means[lang] = data["steering_vectors"].float()  # [num_layers, d_model]
    if not means:
        raise FileNotFoundError(f"No mean.*.pt files found in {steering_dir}")
    print(f"Loaded {len(means)} language means: {sorted(means.keys())}")
    return means


def compute_ccs_from_means_only(
    means: Dict[str, torch.Tensor],
    layers: List[int],
    k: int = 16,
    r: float = 1.0,
) -> Tuple_out:
    """
    Fast zero-GPU approximation using existing mean.{lang}.pt files (S_c = δ_c δ_c^T).
    Because 23 centered means span at most a 22-D subspace, this runs in milliseconds via QR.
    """
    langs = sorted(means.keys())
    num_layers, d_model = next(iter(means.values())).shape
    ccs_vecs = {l: torch.zeros(num_layers, d_model) for l in langs}
    gmc_vecs = {l: torch.zeros(num_layers, d_model) for l in langs}

    for layer in layers:
        # M shape: [L, d_model]
        M = torch.stack([means[l][layer] for l in langs], dim=0)
        mu_G = M.mean(dim=0, keepdim=True)
        D = M - mu_G  # [L, d_model]

        # Orthonormal basis Q spanning all language displacements: [d_model, m] (m <= L-1)
        Q, _ = torch.linalg.qr(D.T, mode="reduced")
        # Low-dim coordinates: C shape [L, m]
        C = D @ Q
        m = C.shape[1]
        S_all = [torch.outer(C[i], C[i]) for i in range(len(langs))]
        S_sum = sum(S_all)
        n_nuis = len(langs) - 1
        k_eff = min(k, max(1, m - 1))

        for i, lang in enumerate(langs):
            gmc_vecs[lang][layer] = F.normalize(D[i], dim=0)
            S_t = S_all[i]
            S_nt = (S_sum - S_t) / max(1, n_nuis)
            A_t = S_t - r * S_nt
            _, eigvecs = torch.linalg.eigh(A_t)
            W_low = eigvecs[:, -k_eff:]  # top-k eigenvectors in QR coords [m, k_eff]
            c_proj = W_low @ (W_low.T @ C[i])
            v_t = Q @ c_proj
            ccs_vecs[lang][layer] = F.normalize(v_t, dim=0) if v_t.norm() > 1e-8 else F.normalize(D[i], dim=0)

    return ccs_vecs, gmc_vecs


def extract_full_activations(
    model_name: str,
    langs: List[str],
    layers: List[int],
    max_samples: int,
    max_length: int,
    batch_size: int,
) -> Dict[str, Dict[int, torch.Tensor]]:
    """
    Collect mean-pooled prompt residual activations per language and layer
    using the repo's get_test_questions() prompts (fast on Kaggle GPU).
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from utils.utils import get_test_questions

    questions = get_test_questions(k=max_samples)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    acts: Dict[str, Dict[int, torch.Tensor]] = {}
    for lang in langs:
        if lang not in questions:
            print(f"[skip] no prompts for {lang}")
            continue
        texts = questions[lang][:max_samples]
        layer_buckets = {l: [] for l in layers}

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            rendered = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": t}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for t in batch
            ]
            enc = tokenizer(
                rendered, return_tensors="pt", padding=True, truncation=True, max_length=max_length
            ).to(model.device)
            mask = enc["attention_mask"].unsqueeze(-1).float()

            with torch.no_grad():
                out = model(**enc, output_hidden_states=True, use_cache=False)

            for l in layers:
                # hidden_states[l + 1] is the output of decoder layer l
                h = out.hidden_states[l + 1].float()
                pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
                layer_buckets[l].append(pooled.cpu())

        acts[lang] = {l: torch.cat(layer_buckets[l], dim=0) for l in layers}
        print(f"Extracted {acts[lang][layers[0]].shape[0]} pooled activations for '{lang}'")

    return acts


def compute_ccs_full(
    acts: Dict[str, Dict[int, torch.Tensor]],
    num_layers: int,
    d_model: int,
    layers: List[int],
    k: int = 32,
    r: float = 1.0,
    device: str = "cuda",
):
    """Exact CCS from Xenos et al. (2026), Equations (2)–(6)."""
    langs = sorted(acts.keys())
    ccs_vecs = {l: torch.zeros(num_layers, d_model) for l in langs}
    gmc_vecs = {l: torch.zeros(num_layers, d_model) for l in langs}
    use_dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    for layer in layers:
        class_means = {l: acts[l][layer].mean(dim=0) for l in langs}
        mu_G = torch.stack(list(class_means.values()), dim=0).mean(dim=0).to(use_dev)

        # Compute scatter matrices S_c = (1/n_c) sum (h - mu_G)(h - mu_G)^T
        S_all = {}
        deltas = {}
        for l in langs:
            H = acts[l][layer].to(use_dev) - mu_G.unsqueeze(0)  # [n_c, d]
            deltas[l] = H.mean(dim=0)
            S_all[l] = (H.T @ H) / H.shape[0]
            gmc_vecs[l][layer] = F.normalize(deltas[l], dim=0).cpu()

        S_sum = sum(S_all.values())
        n_nuis = len(langs) - 1

        for l in langs:
            S_t = S_all[l]
            S_nt = (S_sum - S_t) / max(1, n_nuis)
            A_t = S_t - r * S_nt
            A_t = 0.5 * (A_t + A_t.T)  # ensure exact symmetry
            _, eigvecs = torch.linalg.eigh(A_t)
            W_t = eigvecs[:, -k:]  # [d, k]
            v_t = W_t @ (W_t.T @ deltas[l])
            ccs_vecs[l][layer] = (
                F.normalize(v_t, dim=0).cpu()
                if v_t.norm() > 1e-8
                else F.normalize(deltas[l], dim=0).cpu()
            )
        print(f"Built full CCS vectors for layer {layer} (k={k}, r={r})")

    return ccs_vecs, gmc_vecs


def main():
    ap = argparse.ArgumentParser(description="Build Contrastive Covariance Steering (CCS) vectors")
    ap.add_argument("--mode", choices=["means_only", "full"], default="means_only")
    ap.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--steering_dir", type=str, default="steering/data_llama")
    ap.add_argument("--out_dir", type=str, default="steering/ccs_llama")
    ap.add_argument("--layers", type=int, nargs="+", default=[15, 20])
    ap.add_argument("--k", type=int, default=32, help="Contrastive subspace rank (paper default: 32)")
    ap.add_argument("--r", type=float, default=1.0, help="Nuisance penalty weight (paper default: 1.0)")
    ap.add_argument("--max_samples", type=int, default=70)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    means = load_all_means(args.steering_dir)
    num_layers, d_model = next(iter(means.values())).shape
    langs = sorted(means.keys())

    if args.mode == "means_only":
        ccs_vecs, gmc_vecs = compute_ccs_from_means_only(means, args.layers, k=args.k, r=args.r)
    else:
        acts = extract_full_activations(
            args.model, langs, args.layers, args.max_samples, args.max_length, args.batch_size
        )
        ccs_vecs, gmc_vecs = compute_ccs_full(acts, num_layers, d_model, args.layers, k=args.k, r=args.r)

    for l in ccs_vecs:
        torch.save(
            {"steering_vectors": ccs_vecs[l], "gmc_vectors": gmc_vecs[l]},
            out_dir / f"ccs.{l}.pt",
        )
    meta = {"mode": args.mode, "layers": args.layers, "k": args.k, "r": args.r, "languages": sorted(ccs_vecs.keys())}
    with open(out_dir / "ccs_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved {len(ccs_vecs)} CCS files to {out_dir}")


if __name__ == "__main__":
    main()