import argparse
import json
import os
from functools import partial
from pathlib import Path

os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from clas import languages as L
from utils.ccs_hooks import install_ccs_hooks, set_ccs_steering
from utils.utils import get_test_questions


def load_direction(args, src: str, tgt: str) -> torch.Tensor:
    if args.variant == "diffmean":
        t = torch.load(Path(args.steering_dir) / f"mean.{tgt}.pt", map_location="cpu", weights_only=False)["steering_vectors"].float()
        s = torch.load(Path(args.steering_dir) / f"mean.{src}.pt", map_location="cpu", weights_only=False)["steering_vectors"].float()
        return F.normalize(t - s, dim=-1)

    key = "gmc_vectors" if args.variant == "gmc" else "steering_vectors"
    d = torch.load(Path(args.ccs_dir) / f"ccs.{tgt}.pt", map_location="cpu", weights_only=False)[key].float()
    return F.normalize(d, dim=-1)


def parse_args():
    ap = argparse.ArgumentParser(description="Generate with CCS / GMC / DiffMean steering")
    ap.add_argument("-m", "--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--variant", choices=["diffmean", "gmc", "ccs"], default="ccs")
    ap.add_argument("--steering_dir", type=str, default="steering/data_llama")
    ap.add_argument("--ccs_dir", type=str, default="steering/ccs_llama")
    ap.add_argument("--track", choices=["t1", "t2", "t3"], default=None)
    ap.add_argument("--t3_target", type=str, default="ja")
    ap.add_argument("--pairs", nargs="+", default=None, help="e.g. en:mt en:sw")
    ap.add_argument("--layer_start", type=int, default=15)
    ap.add_argument("--layer_end", type=int, default=16, help="Exclusive")
    ap.add_argument("--steering_strength", type=float, default=0.5, help="Relative norm α (0.1–1.0) or raw α with --fixed_norm")
    ap.add_argument("--fixed_norm", action="store_true", help="Disable Eq. (7) per-token norm scaling")
    ap.add_argument("--k_questions", type=int, default=70)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    ap.add_argument("--output", type=str, default="steering_results_ccs")
    ap.add_argument("--skip_existing", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    pairs = (
        [tuple(p.split(":")) for p in args.pairs]
        if args.pairs
        else [tuple(p) for p in L.pairs(args.track, args.t3_target)]
    )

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
    llm.apply_model(install_ccs_hooks)

    sampling_params = SamplingParams(
        temperature=0.0,
        repetition_penalty=1.0,
        max_tokens=args.max_new_tokens,
        stop_token_ids=[tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None,
        skip_special_tokens=True,
    )

    test_questions = get_test_questions(k=args.k_questions)
    strength_dir = f"strength_{str(args.steering_strength).replace('.', '_')}"
    out_dir = Path(args.output) / args.variant / strength_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    relative_norm = not args.fixed_norm

    for src, tgt in pairs:
        out_file = out_dir / f"{src}_to_{tgt}.json"
        if args.skip_existing and out_file.exists():
            print(f"[skip] {out_file}")
            continue
        if src not in test_questions:
            continue

        directions = load_direction(args, src, tgt)
        prompts = test_questions[src]
        conversations = [[{"role": "user", "content": p}] for p in prompts]

        llm.apply_model(
            partial(
                set_ccs_steering,
                directions,
                args.layer_start,
                args.layer_end,
                args.steering_strength,
                relative_norm,
            )
        )
        try:
            outputs = llm.chat(conversations, sampling_params=sampling_params)
        finally:
            llm.apply_model(partial(set_ccs_steering, None, 0, 0, 0.0, relative_norm))

        results = [
            {"question_idx": i, "input": p, "output": o.outputs[0].text, "original_prompt": p}
            for i, (p, o) in enumerate(zip(prompts, outputs))
        ]
        payload = {
            "source_language": src,
            "target_language": tgt,
            "model": args.model,
            "method": f"{args.variant}:rel={relative_norm}:alpha={args.steering_strength}",
            "track": args.track or "custom",
            "steering_strength": args.steering_strength,
            "layer_range": f"{args.layer_start}-{args.layer_end - 1}",
            "results": results,
        }
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"[saved] {out_file}")


if __name__ == "__main__":
    main()