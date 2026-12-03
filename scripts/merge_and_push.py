# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#   "torch",
#   "transformers>=4.51,<5",
#   "peft",
#   "accelerate",
#   "huggingface_hub",
#   "python-dotenv",
# ]
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Merge the CropMind LoRA adapter into its base model and push the result to the Hub.

KServe's huggingface backend needs full weights, so the adapter is folded into
the base with merge_and_unload() and published with its tokenizer and chat template.

Usage (tokens are read from .env: HF_TOKEN_READ, HF_TOKEN_WRITE):
    uv run scripts/merge_and_push.py
"""

import argparse
import os

import torch
from dotenv import load_dotenv
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--base", default="Qwen/Qwen3-0.6B")
parser.add_argument("--adapter", default="cropmind/crops-grpo-w1")
parser.add_argument("--target", default="Alberto-cd/cropmind-qwen3-0.6b-grpo-farm")
parser.add_argument("--out", default="merged-model")
parser.add_argument("--public", action="store_true", help="create the Hub repo as public")
parser.add_argument("--no-push", action="store_true")
args = parser.parse_args()

load_dotenv()
read_token = os.environ["HF_TOKEN_READ"]
write_token = os.environ["HF_TOKEN_WRITE"]

# Merge in float32 for exact arithmetic, store in bfloat16 (the base's native dtype).
base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32, token=read_token)
model = PeftModel.from_pretrained(base, args.adapter, token=read_token)
merged = model.merge_and_unload().to(torch.bfloat16)

# Tokenizer from the base: LoRA adds no tokens and the adapter's chat template is
# the base one, but the adapter's tokenizer_config.json was written by
# transformers 5, which the transformers 4.x in KServe's server cannot parse.
tokenizer = AutoTokenizer.from_pretrained(args.base, token=read_token)

merged.save_pretrained(args.out, safe_serialization=True)
tokenizer.save_pretrained(args.out)
print(f"saved merged model to {args.out}")

if not args.no_push:
    api = HfApi(token=write_token)
    api.create_repo(args.target, private=not args.public, exist_ok=True)
    api.upload_folder(
        folder_path=args.out,
        repo_id=args.target,
        commit_message=f"Merge {args.adapter} into {args.base}",
    )
    print(f"pushed to https://huggingface.co/{args.target}")
