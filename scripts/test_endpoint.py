"""Send an agronomy question to the deployed CropMind model and report latency.

Standard library only. Typical use, after port-forwarding the predictor:

    kubectl -n kserve-test port-forward svc/cropmind-qwen3-predictor-00001-private 8080:80
    python3 scripts/test_endpoint.py --url http://localhost:8080

Use --host when going through the Istio ingress (Host header = the ISVC URL host).
"""

import argparse
import json
import time
import urllib.request

# The GRPO run (cropmind/crops-grpo-w1) was trained with this R1-style system
# prompt on Spanish agronomy calculations, rewarded for the <think>/<answer> format,
# the right number and domain wording.
SYSTEM = (
    "A conversation between User and Assistant. The user asks a question, and the "
    "Assistant solves it. The assistant first thinks about the reasoning process in "
    "the mind and then provides the user with the answer. The reasoning process and "
    "answer are enclosed within <think> </think> and <answer> </answer> tags, "
    "respectively, i.e., <think> reasoning process here </think> <answer> answer "
    "here </answer>."
)
# Expected answer: 4.2 x 1.1 x 7 - 6.0 = 26.34 mm.
QUESTION = (
    "Un cultivo de trigo tiene una evapotranspiración de referencia ET0 de 4.2 mm/día "
    "y un coeficiente de cultivo Kc de 1.1. En 7 días caen 6.0 mm de lluvia. El déficit "
    "hídrico es la demanda del cultivo (ET0 × Kc × días) menos la lluvia, y no baja de 0. "
    "¿Cuántos mm de déficit hay?"
)

parser = argparse.ArgumentParser()
parser.add_argument("--url", default="http://localhost:8080")
parser.add_argument("--host", help="Host header, when calling through the ingress")
parser.add_argument("--model", default="cropmind")
parser.add_argument("--max-tokens", type=int, default=512)
parser.add_argument("--prompt", default=QUESTION)
args = parser.parse_args()

body = {
    "model": args.model,
    "messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": args.prompt},
    ],
    "max_tokens": args.max_tokens,
    "temperature": 0,
}
headers = {"Content-Type": "application/json"}
if args.host:
    headers["Host"] = args.host

req = urllib.request.Request(
    f"{args.url}/openai/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers=headers,
)
start = time.perf_counter()
with urllib.request.urlopen(req, timeout=600) as resp:
    data = json.load(resp)
elapsed = time.perf_counter() - start

print("Response:\n" + data["choices"][0]["message"]["content"].strip())
usage = data.get("usage") or {}
completion = usage.get("completion_tokens")
print(f"\nLatency: {elapsed:.2f} s")
if completion:
    print(f"Tokens: prompt={usage.get('prompt_tokens')} completion={completion}")
    print(f"Throughput: {completion / elapsed:.2f} tokens/s")
