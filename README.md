# Author

- **Name:** Juan Vicente Herrera Ruiz de Alejo
- **GitHub:** [@juanviz](https://github.com/juanviz)
- **Role:** Author and Maintainer
- **Affiliation:** ICAI - Universidad Pontificia Comillas

# License

This project is licensed under the MIT License. See the [MIT License](https://opensource.org/licenses/MIT).

# Final project: our fine-tuned LLM on GKE (CPU only)

Team: Sergio Jiménez Romero, Carlos Martínez Cuenca, Alberto Velasco Rodríguez.

## Model

- **Hugging Face:** [Alberto-cd/cropmind-qwen3-0.6b-grpo-farm](https://huggingface.co/Alberto-cd/cropmind-qwen3-0.6b-grpo-farm) (private; the cluster reads it with a read token).
- **Training:** the CropMind team fine-tuned `Qwen/Qwen3-0.6B` with a LoRA adapter (r=16, alpha=32, all attention and MLP projections) using GRPO (TRL) on Spanish agronomy calculations such as crop water deficit (ET0 × Kc × days − rain). The rewards scored the `<think>…</think><answer>…</answer>` format, the numeric answer and domain wording. The adapter (`cropmind/crops-grpo-w1`) was merged into the base with `merge_and_unload()` by [scripts/merge_and_push.py](scripts/merge_and_push.py) and published with its tokenizer, since KServe's huggingface backend needs full weights.
- **Effect of the fine-tuning** (6 water-deficit questions, same system prompt, greedy decoding on a laptop CPU): the base model kept the trained format 0/6 times, the fine-tuned model 6/6 (for example `<answer>26.34 mm</answer>`). Both got 5/6 numbers right; the fine-tuned model's miss was not clamping a negative deficit to 0.

## Files

- [k8s/InferenceService.yaml](k8s/InferenceService.yaml): CPU-only predictor (`--backend=huggingface`, `--dtype=float32`, `--max_model_len=2048`, 4 CPU / 8Gi, startup, readiness and liveness probes).
- [k8s/Secret.yaml](k8s/Secret.yaml): `hf-secret` with a placeholder; CI creates the real one from the `HF_TOKEN` repository secret.
- [scripts/install_kserve_stack.sh](scripts/install_kserve_stack.sh): Knative 1.21.1, Istio 1.27.1, Cert-Manager v1.17.0 and KServe v0.21.0 on GKE Autopilot.
- [scripts/test_endpoint.py](scripts/test_endpoint.py): OpenAI-compatible chat request with the training prompt; prints the answer, latency and tokens/s.

## Deployment evidence

GKE Autopilot cluster in `us-central1`, KServe v0.21.0, deployed by the `Deploy to GKE` workflow on push to `main`.

```text
$ kubectl get isvc -n kserve-test
NAME             URL                                                        READY   LATESTREADYREVISION
cropmind-qwen3   http://cropmind-qwen3.kserve-test.34.71.108.143.sslip.io   True    cropmind-qwen3-predictor-00002

$ kubectl top pod -n kserve-test --containers        # idle
POD                                                          NAME               CPU(cores)   MEMORY(bytes)
cropmind-qwen3-predictor-00002-deployment-5d49949c46-w2v56   kserve-container   3m           2903Mi
cropmind-qwen3-predictor-00002-deployment-5d49949c46-w2v56   queue-proxy        1m           7Mi

$ kubectl top pod -n kserve-test --containers        # during inference
cropmind-qwen3-predictor-00002-deployment-5d49949c46-w2v56   kserve-container   3100m        3072Mi
cropmind-qwen3-predictor-00002-deployment-5d49949c46-w2v56   queue-proxy        1m           7Mi
```

A Cloud Monitoring dashboard (container CPU, RAM and their use of the limits) showed about 0.2–0.3 cores at idle and 3.5–3.7 cores (88 % of the limit) while generating, with RAM flat at about 3 GB (37 % of the limit).

## Inference evidence

`python3 scripts/test_endpoint.py --url http://cropmind-qwen3.kserve-test.34.71.108.143.sslip.io` sends the training system prompt and this question to `/openai/v1/chat/completions`:

> Un cultivo de trigo tiene una evapotranspiración de referencia ET0 de 4.2 mm/día y un coeficiente de cultivo Kc de 1.1. En 7 días caen 6.0 mm de lluvia. [...] ¿Cuántos mm de déficit hay?

```text
<think>
1.  **Identificar las variables:**
    *   ET0 (Evapotranspiración de referencia) = 4.2 mm/día
    *   Kc (Coeficiente de cultivo) = 1.1
    *   Días = 7 días
    *   Lluvia = 6.0 mm
2.  **Calcular la demanda del cultivo (ET0 × Kc × días):**
    *   4.2 * 1.1 = 4.62
    *   4.62 * 7 = 32.34 mm
3.  **Calcular el déficit hídrico:**
    *   Deficit = 32.34 mm - 6.0 mm = 26.34 mm
4.  **Verificar los pasos:** [...]
</think>

<answer>26.34 mm</answer>

Latency: 60.48 s
Tokens: prompt=194 completion=355
Throughput: 5.87 tokens/s
```

All four requests returned the trained `<think>`/`<answer>` structure and the correct 26.34 mm, in 47–60 s at 5.84–5.96 tokens/s.

## Technical analysis

- `--dtype=float32`: the safe choice on CPU, where `float16` fails (`addmm_impl_cpu_` not implemented for `Half`) and `bfloat16` depends on the node's CPU. A 0.6B model in float32 is only about 2.4 GB, so the extra memory does not matter.
- `--max_model_len=2048`: our prompts are about 200 tokens and the answers 300–360, so 2048 leaves room for longer questions while capping the memory of a long context.
- 4 CPU / 8Gi: idle RAM was 2.9 GiB and stayed at 3.0 GiB while generating, 37 % of the limit, so there is no OOM risk. We used 8Gi rather than the guide's 12–16Gi because those figures are for a ~2B model. Generation is CPU-bound: it used 3.1–3.7 of the 4 cores.
- Probes: the server only listens once the model is loaded. The startup probe allows 20 minutes; the real start took about 47 s to download and load the weights, after the image pull on a new node.
- Latency: 5.9 tokens/s gives about 50–60 s per answer, because the model reasons in `<think>` for about 300 tokens before the 10-token `<answer>`. Time scales with the reasoning length. Decoding is serial and limited by memory bandwidth and CPU, so it would need a GPU, a quantized model (int8) or a shorter reasoning budget to become interactive.
- The answers vary slightly between identical requests despite `temperature: 0`, because the server falls back to the sampling defaults in Qwen3's `generation_config.json`.

## Problems found and fixes

- KServe v0.14 (Practice 4) ships transformers 4.43, which cannot load Qwen3, so we moved to v0.21.0. On Autopilot that needed four fixes in [scripts/install_kserve_stack.sh](scripts/install_kserve_stack.sh): create the `kserve` namespace, skip the GKE-owned InferencePool CRD, skip two node-agent DaemonSets Autopilot rejects, and tolerate an upstream webhook error in an unused LLMInferenceServiceConfig.
- `CrashLoopBackOff` with exit code 139: `hf_xet` (Hugging Face's Rust download client) segfaulted while seeding its TLS RNG. `HF_HUB_DISABLE_XET=1` makes the download use plain HTTPS.
- `Pending` with `GCE quota exceeded`: the free trial allows 16 vCPUs in all regions and the crashing first revision still held its node. Deleting that revision freed the node for the new one.


---

The rest of this README is the reference documentation of the base repository (Gemma on GPU with vLLM).

# Deploying Gemma 2 on GKE Autopilot with KServe and vLLM

This repository demonstrates how to deploy a production-oriented generative AI inference service on Google Kubernetes Engine (GKE) Autopilot. It combines Kubernetes security practices with Knative, Istio, Cert-Manager, NVIDIA GPU provisioning, Hugging Face credentials, KServe, and an OpenAI-compatible API.

The deployed model is `gemma-1.1-2b-it`, served by vLLM through KServe. The example requests one NVIDIA L4 GPU in GKE Autopilot and exposes Swagger UI and OpenAI-compatible endpoints.

Deployed by Alberto Velasco Rodríguez on a GKE Autopilot cluster (us-central1) without GPU, using the CPU manifest (`--backend=huggingface`).

## Learning objectives

- Deploy and configure GKE Autopilot for GPU-backed inference workloads.
- Install the serverless and networking components required by KServe.
- Configure TLS with Cert-Manager and HTTP routing with Istio.
- Store and consume a Hugging Face access token through Kubernetes Secrets.
- Request NVIDIA L4 hardware with `nodeSelector` and GPU resource limits.
- Deploy a model with a KServe `InferenceService`.
- Validate text-generation APIs in Swagger UI and with `curl`.
- Remove cloud resources and stop services to control operational costs.

## Architecture

```text
GitHub Actions
      |
      | authenticate and apply manifests
      v
GKE Autopilot cluster
      |
      +-- kserve-test namespace
      |     +-- hf-secret                 # Hugging Face token
      |     +-- huggingface-gemma2        # KServe InferenceService
      |           |
      |           +-- Knative serving revision
      |           +-- vLLM/Hugging Face serving runtime
      |           +-- 1 x NVIDIA L4 GPU
      |
      +-- Istio ingress and routing
      +-- Cert-Manager TLS certificates
      +-- Knative serverless lifecycle
```

The deployment flow is:

1. GitHub Actions authenticates to Google Cloud.
2. `gcloud` retrieves credentials for the target GKE cluster.
3. Kubernetes creates or selects the `kserve-test` namespace.
4. A Kubernetes `Secret` stores the Hugging Face token.
5. KServe creates the `InferenceService`.
6. Knative provisions a serverless serving revision.
7. The pod is scheduled onto an Autopilot node with an NVIDIA L4 GPU.
8. Istio routes external traffic to the model, while Cert-Manager manages certificates.
9. Clients call the model through its OpenAI-compatible API or Swagger UI.

## Repository layout

| Path | Purpose |
|---|---|
| [`k8s/InferenceService.yaml`](k8s/InferenceService.yaml) | CPU manifest (`--backend=huggingface`), the one the workflow deploys. Works on trial accounts without GPU quota. |
| [`k8s/InferenceServiceVLLM.yaml`](k8s/InferenceServiceVLLM.yaml) | GPU manifest (NVIDIA L4, vLLM runtime) for accounts with GPU quota. |
| [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) | Authenticates to GCP and deploys the namespace, secret, and `InferenceService` from the `main` branch. |
| [`README.md`](README.md) | Project documentation and operational guide. |

## Infrastructure components

### GKE Autopilot

GKE Autopilot manages node provisioning and operational details for the cluster. The manifest requests GPU capacity using the GKE accelerator labels and the Kubernetes GPU resource:

- Accelerator: `nvidia-l4`
- Accelerator count: `1`
- Node label: `cloud.google.com/gke-accelerator=nvidia-l4`
- Kubernetes resource: `nvidia.com/gpu: "1"`

GPU availability and accelerator quotas vary by Google Cloud project and region. The selected cluster region must support NVIDIA L4 capacity.

### KServe

KServe manages the model-serving lifecycle through the `serving.kserve.io/v1beta1` `InferenceService` custom resource. The resource is named `huggingface-gemma2` and is created in the `kserve-test` namespace.

### Knative

Knative Serving provides Kubernetes-native serverless revisions, autoscaling, revisions, and request routing for the inference workload. KServe uses Knative to expose the model through a predictable serving endpoint.

### Istio

Istio provides service ingress and traffic routing for the inference endpoint. DNS, Gateway, VirtualService, and ingress configuration must match the cluster setup and desired public or internal endpoint.

### Cert-Manager

Cert-Manager issues and renews TLS certificates for HTTPS serving. Configure a supported issuer, such as Let's Encrypt or Google-managed infrastructure, before relying on a publicly reachable HTTPS endpoint.

## The InferenceService

The manifest [`k8s/InferenceService.yaml`](k8s/InferenceService.yaml) contains:

- Model format: `huggingface`
- Model: `google/gemma-1.1-2b-it`
- KServe model name: `gemma2`
- NVIDIA L4 node selection
- One GPU request and limit
- CPU request and limit: 6 cores
- Memory request and limit: 24 GiB
- Hugging Face token loaded from `hf-secret/hf_api_token`
- Swagger/OpenAPI documentation enabled with `--enable_docs_url=True`

Example CPU and memory values consume the configured Autopilot quota while the pod is active. GPU workloads should be monitored closely because they are substantially more expensive to run than CPU workloads.

## Prerequisites

You need:

- A Google Cloud project with billing enabled.
- A GKE Autopilot cluster with GPU support.
- Quota for NVIDIA L4 GPUs in the cluster region.
- `gcloud`, `kubectl`, and a GitHub account.
- KServe, Knative Serving, Istio, and Cert-Manager installed in the cluster.
- A Hugging Face account and access token for the selected model.
- Permission to create cluster and namespaced resources.

Typical tools are:

```bash
gcloud --version
kubectl version --client
git --version
```

The Hugging Face model can require accepting model terms or possessing the relevant account permissions. Verify that `google/gemma-1.1-2b-it` is accessible with the token before deployment.

## Cluster setup

Create and connect to a GKE Autopilot cluster. Replace the example project, region, and cluster name.

```bash
export PROJECT_ID="<gcp-project-id>"
export REGION="<gcp-region>"
export CLUSTER_NAME="<gke-cluster-name>"

gcloud config set project "$PROJECT_ID"

gcloud container clusters create-auto "$CLUSTER_NAME" \
  --region "$REGION"

gcloud container clusters get-credentials "$CLUSTER_NAME" \
  --region "$REGION"
```

The exact GKE GPU configuration, KServe version, Knative configuration, Istio ingress setup, and Cert-Manager issuer depend on the Kubernetes platform versions and chosen architecture. Install compatible versions and confirm all required custom resource definitions and pods are healthy before deploying the model.

For a basic installation check:

```bash
kubectl get nodes
kubectl get pods -A
kubectl get crd | grep -E 'inferenceservice|knative|istio|cert-manager'
```

## GitHub Actions deployment

Every push to `main` runs [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml). The workflow:

1. Checks out the repository.
2. Authenticates with a Google Cloud service account key.
3. Installs `gke-gcloud-auth-plugin`.
4. Retrieves cluster credentials.
5. Creates the `kserve-test` namespace.
6. Creates the `hf-secret` Kubernetes Secret.
7. Applies the `InferenceService`.

Configure these GitHub Actions repository secrets:

| Secret | Description |
|---|---|
| `GCP_SA_KEY` | JSON credentials for a Google Cloud service account with permission to access the GKE cluster. |
| `GKE_CLUSTER` | GKE cluster name. |
| `GKE_REGION` | GKE cluster region. |
| `HF_TOKEN` | Hugging Face access token used to download the model. |

For stronger security, prefer Workload Identity Federation or another short-lived credential mechanism instead of storing a long-lived JSON key. The deployed Kubernetes token should be handled as sensitive configuration and not committed to Git.

## Manual deployment

The workflow can also be executed manually:

```bash
kubectl create namespace kserve-test

kubectl -n kserve-test create secret generic hf-secret \
  --from-literal=hf_api_token='<hugging-face-token>'

kubectl apply -f k8s/InferenceService.yaml
```

Inspect deployment state:

```bash
kubectl -n kserve-test get inferenceservice
kubectl -n kserve-test get pods
kubectl -n kserve-test describe pod -l serving.kserve.io/inferenceservice=huggingface-gemma2
kubectl -n kserve-test get inferenceservice huggingface-gemma2 \
  -o yaml
```

Watch pod startup because model download and GPU initialization can take several minutes:

```bash
kubectl -n kserve-test get pods -w
```

## GPU validation

Check that the pod received an NVIDIA L4 GPU and that the NVIDIA device plugin is visible:

```bash
kubectl -n kserve-test get pod \
  -l serving.kserve.io/inferenceservice=huggingface-gemma2 \
  -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}{end}'

kubectl -n kserve-test describe pod \
  -l serving.kserve.io/inferenceservice=huggingface-gemma2 |
  grep -E 'nvidia-l4|nvidia.com/gpu|Accelerator'
```

For a pod named from the command above:

```bash
export POD="<pod-name>"
kubectl -n kserve-test exec "$POD" -- nvidia-smi
```

## Endpoint validation

Retrieve the service URL advertised by KServe:

```bash
export INFERENCE_URL="$(
  kubectl -n kserve-test get inferenceservice huggingface-gemma2 \
    -o jsonpath='{.status.url}'
)"

echo "$INFERENCE_URL"
```

The runtime enables Swagger/OpenAPI documentation. Open the following in a browser after DNS and TLS ingress are configured:

- Swagger UI: `"$INFERENCE_URL/docs"`
- OpenAPI schema: `"$INFERENCE_URL/openapi.json"`

In Swagger UI, expand the chat-completion or text-generation operation and select **Try it out**. Include a short prompt to validate inference.

### OpenAI-compatible chat request

The Hugging Face/vLLM KServe runtime exposes an OpenAI-style chat endpoint. Depending on the runtime version and ingress path, the standard local endpoint is usually:

```bash
curl -sS "$INFERENCE_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gemma2",
    "messages": [
      {"role": "system", "content": "You are a concise assistant."},
      {"role": "user", "content": "Explain Kubernetes in one sentence."}
    ],
    "temperature": 0.2,
    "max_tokens": 128
  }'
```

List models:

```bash
curl -sS "$INFERENCE_URL/v1/models"
```

If the service is published under a KServe or Istio hostname rather than directly at the root path, add the hostname and API path defined by the ingress configuration. Use the runtime's `/openapi.json` or `/docs` response to confirm the exact routes for the installed serving runtime.

## Credential security

- Never add `HF_TOKEN`, `GCP_SA_KEY`, or `hf_api_token` to source control.
- Use Kubernetes Secrets for workload credentials.
- Restrict GitHub Actions and Google Cloud IAM permissions to the resources required for deployment.
- Use separate credentials and projects for development and production.
- Rotate Hugging Face and Google Cloud credentials periodically.
- Consider the Kubernetes Secrets data-plane encryption and Google Secret Manager integrations available in the target cluster.
- Review pod and namespace RBAC so only authorized identities can read `hf-secret`.

The repository does not contain a static credential. The workflow obtains `HF_TOKEN` only from GitHub Actions Secrets and injects it into a Kubernetes Secret.

## Troubleshooting

### Model or pod not starting

```bash
kubectl -n kserve-test get events --sort-by=.lastTimestamp
kubectl -n kserve-test logs -l serving.kserve.io/inferenceservice=huggingface-gemma2
kubectl -n kserve-test describe inferenceservice huggingface-gemma2
```

Common causes include insufficient GPU quota, unavailable L4 capacity in the region, Hugging Face access restrictions, an invalid token, or insufficient CPU/memory resources.

### Secret not found

```bash
kubectl -n kserve-test get secret hf-secret
kubectl -n kserve-test describe secret hf-secret
```

Never print a Secret's decoded value into CI logs or terminal output unless absolutely necessary.

### Endpoint returns 404 or is unreachable

Verify the KServe status URL, DNS record, Istio ingress, TLS issuer, and Cert-Manager certificates:

```bash
kubectl -n kserve-test get inferenceservice huggingface-gemma2
kubectl get gateway -A
kubectl get certificates -A
kubectl get pods -n istio-system
kubectl get pods -n cert-manager
```

### Hugging Face authentication failure

Confirm that the token has access to Gemma 2, that the model terms are accepted, and that the Secret key name is exactly `hf_api_token`.

## Cost management and cleanup

GPU inference nodes and cloud load-balancing resources can incur significant costs. Stop or remove the workload as soon as it is no longer needed.

Delete the model and credentials:

```bash
kubectl -n kserve-test delete inferenceservice huggingface-gemma2
kubectl -n kserve-test delete secret hf-secret
kubectl delete namespace kserve-test
```

Delete optional infrastructure components individually when they are no longer needed:

```bash
# Helm-based installations vary; use the original release and namespace names.
helm uninstall knative-serving -n knative-serving
helm uninstall kserve -n kserve
helm uninstall cert-manager -n cert-manager
```

Delete the entire GKE cluster when it is not required:

```bash
gcloud container clusters delete "$CLUSTER_NAME" \
  --region "$REGION"
```

Before cleanup, verify that no external IPs, load balancers, persistent disks, or GPU nodes remain in the project:

```bash
gcloud compute forwarding-rules list
gcloud compute addresses list
gcloud compute disks list
gcloud container clusters list
```

