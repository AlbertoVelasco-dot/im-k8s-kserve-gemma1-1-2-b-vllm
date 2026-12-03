#!/usr/bin/env bash
# Install Knative Serving, Istio, Cert-Manager and KServe on the current kubectl context.
# Versions follow kserve-deps.env of KServe v0.21.0. KServe v0.14 (used in Practice 4)
# ships transformers 4.43 in its huggingfaceserver image, too old for Qwen3 (>= 4.51).
set -euo pipefail

KNATIVE=1.21.1
ISTIO=1.27.1
CERT_MANAGER=v1.17.0
KSERVE=v0.21.0

K=https://github.com/knative/serving/releases/download/knative-v$KNATIVE
kubectl apply -f $K/serving-crds.yaml
kubectl apply -f $K/serving-core.yaml

helm repo add istio https://istio-release.storage.googleapis.com/charts --force-update
kubectl create namespace istio-system --dry-run=client -o yaml | kubectl apply -f -
helm upgrade --install istio-base istio/base -n istio-system --version $ISTIO --set defaultRevision=default
helm upgrade --install istiod istio/istiod -n istio-system --version $ISTIO --wait
helm upgrade --install istio-ingressgateway istio/gateway -n istio-system --version $ISTIO
kubectl apply -f https://github.com/knative/net-istio/releases/download/knative-v$KNATIVE/net-istio.yaml

# Magic DNS: <service>.<namespace>.<ingress-ip>.sslip.io
# Its Job is immutable once it has run, so apply it only on the first install.
kubectl get job default-domain -n knative-serving >/dev/null 2>&1 \
  || kubectl apply -f $K/serving-default-domain.yaml

helm repo add jetstack https://charts.jetstack.io --force-update
helm upgrade --install cert-manager jetstack/cert-manager -n cert-manager --create-namespace \
  --version $CERT_MANAGER --set crds.enabled=true \
  --set global.leaderElection.namespace=cert-manager --wait

V=https://github.com/kserve/kserve/releases/download/$KSERVE
# GKE already installs the InferencePool CRD (inference.networking.k8s.io) and its
# addon manager owns it, so applying KServe's copy fails with a field conflict.
# Autopilot also rejects the kernel-cache and local-model node agents (DaemonSets
# with hostPath volumes and custom node affinity). The InferenceService path needs
# none of the three, so drop them.
KSERVE_YAML=$(mktemp --suffix=.yaml)
curl -sL $V/kserve.yaml | python3 -c '
import sys
docs = sys.stdin.read().split("\n---\n")
skip = ("name: inferencepools.inference.networking.k8s.io",
        "name: kserve-kernelcachenode-agent\n", "name: kserve-localmodelnode-agent\n")
print("\n---\n".join(d for d in docs
    if not any(k in d + "\n" and ("kind: DaemonSet" in d or "CustomResourceDefinition" in d) for k in skip)))' > "$KSERVE_YAML"
# Unlike v0.14, the v0.21 manifest does not create its own namespace.
kubectl create namespace kserve --dry-run=client -o yaml | kubectl apply -f -
# First pass creates the CRDs; wait until they are served before applying the CRs.
kubectl apply --server-side -f "$KSERVE_YAML" || true
kubectl wait --for=condition=established --timeout=120s crd -l app.kubernetes.io/name=kserve 2>/dev/null \
  || kubectl wait --for=condition=established --timeout=120s crd/clusterstoragecontainers.serving.kserve.io
kubectl apply --server-side -f "$KSERVE_YAML"
kubectl rollout status deployment kserve-controller-manager -n kserve --timeout=10m
# One LLMInferenceServiceConfig in v0.21 fails KServe's own webhook (TrustRemoteCode
# template field). It belongs to the llm-d LLMInferenceService path, unused here.
kubectl apply --server-side -f $V/kserve-cluster-resources.yaml || true
kubectl get clusterservingruntimes
