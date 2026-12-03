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
kubectl apply -f $K/serving-default-domain.yaml

helm repo add jetstack https://charts.jetstack.io --force-update
helm upgrade --install cert-manager jetstack/cert-manager -n cert-manager --create-namespace \
  --version $CERT_MANAGER --set crds.enabled=true \
  --set global.leaderElection.namespace=cert-manager --wait

V=https://github.com/kserve/kserve/releases/download/$KSERVE
kubectl apply --server-side -f $V/kserve.yaml
kubectl rollout status deployment kserve-controller-manager -n kserve --timeout=10m
kubectl apply --server-side -f $V/kserve-cluster-resources.yaml
kubectl get clusterservingruntimes
