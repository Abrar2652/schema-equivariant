#!/bin/bash
# Environment for this repository. Source it from the repository root: `source env.sh`.
export SE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHON="${PYTHON:-python}"
export SE_DATA="$SE_ROOT/data"
mkdir -p "$SE_ROOT/logs"
# ULTRA's fused rspmm CUDA kernel can fail on older GPU architectures ("illegal memory
# access"). `chunked` is an exact reimplementation of the same fused operation in edge
# chunks (see SE-PATCH in third_party/ultra/ultra/layers.py). It matches the kernel
# bit-for-bit on CoDExSmall and keeps the kernel's O(|V| d) memory profile.
export SE_RSPMM_MODE="${SE_RSPMM_MODE:-chunked}"
