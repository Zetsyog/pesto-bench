#!/usr/bin/env bash
# Cleanup all fetched dependencies
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

rm -rf "${ROOT_DIR}/polybench"
rm -rf "${ROOT_DIR}/pesto"
rm -rf "${ROOT_DIR}/pluto"
rm -rf "${ROOT_DIR}/NPDP_bench"
