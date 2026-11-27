#!/usr/bin/env bash

# Sync handtuned benchmark configs (NPDP + PolyBench) from Pesto's regression
# tests into configuration_files/. Pesto's tests are the source of truth.
#
# Usage: scripts/sync_configs.sh
#   PESTO_DIR=/path/to/pesto scripts/sync_configs.sh   # override checkout

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PESTO_DIR="${PESTO_DIR:-${ROOT_DIR}/pesto}"
SRC="${PESTO_DIR}/test/regression/pipelines/handtuned"
DST="${ROOT_DIR}/configuration_files"

if [ ! -d "${SRC}" ]; then
	echo "error: ${SRC} not found. Run scripts/fetch_deps.sh or set PESTO_DIR." >&2
	exit 1
fi

# sync_file <src> <dst>: copy only if different, report changes
sync_file() {
	if [ -f "$2" ] && cmp -s "$1" "$2"; then
		return
	fi
	cp "$1" "$2" && echo "updated: ${2#"${ROOT_DIR}/"}"
}

mkdir -p "${DST}/NPDP" "${DST}/polybench"

for f in "${SRC}"/npdp/*.json; do
	sync_file "$f" "${DST}/NPDP/$(basename "$f")"
done

for f in "${SRC}"/polybench/*.json; do
	name="$(basename "$f")"
	# Pesto's seidel-2d is kept locally as seidel-2d-tpz
	[ "$name" == "seidel-2d.json" ] && name="seidel-2d-tpz.json"
	sync_file "$f" "${DST}/polybench/${name}"
done

if [ -f "${SRC}/npdp/triang.json" ]; then
	echo "warning: Pesto marks 'triang' handtuned as not working for now." >&2
fi

echo "Configs synced from ${SRC}"
