#!/bin/sh
# Exported dynamic symbols of libvek.so must match abi/public-symbols.txt.
set -eu
lib=${1:?usage: check-abi.sh libvek.so}
if [ "$(uname -s)" != Linux ]; then
    echo "abi-check: skipped (ELF only)"
    exit 0
fi
tmp=$(mktemp)
nm -D "$lib" | awk '$2 ~ /^[TDRW]$/ { s = $NF; sub(/@@.*/, "", s); print s }' | sort -u > "$tmp"
if ! diff -u abi/public-symbols.txt "$tmp"; then
    echo "abi-check: exported symbols do not match abi/public-symbols.txt" >&2
    rm -f "$tmp"
    exit 1
fi
n=$(wc -l < abi/public-symbols.txt)
rm -f "$tmp"
echo "abi-check: ${n} public symbols"
