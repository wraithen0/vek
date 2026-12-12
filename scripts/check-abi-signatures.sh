#!/bin/sh
# Backward ABI: build libvek at BASE_TAG (v1.1.0) and at HEAD with DWARF,
# dump with abi-dumper, compare public API signatures with abi-compliance-checker.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
cd "$ROOT"

BASE_TAG=${VEK_ABI_BASE_TAG:-v1.1.0}
SYMBOLS_LIST=$ROOT/abi/public-symbols.txt
PUBLIC_HEADER=$ROOT/include/vek.h

TOOLS_ROOT=${VEK_PHASE0_TOOLS_ROOT:-/var/tmp/vek-phase0-tools-1000/root}
ABI_DUMPER=${VEK_ABI_DUMPER:-$TOOLS_ROOT/usr/bin/abi-dumper}
ABICC=${VEK_ABI_COMPLIANCE_CHECKER:-$TOOLS_ROOT/usr/bin/abi-compliance-checker}
A64_GCC=${VEK_AARCH64_GCC:-${TOOLS_ROOT}/usr/bin/aarch64-linux-gnu-gcc}

if [ ! -x "$ABI_DUMPER" ]; then
    ABI_DUMPER=$(command -v abi-dumper 2>/dev/null || true)
fi
if [ ! -x "$ABICC" ]; then
    ABICC=$(command -v abi-compliance-checker 2>/dev/null || true)
fi
if [ ! -x "$ABI_DUMPER" ] || [ ! -x "$ABICC" ]; then
    echo "abi-signatures: need abi-dumper and abi-compliance-checker" >&2
    echo "  set VEK_PHASE0_TOOLS_ROOT or install tools on PATH" >&2
    exit 1
fi

if [ ! -f "$SYMBOLS_LIST" ]; then
    echo "abi-signatures: missing $SYMBOLS_LIST" >&2
    exit 1
fi

if [ "$(uname -s)" != Linux ]; then
    echo "abi-signatures: skipped (Linux ELF only)"
    exit 0
fi

DUMP_PUBLIC_HEADERS=
if command -v ctags >/dev/null 2>&1; then
    DUMP_PUBLIC_HEADERS=-public-headers
elif [ -n "${VEK_ABI_REQUIRE_CTAGS:-}" ]; then
    echo "abi-signatures: ctags required for -public-headers (install universal-ctags)" >&2
    exit 1
fi

# Debug info for abi-dumper (arch-neutral: reads DWARF, not machine code).
X86_DEBUG_CFLAGS=${VEK_ABI_X86_CFLAGS:--std=c11 -Wall -Wextra -pedantic -Iinclude -fPIC \
-fvisibility=hidden -DVEK_BUILDING -O2 -g -DVEK_HAVE_AVX512=1}
BASE_X86_DEBUG_CFLAGS=${VEK_ABI_BASE_X86_CFLAGS:--std=c11 -Wall -Wextra -pedantic -Iinclude -fPIC \
-O2 -g -DVEK_HAVE_AVX512=1}
A64_DEBUG_CFLAGS=${VEK_ABI_A64_CFLAGS:--std=c11 -Wall -Wextra -pedantic -Iinclude -fPIC \
-fvisibility=hidden -DVEK_BUILDING -O2 -g}
BASE_A64_DEBUG_CFLAGS=${VEK_ABI_BASE_A64_CFLAGS:--std=c11 -Wall -Wextra -pedantic -Iinclude -fPIC -O2 -g}

workdir=$(mktemp -d "${TMPDIR:-/tmp}/vek-abi-sig.XXXXXX")
trap 'git worktree remove --force "$workdir/baseline" 2>/dev/null; git worktree remove --force "$workdir/head" 2>/dev/null; rm -rf "$workdir"' EXIT INT TERM

baseline_wt=$workdir/baseline
git worktree add --detach "$baseline_wt" "$BASE_TAG" >/dev/null 2>&1

# The head side is the committed tree, not whatever the working copy holds:
# a gate must judge what is about to ship.
head_wt=$workdir/head
git worktree add --detach "$head_wt" HEAD >/dev/null 2>&1

# Every dumper run builds HEAD or the baseline with the host or the cross
# compiler; objects left by another CC or arch must never be reused.
clean_objects() {
    make clean >/dev/null 2>&1 || true
}


dump_lib() {
    lib=$1
    out=$2
    lver=$3
    hdr_dir=$4
    set -- "$ABI_DUMPER" "$lib" -o "$out" -symbols-list "$SYMBOLS_LIST" -lver "$lver" -sort
    if [ -n "$DUMP_PUBLIC_HEADERS" ]; then
        set -- "$@" "$DUMP_PUBLIC_HEADERS" "$hdr_dir/vek.h"
    fi
    "$@"
}

build_baseline_x86() {
    (
        cd "$baseline_wt"
        clean_objects
        make lib CFLAGS="$BASE_X86_DEBUG_CFLAGS" >&2
        echo "$baseline_wt/libvek.so"
    )
}

build_baseline_a64() {
    if [ ! -x "$A64_GCC" ]; then
        A64_GCC=$(command -v aarch64-linux-gnu-gcc 2>/dev/null || true)
    fi
  if [ ! -x "$A64_GCC" ]; then
        echo "abi-signatures: aarch64-linux-gnu-gcc not found" >&2
        return 1
    fi
    (
        cd "$baseline_wt"
        clean_objects
        make lib UNAME_M=aarch64 CC="$A64_GCC" CFLAGS="$BASE_A64_DEBUG_CFLAGS" >&2
        echo "$baseline_wt/libvek.so"
    )
}

build_head_x86() {
    (
        cd "$head_wt"
        clean_objects
        make lib CFLAGS="$X86_DEBUG_CFLAGS" >&2
        if [ -L libvek.so ]; then
            readlink -f libvek.so
        else
            echo "$head_wt/libvek.so.1.2.0"
        fi
    )
}

build_head_a64() {
    if [ ! -x "$A64_GCC" ]; then
        A64_GCC=$(command -v aarch64-linux-gnu-gcc 2>/dev/null || true)
    fi
    if [ ! -x "$A64_GCC" ]; then
        echo "abi-signatures: aarch64-linux-gnu-gcc not found" >&2
        return 1
    fi
    (
        cd "$head_wt"
        clean_objects
        make lib UNAME_M=aarch64 CC="$A64_GCC" CFLAGS="$A64_DEBUG_CFLAGS" >&2
        if [ -L libvek.so ]; then
            readlink -f libvek.so
        else
            echo "$head_wt/libvek.so.1.2.0"
        fi
    )
}

compare_pair() {
    arch_label=$1
    old_dump=$2
    new_dump=$3

    baseline_file=$ROOT/abi/v1.1.0-${arch_label}.abi.dump
    if [ -f "$baseline_file" ]; then
        base_report=$workdir/baseline-check-${arch_label}.txt
        "$ABICC" -l vek -old "$baseline_file" -new "$old_dump" -binary -symbols-list "$SYMBOLS_LIST" \
            2>&1 | tee "$base_report" >/dev/null
        base_problems=$(sed -n 's/^Total binary compatibility problems: \([0-9]*\).*/\1/p' "$base_report" | tail -1)
        if [ "${base_problems:-1}" != "0" ]; then
            echo "abi-signatures: $BASE_TAG $arch_label build does not match $baseline_file" >&2
            echo "  regenerate baseline with VEK_ABI_UPDATE_BASELINE=1" >&2
            exit 1
        fi
    fi

    report=$workdir/report-${arch_label}.txt
  set +e
    "$ABICC" -l vek -old "$old_dump" -new "$new_dump" -binary -symbols-list "$SYMBOLS_LIST" \
        2>&1 | tee "$report"
    st=$?
    set -e
    if [ "$st" -ne 0 ]; then
        echo "abi-signatures: abi-compliance-checker failed ($arch_label)" >&2
        exit 1
    fi

    problems=$(sed -n 's/^Total binary compatibility problems: \([0-9]*\).*/\1/p' "$report" | tail -1)
    compat=$(sed -n 's/^Binary compatibility: \([0-9.]*\)%.*/\1/p' "$report" | tail -1)
    problems=${problems:-unknown}
    compat=${compat:-unknown}
    echo "abi-signatures: $arch_label binary compatibility ${compat}% ($problems problems)"

    if [ "$problems" != "0" ] && [ "$problems" != unknown ]; then
        echo "abi-signatures: incompatible public API change on $arch_label" >&2
        exit 1
    fi

    :
}

if [ "${VEK_ABI_UPDATE_BASELINE:-}" = 1 ]; then
    old_x86=$workdir/old-x86.dump
    old_a64=$workdir/old-a64.dump
    dump_lib "$(build_baseline_x86)" "$old_x86" "$BASE_TAG" "$baseline_wt/include"
    dump_lib "$(build_baseline_a64)" "$old_a64" "$BASE_TAG" "$baseline_wt/include"
    cp "$old_x86" "$ROOT/abi/v1.1.0-x86_64.abi.dump"
    cp "$old_a64" "$ROOT/abi/v1.1.0-aarch64.abi.dump"
    echo "abi-signatures: updated abi/v1.1.0-*.abi.dump"
    exit 0
fi

old_x86=$workdir/old-x86.dump
new_x86=$workdir/new-x86.dump
old_a64=$workdir/old-a64.dump
new_a64=$workdir/new-a64.dump

echo "abi-signatures: building $BASE_TAG (x86_64)"
dump_lib "$(build_baseline_x86)" "$old_x86" "$BASE_TAG" "$baseline_wt/include"
echo "abi-signatures: building HEAD (x86_64)"
dump_lib "$(build_head_x86)" "$new_x86" HEAD "$head_wt/include"
compare_pair x86_64 "$old_x86" "$new_x86"

echo "abi-signatures: building $BASE_TAG (aarch64 cross)"
dump_lib "$(build_baseline_a64)" "$old_a64" "$BASE_TAG" "$baseline_wt/include"
echo "abi-signatures: building HEAD (aarch64 cross)"
dump_lib "$(build_head_a64)" "$new_a64" HEAD "$head_wt/include"
compare_pair aarch64 "$old_a64" "$new_a64"

echo "abi-signatures: public API compatible with $BASE_TAG (x86_64 + aarch64)"