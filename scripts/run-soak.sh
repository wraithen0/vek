#!/bin/sh
# Bounded coverage-guided soak for vek:
#
#   make soak                        # 24 hours, the release gate
#   VEK_SOAK_HOURS=0.05 make soak    # 3-minute rehearsal of the same path
#   SOAK_DIR=/big/disk make soak     # artifacts elsewhere
#
# The fuzzer cannot take the box down; the kernel, not the fuzzer's good
# behaviour, enforces each limit:
#   memory  MemoryMax on the unit; ASan reserves its shadow from RAM too,
#           so the unit cap counts the whole process tree whatever it maps
#   swap    MemorySwapMax=0
#   CPU     CPUQuota threads/nproc; Nice 19, IOWeight 10
#   procs   RLIMIT_NPROC and TasksMax
#   disk    RLIMIT_FSIZE on the fuzzer; the live log is a file on tmpfs
#           bounded by dd's record count, so no output can fill the disk
#   time    -max_total_time and RuntimeMaxSec, plus an outer `timeout`;
#           user@.service is the passwordless hop that kills TimeoutStopSec
#           after it, because the unit itself cannot exceed MemoryMax;
#           libFuzzer's -jobs=1 spawns a child per run that writes its own
#           fuzz-N.log, so they are copied into the artifacts below
# A crash is kept with the input, the log window, and a reproducer built
# from the same instrumented objects (see fuzz/build/repro).
#
# Artifacts: $SOAK_DIR/<UTC stamp>/{status,artifact[.N].input,repro-*.log,
#   live.log.gz,fuzz-*.log}
# Exit: 0 clean, 3 crash or other fault; other codes are setup failures.

set -eu

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1

hours=${VEK_SOAK_HOURS:-24}
mem_mib=${VEK_SOAK_MEM_MIB:-1024}
log_mib=${VEK_SOAK_LOG_MIB:-64}
threads=${VEK_CPUS:-$(nproc)}
# The RSS budget the fuzzer may touch once ASan's shadow is mapped.
asan_reserve_mib=512
floor_mib=768

case $hours in
'' | *[!0-9.]* | .* | *.) invalid=1 ;;
*) invalid= ;;
esac
if [ -n "$invalid" ] || ! awk -v h="$hours" 'BEGIN { exit !(h > 0) }'; then
    echo "run-soak: VEK_SOAK_HOURS must be a positive number" >&2
    exit 2
fi
seconds=$(awk -v h="$hours" 'BEGIN { printf "%.0f", h * 3600 }')
case $mem_mib:$log_mib:$threads in
*[!0-9:]* | *::* | :*) invalid=1 ;;
*) invalid= ;;
esac
if [ -n "$invalid" ] || [ "$mem_mib" -lt "$floor_mib" ] ||
    [ "$log_mib" -lt 1 ] || [ "$threads" -lt 1 ]; then
    echo "run-soak: VEK_SOAK_MEM_MIB >= $floor_mib, VEK_SOAK_LOG_MIB >= 1, VEK_CPUS >= 1" >&2
    exit 2
fi

# The runner, not the fuzzer, owns the one system-wide share of RAM.
cgroup_kib=
[ -r /sys/fs/cgroup/memory.max ] &&
    cgroup_kib=$(head -n1 /sys/fs/cgroup/memory.max || true)
if [ -n "$cgroup_kib" ] && [ "$cgroup_kib" != max ]; then
    cgroup_mib=$((cgroup_kib / 1024 / 1024))
    if [ "$mem_mib" -ge "$cgroup_mib" ]; then
        mem_mib=$((cgroup_mib / 2))
        printf 'run-soak: cgroup allows %s MiB, capping at %s MiB\n' "$cgroup_mib" "$mem_mib"
    fi
fi
[ "$mem_mib" -ge "$floor_mib" ] || {
    echo "run-soak: under ${floor_mib} MiB of cgroup headroom, not starting" >&2
    exit 2
}
free_mib=$(awk '/^MemAvailable:/ { print int($2 / 1024) }' /proc/meminfo)
if [ "$mem_mib" -gt "$free_mib" ]; then
    printf 'run-soak: only %s MiB free now, the cap stays at %s MiB\n' "$free_mib" "$mem_mib"
fi

cgroup_cpu=$(head -n1 /sys/fs/cgroup/cpu.max 2>/dev/null || true)
case $cgroup_cpu in
*[0-9]*)
    n=$((${cgroup_cpu%% *} / 100000))
    [ "$n" -ge 1 ] 2>/dev/null && [ "$threads" -gt "$n" ] && threads=$n
    ;;
esac

make_bin=$(command -v make) || {
    echo "run-soak: needs make" >&2
    exit 1
}
command -v clang > /dev/null || {
    echo "run-soak: needs clang for libFuzzer" >&2
    exit 1
}

stamp=$(date -u '+%Y%m%dT%H%M%SZ')
run_dir=${SOAK_DIR:-$ROOT/fuzz/soak}/$stamp
mkdir -p "$run_dir" || exit 1
status=$run_dir/status
unit=vek-soak-$stamp

say() {
    printf '%s  %s\n' "$(date -u '+%H:%M:%SZ')" "$*"
}

write_status() {
    printf '%s\n' "$*" >> "$status"
    say "status: $*"
}

stop_unit() {
    # Only a run this script started has a unit to stop or a pid to signal,
    # and cleanup never decides the run's status.
    [ -n "${unit:-}" ] && systemctl --user stop "$unit.service" 2>/dev/null || :
    [ -n "${soak_pid:-}" ] && kill -KILL "$soak_pid" 2>/dev/null || :
    return 0
}
soak_pid=
trap stop_unit EXIT
# SIGTERM goes to the launching shell as readily as a Ctrl-C, so only an
# explicit interrupt may end the unit: deleting a session's background job
# must not skip a day-scale run.
trap 'echo "run-soak: interrupted" >&2; exit 130' INT HUP

write_status "soak $stamp: ${hours}h, ${threads} threads, ${mem_mib} MiB, log ${log_mib} MiB, dir $run_dir"

# 1. Build. The instrumented fuzzer is the binary under test.
say "building fuzz_kernels"
if ! "$make_bin" fuzz_kernels > "$run_dir/build.log" 2>&1; then
    tail -n 20 "$run_dir/build.log" >&2
    write_status "failed: build"
    exit 1
fi
rm -f "$run_dir/build.log"

# 2. Known-good start: the seeds must pass, so a crash later is a new input.
say "replaying the seed corpus"
if ! ./fuzz_kernels fuzz/corpus -runs=0 > /dev/null 2>&1; then
    write_status "failed: seed corpus replay"
    exit 1
fi

# 3. The live log is a plain file in the run dir, truncated to the window
#    every few seconds, so it costs at most one window of disk.
live_dir=$run_dir
live_bytes=$((log_mib * 1024 * 1024))
room_kib=$(df -Pk "$run_dir" | awk 'NR == 2 { print $4 }')
max_bytes=$((room_kib * 1024 / 4))
[ "$live_bytes" -gt "$max_bytes" ] && live_bytes=$max_bytes
[ "$live_bytes" -ge 1048576 ] || {
    echo "run-soak: no room for a 1 MiB window in $run_dir" >&2
    exit 2
}
rr_mib=$((mem_mib / 8))
[ "$rr_mib" -lt 16 ] && rr_mib=16
# The unit writes a relative log file under its working directory (the run
# dir) and the fallback path writes the same name outside the unit.
live=$live_dir/fuzzer-$stamp.log
say "live log: $((live_bytes / 1024)) KiB in ${live_dir}"

# 4. Run. `dd` bounds the window from outside whatever the fuzzer does,
#    prlimit bounds the process, and the unit bounds the tree.
budget=$((seconds + 600))
if command -v systemd-run > /dev/null && systemd-run --user --pipe true 2>/dev/null; then
    limiter=systemd
    say "limits: transient unit $unit (RAM, swap, CPU, pids, runtime)"
else
    limiter=
    say "limits: no user systemd; RLIMIT_CPU + timeout only"
fi

# Every dollar under prlimit is spent from one address-space budget:
# the window, then the ASan reserve, then the fuzz buffers and the corpus.
rss_mib=$((rr_mib + 256))
[ "$rss_mib" -gt $((mem_mib - log_mib - asan_reserve_mib)) ] &&
    rss_mib=$((mem_mib - log_mib - asan_reserve_mib))
say "fuzzing ${hours}h: rss ${rss_mib} MiB, ${mem_mib} MiB unit cap, window $((live_bytes / 1024)) KiB"
# No shell arrays: the limiter chain is run through `sh -c` so the caps go
# to the fuzzer, not to a name the shell tries to execute.
# No RLIMIT_AS: ASan maps ~16 TiB of shadow at start-up whatever it uses,
# so a memory cap belongs on RSS/unit level, never on address space.
launch="prlimit --cpu=$((seconds * 2 + 900)) --fsize=$((live_bytes)) -- '$ROOT/fuzz_kernels' '$ROOT/fuzz/corpus' -max_total_time=$seconds -timeout=10 -max_len=4096 -rss_limit_mb=$rss_mib -jobs=1 -workers=1 -print_final_stats=1"
begin=$(date +%s)
rc=0
# The live log is capped by truncation, never by a writer process that
# would outlive the unit and fail on the fifo's 64 KiB kernel buffer.
cap_log() {
    if [ -f "$live" ]; then
        dd if="$live" of="$live.cut" bs=4096 count=$((live_bytes / 4096)) 2>/dev/null || :
        [ -f "$live.cut" ] && mv -f "$live.cut" "$live"
    fi
    return 0
}
if [ "$limiter" = systemd ]; then
    # The unit caps RAM, CPU, pids and runtime, and owns its log file
    # (StandardOutput=file): systemd-run's own stdout is the `--wait`
    # summary, not the fuzzer's. `timeout` is a child of this root so
    # user@.service can still kill the whole tree through the unit's
    # TimeoutStopSec once RuntimeMaxSec asks it to stop.
    timeout -s KILL "$((seconds + 900))" \
        systemd-run --user --wait --collect --unit="$unit" \
        --property=WorkingDirectory="$run_dir" \
        --property=MemoryMax=$((mem_mib * 1024 * 1024)) \
        --property=MemorySwapMax=0 \
        --property=CPUQuota=$((threads * 100))% \
        --property=TasksMax=64 \
        --property=Nice=19 \
        --property=IOWeight=10 \
        --property=RuntimeMaxSec="${budget}s" \
        --property=TimeoutStopSec=60 \
        --property=StandardOutput="file:$live" \
        --property=StandardError="append:$live" \
        sh -c "$launch" > "$run_dir/systemd-run.log" 2>&1 </dev/null &
    soak_pid=$!
    # The sandbox is the condition of the run, so read it back from the
    # unit itself: a property a manager does not know is not enforced.
    sandbox=
    for _ in 1 2 3 4 5 6; do
        sleep 1
        sandbox=$(systemctl --user show "$unit.service" \
            -p MemoryMax -p MemorySwapMax -p CPUQuotaPerSecUSec \
            -p TasksMax -p RuntimeMaxUSec 2>/dev/null)
        [ -n "$sandbox" ] && break
    done
    printf '%s\n' "$sandbox"
    if ! printf '%s\n' "$sandbox" \
        | grep -qxE "CPUQuotaPerSecUSec=${threads}s" \
        || ! printf '%s\n' "$sandbox" | grep -qxF "MemoryMax=$((mem_mib * 1024 * 1024))" \
        || ! printf '%s\n' "$sandbox" | grep -qxF "MemorySwapMax=0"; then
        printf 'run-soak: the unit did not take every cap, refusing to record a pass\n' >&2
        printf '%s\n' "$sandbox" >&2
        stop_unit
        when=$(date -u '+%H:%M:%SZ')
        printf '%s\n' "failed: sandbox not enforced at $when"
        printf '%s\n' "failed: sandbox not enforced at $when" >> "$status"
        exit 3
    fi
    say "sandbox: $((mem_mib)) MiB RAM, swap 0, CPU ${threads}x, confirmed on the unit"
    while kill -0 "$soak_pid" 2>/dev/null; do
        room=$(df -Pk "$run_dir" 2>/dev/null | awk 'NR == 2 { print $4 }' || true)
        [ -n "$room" ] && [ "$room" -lt 4096 ] && break
        cap_log
        sleep 5
    done
    # The unit is a service, not this script's child: a systemd-run client
    # that died with its caller must not report the run away. Follow the
    # unit itself, and let the fuzzer's own exit status decide.
    while systemctl --user is-active --quiet "$unit.service"; do
        cap_log
        sleep 10
    done
    # Once the unit is inactive the client has nothing left to wait on.
    wait "$soak_pid" 2>/dev/null ||
        kill -KILL "$soak_pid" 2>/dev/null || :
    # A systemd-run client the caller's teardown killed leaves no window,
    # so it is collected from the unit's own file. systemd keeps a relative
    # StandardOutput=file under the unit's working directory.
    if [ -f "$run_dir/fuzzer-$stamp.log" ] && [ ! -f "$live" ]; then
        mv -f "$run_dir/fuzzer-$stamp.log" "$live"
    fi
    cap_log
    rm -f "$run_dir/systemd-run.log"
    # libFuzzer's final statistics are the verdict: a unit stopped from
    # outside, or one that never started, leaves none and cannot pass.
    if [ ! -f "$run_dir/fuzz-0.log" ]; then
        when=$(date -u '+%H:%M:%SZ')
        printf '%s\n' "failed: no final statistics at $when (unit stopped or never ran)"
        printf '%s\n' "failed: no final statistics at $when (unit stopped or never ran)" >> "$status"
        exit 3
    fi
    # Only the fuzzer's own -max_total_time end is a completed run: its
    # interrupt message means the process was stopped from outside.
    if grep -q 'libFuzzer: run interrupted' "$run_dir/fuzz-0.log"; then
        when=$(date -u '+%H:%M:%SZ')
        printf '%s\n' "failed: fuzzer interrupted at $when, not a completed run"
        printf '%s\n' "failed: fuzzer interrupted at $when, not a completed run" >> "$status"
        rc=1
    else
        rc=0
    fi
else
    timeout -s KILL "$((seconds + 600))" sh -c "$launch" > "$live" 2>&1 &
    soak_pid=$!
    while kill -0 "$soak_pid" 2>/dev/null; do
        cap_log
        sleep 5
    done
    wait "$soak_pid" || rc=$?
    cap_log
fi
end=$(date +%s)
say "finished in $((end - begin))s with exit status $rc"
case $rc in
0) write_status "pass: $((end - begin))s" ;;
*) write_status "failed: exit $rc after $((end - begin))s" ;;
esac

# 5. Keep a crash fixable offline: the input, the log window, and a
#    reproducer built from the same instrumented objects and its trace.
copied=0
for artifact in fuzz/corpus/crash-* fuzz/corpus/oom-* fuzz/corpus/timeout-* "$run_dir"/crash-* "$run_dir"/oom-* "$run_dir"/timeout-*; do
    [ -f "$artifact" ] || continue
    copied=$((copied + 1))
    name=artifact
    [ "$copied" -gt 1 ] && name=artifact-$copied
    cp "$artifact" "$run_dir/$name.input"
    rm -f "$artifact"
done
if [ "$copied" -gt 0 ] && "$make_bin" fuzz/build/repro > "$run_dir/repro-build.log" 2>&1; then
    rm -f "$run_dir/repro-build.log"
    n=0
    for input in "$run_dir"/artifact*.input; do
        [ -f "$input" ] || continue
        n=$((n + 1))
        (cd "$run_dir" && "$ROOT/fuzz/build/repro" "$input") > "$run_dir/repro-$n.log" 2>&1 ||
            say "reproducer $n exited non-zero (expected for a crash)"
    done
fi

# 6. Close the window and collect libFuzzer's own per-job logs, wherever
#    the run happened to start. Artifact tidying is best effort: it may not
#    turn a run whose fuzzer finished its own time into anything else.
if [ -f "$live" ]; then
    if gzip -c "$live" > "$run_dir/live.log.gz" 2>/dev/null; then
        rm -f "$live"
    else
        mv -f "$live" "$run_dir/live.log"
    fi
    rm -f "$run_dir"/live.log.cut || :
fi
for joblog in "$run_dir"/fuzz-*.log "$ROOT"/fuzz-*.log; do
    if [ -f "$joblog" ] && gzip -c "$joblog" > "$joblog.gz" 2>/dev/null; then
        rm -f "$joblog"
    fi
done || :
say "artifacts in $run_dir"
[ "$rc" -eq 0 ] && exit 0
exit 3
