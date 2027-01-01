#!/usr/bin/env bash
# Serve a candidate translator model from the production translate unit for an
# evaluation, then put production back.
#
#   translate-swap.sh start <model.gguf> [hours]   candidate up; production returns by itself after <hours> (default 3)
#   translate-swap.sh restore                      production up again
#   translate-swap.sh status
#
# The candidate runs INSIDE the production unit — same port, same GPU pin
# (GGML_VK_VISIBLE_DEVICES), same flags — so the eval and the extension both reach
# it unchanged, and nothing else competes for the card. The swap is a drop-in under
# /run, which a reboot discards, so a reboot alone also restores production.
#
# A guard, armed only after the model has loaded (loading is a short burst), reads
# the MI50 junction once a second and restores production after 3 consecutive reads
# at or above the cut. One read is not trusted: this sensor jumps 10-20 C between reads.
#
# Env: TRANSLATE_UNIT, LLAMA_SERVER (binary for the candidate), CUT_MC (millidegrees).
set -euo pipefail

UNIT=${TRANSLATE_UNIT:-llama.cpp-gemma-4-26B-A4B.service}
SERVER_BIN=${LLAMA_SERVER:-/opt/llama/llama.cpp-encode-ahead/build-vulkan/bin/llama-server}
CUT_MC=${CUT_MC:-95000}
DROPIN=/run/systemd/system/$UNIT.d/zz-eval.conf
GUARD=translate-eval-guard
TIMER=translate-eval-restore
SELF=$(readlink -f "$0")

die() { echo "error: $*" >&2; exit 1; }

mi50_dev() {  # the MI50's PCI device dir (1002:66a1)
    local c
    for c in /sys/class/drm/card*; do
        [ "$(cat "$c/device/vendor" 2>/dev/null):$(cat "$c/device/device" 2>/dev/null)" = "0x1002:0x66a1" ] \
            && { readlink -f "$c/device"; return; }
    done
    return 1
}

junction_mc() { cat "$(mi50_dev)"/hwmon/hwmon*/temp2_input; }
vram_gb() { awk '{printf "%.1f", $1/1e9}' "$(mi50_dev)/mem_info_vram_used"; }

# Production flags with the model argument removed, so the candidate gets the same
# context/slot/predict budget the deployed model has.
prod_flags() {
    systemctl cat "$UNIT" | sed -n 's|^ExecStart=/[^ ]* ||p' | head -1 \
        | sed -E 's/(^| )(-hf|-m|--model|-hfr|--hf-repo) [^ ]+//g'
}

port() { prod_flags | grep -oE -- '--port [0-9]+' | awk '{print $2}'; }

served() {
    curl -sf "http://127.0.0.1:$(port)/v1/models" \
        | python3 -c 'import json,sys; print(*[m["id"] for m in json.load(sys.stdin)["data"]], sep="\n")' 2>/dev/null \
        || echo "(not answering)"
}

wait_up() {  # /health turns ok once the model is in VRAM
    local i
    for i in $(seq 1 600); do
        curl -sf "http://127.0.0.1:$(port)/health" >/dev/null 2>&1 && return 0
        systemctl is-active -q "$UNIT" || return 1
        sleep 1
    done
    return 1
}

cmd_restore() {
    [ -n "${IN_GUARD:-}" ] || systemctl stop "$GUARD.service" 2>/dev/null || true
    systemctl stop "$TIMER.timer" 2>/dev/null || true
    if [ -f "$DROPIN" ]; then
        rm -f "$DROPIN"
        rmdir --ignore-fail-on-non-empty "$(dirname "$DROPIN")" 2>/dev/null || true
        systemctl daemon-reload
        systemctl restart "$UNIT"
        wait_up || die "$UNIT did not come back up — see: journalctl -u $UNIT -n 50"
    fi
    echo "serving: $(served)"
}

cmd_guard() {
    local n=0 t
    echo "guard armed: cut at $((CUT_MC / 1000)) C x3"
    while sleep 1; do
        t=$(junction_mc) || continue
        if [ "$t" -ge "$CUT_MC" ]; then n=$((n + 1)); else n=0; fi
        if [ "$n" -ge 3 ]; then
            echo "CUT: junction $((t / 1000)) C for 3 reads — restoring production"
            IN_GUARD=1 /bin/bash "$SELF" restore
            exit 0
        fi
    done
}

cmd_start() {
    local model=${1:-} hours=${2:-3}
    [ -n "$model" ] || die "usage: $0 start <model.gguf> [hours]"
    [ -f "$model" ] || die "no such model: $model"
    [ -x "$SERVER_BIN" ] || die "no llama-server at $SERVER_BIN"
    [ ! -f "$DROPIN" ] || die "a trial is already up — run: $0 restore"
    mi50_dev >/dev/null || die "MI50 (1002:66a1) not found"

    local flags; flags=$(prod_flags)
    [ -n "$flags" ] || die "could not read the production flags from $UNIT"

    # Leftovers of an earlier trial would make systemd-run refuse the names below
    # after the candidate is already up — i.e. a trial without its guard.
    systemctl stop "$GUARD.service" "$TIMER.timer" 2>/dev/null || true
    systemctl reset-failed "$GUARD.service" "$TIMER.service" 2>/dev/null || true

    mkdir -p "$(dirname "$DROPIN")"
    printf '[Service]\nExecStart=\nExecStart=%s -m %s %s\n' "$SERVER_BIN" "$model" "$flags" > "$DROPIN"
    systemctl daemon-reload
    echo "starting: $SERVER_BIN -m $model $flags"
    systemctl restart "$UNIT"
    if ! wait_up; then
        echo "candidate failed to load — restoring production" >&2
        journalctl -u "$UNIT" -n 30 --no-pager >&2 || true
        cmd_restore
        exit 1
    fi

    systemd-run --quiet --collect --unit="$GUARD" /bin/bash "$SELF" guard
    systemd-run --quiet --collect --unit="$TIMER" --on-active="${hours}h" /bin/bash "$SELF" restore
    echo "serving: $(served)"
    echo "MI50 VRAM used: $(vram_gb) GB, junction $(( $(junction_mc) / 1000 )) C"
    echo "production returns by itself in ${hours}h, or now with: $0 restore"
}

cmd_status() {
    if [ -f "$DROPIN" ]; then echo "trial: up ($(sed -n 's/^ExecStart=\(.\+\)/\1/p' "$DROPIN"))"; else echo "trial: none — production"; fi
    echo "serving: $(served)"
    echo "MI50 VRAM used: $(vram_gb) GB, junction $(( $(junction_mc) / 1000 )) C"
    echo "guard: $(systemctl is-active "$GUARD.service" 2>/dev/null || true)"
    systemctl list-timers "$TIMER.timer" --no-pager 2>/dev/null | sed -n 2p || true
}

case "${1:-}" in
    start)   shift; cmd_start "$@" ;;
    restore) cmd_restore ;;
    guard)   cmd_guard ;;
    status)  cmd_status ;;
    *)       die "usage: $0 {start <model.gguf> [hours]|restore|status}" ;;
esac
