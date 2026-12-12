#!/usr/bin/env bash
# ============================================================================
#  Cyperstereo Linux Host UVC / USB3 Pre-flight & Drop-Cause Diagnostic Script
# ============================================================================
# Quickly identifies the most common host-side causes of high-bandwidth UVC
# camera frame drops (e.g. 2560x1024@30 YUYV, ~150 MB/s avg / ~276 MB/s burst):
#   1. Stock Linux kernel UVC_URBS=5 (~140 KB / ~0.5 ms jitter buffer)
#   2. Broken CMA (CONFIG_MIGRATION unset -> cma_alloc ret: -38 / slow STREAMON)
#   3. USB 2.0 link downgrade (480M instead of 5000M SuperSpeed)
#   4. PREEMPT_RT + unpinned xHCI IRQ / missing RT priority (CAP_SYS_NICE)
#   5. uvcvideo.nodrop=0 hiding partial/short frames in kernel space
#
# Usage:
#   sudo bash scripts/check_uvc_host.sh [/dev/video0]
# ============================================================================
set -u

DEV="${1:-/dev/video0}"
NODE="$(basename "$DEV")"
SYS_V4L="/sys/class/video4linux/$NODE"

WARNS=0
warn() {
  echo "  [WARN] $*"
  WARNS=$((WARNS + 1))
}
ok() {
  echo "  [ OK ] $*"
}
info() {
  echo "  [INFO] $*"
}

echo "========================================================================"
echo " Cyperstereo Linux Host UVC Diagnostic  ($(date '+%Y-%m-%d %H:%M:%S'))"
echo "========================================================================"

echo ""
echo "[1] Kernel & PREEMPT_RT"
KREL="$(uname -r)"
KVER="$(uname -v)"
info "Kernel: $KREL  $KVER"
if echo "$KVER $(cat /proc/version 2>/dev/null)" | grep -q "PREEMPT_RT"; then
  warn "PREEMPT_RT kernel detected: xHCI IRQ runs threaded and uvcvideo kworkers run SCHED_OTHER -> stock UVC_URBS=5 (~0.5 ms) is highly prone to drops under load."
else
  ok "Non-PREEMPT_RT kernel"
fi

echo ""
echo "[2] Video Device, USB Speed & Bound UVC Driver ($DEV)"
DRV=""
if [ ! -e "$SYS_V4L" ]; then
  warn "$DEV not found under $SYS_V4L (pass another node as arg1 if needed)"
else
  if [ -L "$SYS_V4L/device/driver" ]; then
    DRV="$(basename "$(readlink -f "$SYS_V4L/device/driver")")"
  fi
  SPEED="$(cat "$SYS_V4L/device/../speed" 2>/dev/null || echo unknown)"
  VID="$(cat "$SYS_V4L/device/../idVendor" 2>/dev/null || echo unknown)"
  PID="$(cat "$SYS_V4L/device/../idProduct" 2>/dev/null || echo unknown)"
  SERIAL="$(cat "$SYS_V4L/device/../serial" 2>/dev/null || echo '')"
  info "USB device: ${VID}:${PID}  serial='${SERIAL}'  speed=${SPEED}M  driver=${DRV:-unknown}"

  if [ "$SPEED" != "5000" ] && [ "$SPEED" != "10000" ] && [ "$SPEED" != "unknown" ]; then
    warn "USB link speed is ${SPEED}M (expected 5000M SuperSpeed). Check USB 3.0 port/cable!"
  elif [ "$SPEED" = "5000" ] || [ "$SPEED" = "10000" ]; then
    ok "USB SuperSpeed link (${SPEED}M)"
  fi

  if [ -n "$DRV" ]; then
    MOD_DIR="/sys/module/$DRV"
    if [ -f "$MOD_DIR/initstate" ]; then
      MODE="module ($(cat "$MOD_DIR/initstate"))"
    else
      MODE="built-in"
    fi
    NODROP="$(cat "$MOD_DIR/parameters/nodrop" 2>/dev/null || echo unknown)"
    URBS_PARAM="$(cat "$MOD_DIR/parameters/urbs" 2>/dev/null || cat "$MOD_DIR/parameters/uvc_urbs" 2>/dev/null || echo '')"
    info "Driver '$DRV': $MODE, nodrop=$NODROP${URBS_PARAM:+, urbs=$URBS_PARAM}"

    if [ "$NODROP" = "0" ] || [ "$NODROP" = "N" ]; then
      info "uvcvideo.nodrop=0: kernel silently drops short frames. Set nodrop=1 to surface [v4l2] BAD FRAME logs during diagnosis."
    fi

    if [ -n "$URBS_PARAM" ] && [ "$URBS_PARAM" -ge 64 ] 2>/dev/null; then
      ok "UVC_URBS=$URBS_PARAM (via sysfs)"
    elif [ "$DRV" != "uvcvideo" ]; then
      ok "Patched/replacement UVC driver '$DRV' is bound"
    else
      # Try to detect UVC_URBS if uvcvideo is a loadable .ko and objdump exists
      KO_FILE="$(modinfo -n uvcvideo 2>/dev/null || true)"
      if [ -n "$KO_FILE" ] && [ -f "$KO_FILE" ] && command -v objdump >/dev/null 2>&1; then
        info "uvcvideo module file: $KO_FILE"
      fi
      warn "Standard 'uvcvideo' ($MODE) is bound; stock Linux default is UVC_URBS=5 (~140 KB / ~0.5 ms jitter buffer). If you see short frames (missing N*28656B), frame gaps, or [fx3-stats] anomaly+ under load, raise UVC_URBS to 64~256 (kernel rebuild or uvcvideo_256.ko)."
    fi
  fi
fi

echo ""
echo "[3] CMA / CONFIG_MIGRATION & dmesg UVC/CMA Errors"
if [ -r /proc/config.gz ]; then
  CMA_ON="$(zcat /proc/config.gz | grep -E '^CONFIG_CMA=y$' || true)"
  MIG_ON="$(zcat /proc/config.gz | grep -E '^CONFIG_MIGRATION=y$' || true)"
  UVC_CFG="$(zcat /proc/config.gz | grep -E '^CONFIG_USB_VIDEO_CLASS=' || true)"
  info "/proc/config.gz: ${UVC_CFG:-unknown}  CMA=${CMA_ON:+y}${CMA_ON:-n}  MIGRATION=${MIG_ON:+y}${MIG_ON:-n}"
  if [ -n "$CMA_ON" ] && [ -z "$MIG_ON" ]; then
    warn "CONFIG_CMA=y but CONFIG_MIGRATION is NOT set -> dma_alloc_noncontiguous() triggers cma_alloc ret: -38 on every URB buffer, slowing STREAMON (with UVC_URBS=256 this can stall STREAMON ~1 s and wedge FX3!)."
  else
    ok "CMA / MIGRATION kernel config looks consistent"
  fi
else
  info "/proc/config.gz not available"
fi

if dmesg >/dev/null 2>&1; then
  CMA_ERRS="$(dmesg | grep -c 'cma_alloc.*ret: -38' || true)"
  if [ "$CMA_ERRS" -gt 0 ]; then
    warn "Found $CMA_ERRS 'cma_alloc ... ret: -38' lines in dmesg!"
  else
    ok "No cma_alloc ret: -38 errors in dmesg"
  fi
  UVC_LOG="$(dmesg | grep -E 'uvcvideo_256|allocated [0-9]+ URB' | tail -n 5 || true)"
  if [ -n "$UVC_LOG" ]; then
    info "Recent UVC URB allocation logs:"
    echo "$UVC_LOG" | sed 's/^/         /'
  fi
  EPROTO_CNT="$(dmesg | grep -c 'Non-zero status (-71)' || true)"
  if [ "$EPROTO_CNT" -gt 0 ]; then
    info "dmesg contains $EPROTO_CNT 'Non-zero status (-71)' lines (a single -71 at STREAMOFF is normal; bursts mid-stream indicate USB link/EPROTO issues)."
  fi
else
  info "dmesg requires root privileges (run with sudo for full dmesg check)"
fi

echo ""
echo "[4] Real-time Scheduling & xHCI IRQ Affinity"
RT_LIMIT="$(sysctl -n kernel.sched_rt_runtime_us 2>/dev/null || echo unknown)"
info "kernel.sched_rt_runtime_us=$RT_LIMIT  ulimit -r=$(ulimit -r 2>/dev/null || echo unknown)"
if [ "$RT_LIMIT" = "950000" ]; then
  info "RT throttling active at 950ms/1s (set kernel.sched_rt_runtime_us=-1 for dedicated capture boards)."
fi
if [ -r /proc/interrupts ]; then
  XHCI_LINES="$(grep -i 'xhci' /proc/interrupts | head -n 6 || true)"
  if [ -n "$XHCI_LINES" ]; then
    info "xHCI IRQs in /proc/interrupts:"
    while IFS= read -r line; do
      irq="$(echo "$line" | awk -F: '{gsub(/ /,"",$1); print $1}')"
      aff="$(cat "/proc/irq/$irq/smp_affinity_list" 2>/dev/null || echo '?')"
      echo "         IRQ $irq (affinity=$aff): $(echo "$line" | awk '{print $NF}')"
    done <<< "$XHCI_LINES"
  fi
fi

echo ""
echo "========================================================================"
if [ "$WARNS" -eq 0 ]; then
  echo " RESULT: PASS (0 warnings)"
else
  echo " RESULT: $WARNS warning(s) found - review [WARN] lines above"
fi
echo "========================================================================"
