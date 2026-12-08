#!/usr/bin/env bash
# HFMA2 专家内核开关（只在 Qwen4-35B-A3B / IQ4_XS 上有效，预填 +3.3%~+3.7%）
#
#   sudo bash switch-hfma2.sh on      切到 HFMA2 引擎（build-hfma2 + STRATA_PF_HFMA2=1）
#   sudo bash switch-hfma2.sh off     回滚到官方源码引擎（build-q4lite）
#   sudo bash switch-hfma2.sh status  只查看当前指向
#
# 前提：/home/yu/src/Strata-0.2.27/build-hfma2/strata 已存在（自编，含 HFMA2 内核 + 类型白名单 ty==23）。
# 回滚代价：一次 systemctl restart（约 27-30 秒）。
set -euo pipefail

UNIT=/etc/systemd/system/strata-qwen4.service
Q4L=/home/yu/src/Strata-0.2.27/build-q4lite/strata
HF2=/home/yu/src/Strata-0.2.27/build-hfma2/strata
STAMP=$(date +%Y%m%d-%H%M%S)

need_root() { [ "$(id -u)" = 0 ] || { echo "需要 root" >&2; exit 1; }; }

case "${1:-status}" in
  on)
    need_root
    [ -x "$HF2" ] || { echo "找不到 $HF2" >&2; exit 1; }
    cp -a "$UNIT" "$UNIT.bak-before-hfma2-$STAMP"
    sed -i "s|$Q4L|$HF2|" "$UNIT"
    grep -q '^Environment=STRATA_PF_HFMA2=1' "$UNIT" || \
      sed -i "/^\[Service\]/a Environment=STRATA_PF_HFMA2=1" "$UNIT"
    systemctl daemon-reload && systemctl restart strata-qwen4
    for i in $(seq 1 60); do
      [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] && break
      sleep 3
    done
    echo "已切到 HFMA2；8080=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)"
    echo "备份: $UNIT.bak-before-hfma2-$STAMP"
    echo "回滚: bash $0 off   （或 cp -a $UNIT.bak-before-hfma2-$STAMP $UNIT && systemctl daemon-reload && systemctl restart strata-qwen4）"
    ;;
  off)
    need_root
    cp -a "$UNIT" "$UNIT.bak-before-hfma2-off-$STAMP"
    sed -i "s|$HF2|$Q4L|" "$UNIT"
    sed -i '/^Environment=STRATA_PF_HFMA2=1$/d' "$UNIT"
    systemctl daemon-reload && systemctl restart strata-qwen4
    for i in $(seq 1 60); do
      [ "$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)" = 200 ] && break
      sleep 3
    done
    echo "已回滚到 build-q4lite；8080=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)"
    ;;
  status)
    echo "ExecStart: $(grep -m1 '^ExecStart=' "$UNIT" || true)"
    echo "HFMA2 env: $(grep -m1 'STRATA_PF_HFMA2' "$UNIT" || echo '（未设）')"
    echo "8080=$(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)"
    ;;
  *)
    echo "用法: bash $0 {on|off|status}" >&2; exit 2;;
esac
