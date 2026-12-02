#!/usr/bin/env bash
# 在已激活的 pointgpt 环境中运行，可直接在 tmux / Docker 内执行。
# 例：bash tools/test_punet_p2m_area.sh --output-dir experiments/punet_p2m_area0
# 六组测试追加 --noise-levels 0.01 0.02 0.03，预检追加 --dry-run。
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
exec python tools/test_punet_p2m_area.py "$@"
