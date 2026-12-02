#!/usr/bin/env bash
# 在服务器现有镜像上启动临时容器，使用可见 GPU 和已安装的 psutil。
# 例：bash tools/test_punet_p2m_area.sh --output-dir experiments/punet_p2m_area0
# 六组测试追加 --noise-levels 0.01 0.02 0.03，预检追加 --dry-run。
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image_id="$(docker inspect --format '{{.Image}}' "${POINTGPT_CONTAINER:-pointgpt_dev}")"
psutil_dir=/home/sapi/miniconda3/envs/pointgpt/lib/python3.8/site-packages/psutil
test -d "$psutil_dir"

exec docker run --rm --gpus "device=${POINTGPT_GPU:-1}" --shm-size=2g \
  --mount type=bind,src=/home/sapi/zhy,dst=/home/sapi/zhy \
  --mount "type=bind,src=$psutil_dir,dst=/opt/conda/envs/pointgpt/lib/python3.8/site-packages/psutil,readonly" \
  --workdir "$repo_root" \
  "$image_id" /opt/conda/envs/pointgpt/bin/python tools/test_punet_p2m_area.py "$@"

