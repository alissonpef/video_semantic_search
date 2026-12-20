#!/bin/sh
# CPU images use the locked Torch release from the CPU wheel index.
set -eu
uv export --locked --no-dev --no-hashes --no-emit-project -o /tmp/req.txt
if [ "${TORCH_BACKEND:-cpu}" = "cpu" ]; then
  TORCH_VER=$(grep -E '^torch==' /tmp/req.txt | head -1 | sed -E 's/^torch==([^ ;]+).*/\1/')
  TV_VER=$(grep -E '^torchvision==' /tmp/req.txt | head -1 | sed -E 's/^torchvision==([^ ;]+).*/\1/')
  uv pip install --no-cache --no-deps "torch==${TORCH_VER}" "torchvision==${TV_VER}" \
    --index-url https://download.pytorch.org/whl/cpu
  grep -vE '^(torch==|torchvision==|nvidia-|triton|cuda-)' /tmp/req.txt > /tmp/req.notorch.txt
  uv pip install --no-cache --no-deps -r /tmp/req.notorch.txt
else
  uv pip install --no-cache --no-deps -r /tmp/req.txt
fi
rm -f /tmp/req.txt /tmp/req.notorch.txt
