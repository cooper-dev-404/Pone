#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root="$(python3 -c 'from agent.config import agent_home; print(agent_home() / "matte")')"
mkdir -p "$root"
python3 -m venv "$root/venv"
"$root/venv/bin/python" -m pip install 'numpy>=1.26,<3' 'pillow>=10,<13' 'onnxruntime>=1.19,<2'
echo '下载 IS-Net 通用前景模型，约 171 MiB。图片只在本机分割。'
tmp="$(mktemp "$root/isnet.XXXXXX")"
trap 'unlink "$tmp" 2>/dev/null || true' EXIT
curl --fail --location --show-error --retry 2 --output "$tmp" \
    https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx
echo "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a  $tmp" | shasum -a 256 -c -
mv -f "$tmp" "$root/isnet.onnx"
echo '已启用本地 IS-Net。下次抠图即生效。'
