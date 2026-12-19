#!/usr/bin/env bash
# 在 Colab（CPU 节点与 GPU 节点通用）上一键初始化 #85 全模态自回放 CE + 同输入在线 OPD 的运行环境与本地数据包。
# 每一步完成后在 $WORK_DIR/.setup_t85/ 下写入标记，同一会话重复运行时跳过已完成步骤；
# 换了新的 Colab 会话（本地磁盘清空）后重新执行即可。用法见 pipeline/colab/README.md 第 9.2 节。
#
# 环境变量：
#   DRIVE_DIR            必填。Google Drive 上本项目的目录，含 wheels/、wheels-vllm/ 与 upload/
#   WORK_DIR             工作目录，默认 /content/work：虚拟环境 envs/mllm-train、envs/mllm-vllm 与幂等标记 .setup_t85 都在这里
#   T85_DRIVE            Drive 上 #85 数据包目录，默认 $DRIVE_DIR/upload/t85
#   T85_LOCAL            本地 SSD 解包目标目录，默认 /content/t85
#   MODEL_NAME           融合模型目录名，默认 qwen3.5-2b-mllm，从 $DRIVE_DIR/upload/ 复制到仓库根目录下
#   T85_ONLY             可选，逗号分隔解包项（ce_audio,ce_av,opd_pool,eval_av_180），传给 t85_bundle.py unpack --only
#   T85_VERIFY_CHECKSUM  是否在解包前校验 checksums.json，默认 1；设为 0 时跳过 --verify-checksum
#   T85_DECODE_SAMPLES   解包与核验时每类媒体抽样解码的条数，默认 8
#   T85_RUN_VERIFY       解包后是否执行 t85_bundle.py verify-local（含六模态 AutoProcessor 1.0s 锚点前向自检），默认 1
#   UNPACK_T88_EVAL      是否顺带从 $T88_DRIVE 解包 eval_mm,eval_fleurs 到 $T88_EVAL_LOCAL（约 3.0 GB）；
#                        未设置时若 $T88_DRIVE 存在则默认 1，否则默认 0
#   T88_DRIVE            Drive 上 #88 评测包目录，默认 $DRIVE_DIR/upload/t88
#   T88_EVAL_LOCAL       本地评测集解包目录，默认 /content/t88_eval
#   TORCH_INDEX          PyTorch 安装包索引，默认 https://download.pytorch.org/whl/cu130
#   SKIP_PACKING_WHEELS  设为 1 时强制跳过 packing wheels；未设置时自动检测，CPU 节点自动跳过
#   INSTALL_EVAL_DEPS    是否在 mllm-train 中补齐 Speech-IFEval / IFEval 规则打分依赖（langdetect、nltk>=3.9.1
#                        与 punkt_tab / punkt），默认 1；设为 0 时跳过
#   INSTALL_VLLM         是否建立原生 vLLM 推理环境 $WORK_DIR/envs/mllm-vllm；未设置时 GPU 节点默认 1，CPU 节点默认 0
set -euo pipefail
: "${DRIVE_DIR:?请设置 DRIVE_DIR（Google Drive 上本项目的目录）}"

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
work="${WORK_DIR:-/content/work}"
upload="$DRIVE_DIR/upload"
wheels="$DRIVE_DIR/wheels"
vllm_wheels="$DRIVE_DIR/wheels-vllm"
t85_drive="${T85_DRIVE:-$upload/t85}"
t85_local="${T85_LOCAL:-/content/t85}"
t88_drive="${T88_DRIVE:-$upload/t88}"
t88_eval_local="${T88_EVAL_LOCAL:-/content/t88_eval}"
model="${MODEL_NAME:-qwen3.5-2b-mllm}"
t85_only="${T85_ONLY:-}"
t85_verify_checksum="${T85_VERIFY_CHECKSUM:-1}"
t85_decode_samples="${T85_DECODE_SAMPLES:-8}"
t85_run_verify="${T85_RUN_VERIFY:-1}"
unpack_t88_eval="${UNPACK_T88_EVAL:-}"
torch_index="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
skip_packing_wheels="${SKIP_PACKING_WHEELS:-}"
install_eval_deps="${INSTALL_EVAL_DEPS:-1}"
install_vllm="${INSTALL_VLLM:-}"

if [ -z "$install_vllm" ]; then
  if nvidia-smi >/dev/null 2>&1; then
    install_vllm="1"
  else
    install_vllm="0"
  fi
fi

if [ -z "$unpack_t88_eval" ]; then
  if [ -d "$t88_drive" ]; then
    unpack_t88_eval="1"
  else
    unpack_t88_eval="0"
  fi
fi

venv="$work/envs/mllm-train"
requirements="$repo/pipeline/colab/requirements-train.txt"
vllm_venv="$work/envs/mllm-vllm"
vllm_requirements="$repo/pipeline/colab/requirements-vllm.txt"
model_dir="$repo/$model"
marks="$work/.setup_t85"
mkdir -p "$work" "$marks"

step() { echo "== $(date '+%H:%M:%S') $*"; }
done_before() { [ -f "$marks/$1" ]; }
mark() { touch "$marks/$1"; }

has_libavcodec() {
  local ldconfig_bin=""
  ldconfig_bin="$(command -v ldconfig || true)"
  if [ -z "$ldconfig_bin" ] && [ -x /sbin/ldconfig ]; then
    ldconfig_bin="/sbin/ldconfig"
  fi
  [ -n "$ldconfig_bin" ] && "$ldconfig_bin" -p 2>/dev/null | grep -q 'libavcodec\.so'
}

is_python_313() {
  local py_bin="$1"
  [ -x "$py_bin" ] && "$py_bin" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 13) else 1)' 2>/dev/null
}

# 1. torchcodec / 音频解码依赖系统 FFmpeg（libavcodec.so），pigz 加速多线程解压 .tar.gz
need_apt=()
if ! has_libavcodec || ! command -v ffmpeg >/dev/null 2>&1; then
  need_apt+=(ffmpeg)
fi
if ! command -v pigz >/dev/null 2>&1; then
  need_apt+=(pigz)
fi
if [ "${#need_apt[@]}" -gt 0 ]; then
  step "安装系统工具：${need_apt[*]}"
  apt-get update -q && apt-get install -y -q "${need_apt[@]}"
fi

# 2. 建立或恢复 $WORK_DIR/envs/mllm-train：复用 $DRIVE_DIR/wheels/ 与 requirements-train.txt（固定 Python 3.13）
req_hash="$(sha256sum "$requirements" | cut -d ' ' -f 1)"
if [ "$(cat "$marks/venv" 2>/dev/null || true)" != "$req_hash" ] || [ ! -x "$venv/bin/python" ]; then
  command -v uv >/dev/null 2>&1 || python3 -m pip install -q uv
  if ! done_before venv || ! is_python_313 "$venv/bin/python"; then
    if is_python_313 "$venv/bin/python"; then
      step "复用已有 Python 3.13 虚拟环境 $venv"
    else
      rm -rf "$venv"
      sys_py="$(command -v python3 || true)"
      if [ -n "$sys_py" ] && is_python_313 "$sys_py"; then
        step "建立虚拟环境 $venv（使用系统 Python 3.13：$sys_py）"
        uv venv --seed --python "$sys_py" "$venv"
      else
        step "建立虚拟环境 $venv（使用 uv 指定 Python 3.13 以复用 cp313 轮子缓存）"
        uv venv --seed --python 3.13 "$venv"
      fi
    fi
  fi
  mkdir -p "$wheels"
  if [ "$(cat "$wheels/.complete" 2>/dev/null || true)" != "$req_hash" ]; then
    step "下载缺少的安装包到 $wheels"
    "$venv/bin/python" -m pip wheel --wheel-dir "$wheels" --find-links "$wheels" \
      --extra-index-url "$torch_index" -r "$requirements"
    echo "$req_hash" > "$wheels/.complete"
  fi
  sed 's|^mm-assistant-mask @ .*|mm-assistant-mask|' "$requirements" > "$work/requirements-offline.txt"
  step "从缓存安装到 $venv"
  "$venv/bin/python" -m pip install --no-index --find-links "$wheels" -r "$work/requirements-offline.txt"
  echo "$req_hash" > "$marks/venv"
fi

# 2b. 补齐 Speech-IFEval / IFEval 规则打分依赖（langdetect、nltk>=3.9.1 及 punkt_tab / punkt）
if [ "$install_eval_deps" = "1" ]; then
  if ! "$venv/bin/python" -c "import langdetect, nltk; nltk.data.find('tokenizers/punkt_tab'); nltk.data.find('tokenizers/punkt')" >/dev/null 2>&1; then
    step "安装 Speech-IFEval / IFEval 规则打分依赖（langdetect、nltk>=3.9.1 与 punkt_tab / punkt）"
    "$venv/bin/python" -m pip install -q --find-links "$wheels" langdetect "nltk>=3.9.1"
    "$venv/bin/python" -c "import nltk; nltk.download('punkt_tab', quiet = True); nltk.download('punkt', quiet = True)"
  fi
  "$venv/bin/python" -c "import langdetect, nltk; nltk.data.find('tokenizers/punkt_tab'); nltk.data.find('tokenizers/punkt')"
  mark eval_deps
else
  step "已设置 INSTALL_EVAL_DEPS=$install_eval_deps，跳过评测规则打分依赖安装"
fi

# 3. 仅在有 GPU 且未设 SKIP_PACKING_WHEELS=1 且存在 wheels/packing/*.whl 时安装并验证 packing wheels
packing_wheels="$wheels/packing"
if [ "$skip_packing_wheels" = "1" ]; then
  step "已设置 SKIP_PACKING_WHEELS=1，跳过 packing wheels（flash_attn_2_cuda / causal_conv1d_cuda）"
elif ! nvidia-smi >/dev/null 2>&1; then
  step "当前为 CPU 节点（未检测到 GPU），自动跳过 packing wheels（flash_attn_2_cuda / causal_conv1d_cuda）"
elif ! compgen -G "$packing_wheels/*.whl" > /dev/null; then
  step "未找到 $packing_wheels/*.whl，跳过 packing wheels 安装"
elif ! done_before packing; then
  step "安装拼接批次用的 flash-attn、causal-conv1d"
  "$venv/bin/python" -m pip install --no-index --no-deps "$packing_wheels"/*.whl
  "$venv/bin/python" -c "import torch, causal_conv1d_cuda, flash_attn_2_cuda"
  mark packing
fi

# 3b. GPU 节点建立或恢复原生 vLLM 虚拟环境 $WORK_DIR/envs/mllm-vllm（Python 3.13）
if [ "$install_vllm" = "1" ]; then
  vllm_req_hash="$(sha256sum "$vllm_requirements" | cut -d ' ' -f 1)"
  if [ "$(cat "$marks/vllm" 2>/dev/null || true)" != "$vllm_req_hash" ] || [ ! -x "$vllm_venv/bin/python" ]; then
    command -v uv >/dev/null 2>&1 || python3 -m pip install -q uv
    if is_python_313 "$vllm_venv/bin/python"; then
      step "复用已有 Python 3.13 vLLM 虚拟环境 $vllm_venv"
    else
      rm -rf "$vllm_venv"
      sys_py="$(command -v python3 || true)"
      if [ -n "$sys_py" ] && is_python_313 "$sys_py"; then
        step "建立 vLLM 虚拟环境 $vllm_venv（使用系统 Python 3.13：$sys_py）"
        uv venv --seed --python "$sys_py" "$vllm_venv"
      else
        step "建立 vLLM 虚拟环境 $vllm_venv（使用 uv 指定 Python 3.13 以复用 cp313 轮子缓存）"
        uv venv --seed --python 3.13 "$vllm_venv"
      fi
    fi
    mkdir -p "$vllm_wheels"
    step "优先从 $vllm_wheels 离线安装 vLLM 环境（$vllm_requirements）"
    if ! "$vllm_venv/bin/python" -m pip install --no-index --find-links "$vllm_wheels" -r "$vllm_requirements"; then
      step "离线缓存缺少部分 vLLM 依赖，改为优先缓存并在线补装"
      "$vllm_venv/bin/python" -m pip install --find-links "$vllm_wheels" -r "$vllm_requirements"
    fi
    step "优先从 $wheels 补充多模态推理依赖（soundfile、pillow、numpy、einops、OpenCC）"
    if ! "$vllm_venv/bin/python" -m pip install --no-index --find-links "$wheels" --find-links "$vllm_wheels" \
      soundfile pillow numpy einops OpenCC; then
      step "离线缓存缺少部分多模态推理依赖，改为优先缓存并在线补装"
      "$vllm_venv/bin/python" -m pip install --find-links "$wheels" --find-links "$vllm_wheels" \
        soundfile pillow numpy einops OpenCC
    fi
    step "验证 vLLM 虚拟环境可导入（vllm、transformers、soundfile）"
    "$vllm_venv/bin/python" -c "import vllm, transformers, soundfile; print(f'vLLM {vllm.__version__}，transformers {transformers.__version__}，soundfile {soundfile.__version__}')"
    echo "$vllm_req_hash" > "$marks/vllm"
  else
    step "vLLM 虚拟环境 $vllm_venv 已就绪，跳过重复安装"
  fi
else
  step "当前跳过 vLLM 虚拟环境安装（INSTALL_VLLM=$install_vllm）"
fi

# 4. 复制融合模型目录到仓库根目录（尚未复制时），并每次检查与修正分词器（#77）
if [ "$(cat "$marks/model" 2>/dev/null || true)" != "$model" ] || [ ! -f "$model_dir/tokenizer_config.json" ]; then
  if [ -f "$model_dir/config.json" ] && [ -f "$model_dir/tokenizer_config.json" ]; then
    step "模型目录 $model_dir 已存在，跳过复制"
  else
    if [ ! -d "$upload/$model" ]; then
      echo "错误：未找到模型目录 $upload/$model" >&2
      exit 1
    fi
    step "复制模型 $model 到 $model_dir"
    rm -rf "$model_dir.tmp"
    cp -r "$upload/$model" "$model_dir.tmp"
    rm -rf "$model_dir"
    mv "$model_dir.tmp" "$model_dir"
  fi
  echo "$model" > "$marks/model"
fi
step "检查分词器 $model"
(cd "$repo" && CUDA_VISIBLE_DEVICES="" "$venv/bin/python" -m pipeline.tokenizer_fix "$model_dir" --verify)

# 5. 解包 #85 数据集到本地 SSD、重写全部清单与音视频元数据路径、同步 #87 音频锚点代码并抽样解码校验
unpack_sig="${t85_drive}|${t85_local}|${t85_only}|${model}|${t85_verify_checksum}|${t85_decode_samples}"
if [ "$(cat "$marks/unpack_t85" 2>/dev/null || true)" != "$unpack_sig" ] || [ ! -f "$t85_local/unpack_summary.json" ]; then
  if [ ! -d "$t85_drive" ]; then
    echo "错误：未找到 #85 数据包目录 $t85_drive" >&2
    exit 1
  fi
  step "解包 #85 数据包到 $t85_local"
  unpack_args=(
    --src-dir "$t85_drive"
    --dest "$t85_local"
    --sync-model-dir "$model_dir"
    --verify-decode-samples "$t85_decode_samples"
  )
  if [ "$t85_verify_checksum" != "0" ]; then
    unpack_args+=(--verify-checksum)
  fi
  if [ -n "$t85_only" ]; then
    unpack_args+=(--only "$t85_only")
  fi
  (cd "$repo" && CUDA_VISIBLE_DEVICES="" "$venv/bin/python" -m pipeline.colab.t85_bundle unpack "${unpack_args[@]}")
  echo "$unpack_sig" > "$marks/unpack_t85"
else
  step "已解包 #85 数据包（$t85_local/unpack_summary.json），跳过重复解包"
fi

# 5b. 可选顺带解包 #88 公共评测包（eval_mm,eval_fleurs，约 3.0 GB）到 $T88_EVAL_LOCAL
if [ "$unpack_t88_eval" = "1" ]; then
  t88_eval_sig="${t88_drive}|${t88_eval_local}|eval_mm,eval_fleurs|${t85_verify_checksum}"
  if [ "$(cat "$marks/unpack_t88_eval" 2>/dev/null || true)" != "$t88_eval_sig" ] || [ ! -f "$t88_eval_local/unpack_summary.json" ]; then
    step "解包 #88 公共评测集（eval_mm,eval_fleurs）到 $t88_eval_local"
    t88_args=(
      --src-dir "$t88_drive"
      --dest "$t88_eval_local"
      --only "eval_mm,eval_fleurs"
      --verify-decode-samples "$t85_decode_samples"
    )
    if [ "$t85_verify_checksum" != "0" ]; then
      t88_args+=(--verify-checksum)
    fi
    (cd "$repo" && CUDA_VISIBLE_DEVICES="" "$venv/bin/python" -m pipeline.colab.t88_bundle unpack "${t88_args[@]}")
    echo "$t88_eval_sig" > "$marks/unpack_t88_eval"
  else
    step "已解包 #88 公共评测集（$t88_eval_local/unpack_summary.json），跳过重复解包"
  fi
fi

# 6. 按开关执行纯 CPU 本地核验（零宿主路径残留、全部媒体存在、六模态 AutoProcessor 1.0s 锚点前向自检）
if [ "$t85_run_verify" = "1" ]; then
  step "核验本地解包目录 $t85_local（含六模态 AutoProcessor 1.0s 时间锚点前向自检）"
  (cd "$repo" && CUDA_VISIBLE_DEVICES="" "$venv/bin/python" -m pipeline.colab.t85_bundle verify-local \
    --dest "$t85_local" \
    --model-dir "$model_dir" \
    --verify-decode-samples "$t85_decode_samples")
else
  step "已设置 T85_RUN_VERIFY=$t85_run_verify，跳过 verify-local"
fi

# 7. 打印环境自检摘要与 ready_paths
step "完成"
T85_SUMMARY_PATH="$t85_local/unpack_summary.json" T88_EVAL_SUMMARY_PATH="$t88_eval_local/unpack_summary.json" "$venv/bin/python" - <<'PY'
import json
import os
import sys
from pathlib import Path

import torch
import torchcodec
import transformers

print(
    f"Python {sys.version.split()[0]}，torch {torch.__version__}，"
    f"torchcodec {torchcodec.__version__}，transformers {transformers.__version__}"
)
if torch.cuda.is_available():
    properties = torch.cuda.get_device_properties(device = 0)
    print(f"CUDA 可用：GPU {properties.name}，{properties.total_memory / 2 ** 30:.0f} GB")
else:
    print("CUDA 不可用（当前为 CPU 运行时）")

for label, env_key in (("t85_ready_paths", "T85_SUMMARY_PATH"), ("t88_eval_ready_paths", "T88_EVAL_SUMMARY_PATH")):
    summary_path = Path(os.environ.get(env_key, ""))
    if summary_path.is_file():
        summary = json.loads(s = summary_path.read_text(encoding = "utf-8"))
        print(f"{label}:")
        print(json.dumps(obj = summary.get("ready_paths", {}), ensure_ascii = False, indent = 2))
PY
if [ -x "$vllm_venv/bin/python" ]; then
  echo "VLLM_PY=$vllm_venv/bin/python"
fi
df -h / | tail -1
