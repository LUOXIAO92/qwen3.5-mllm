"""#71 C 组第一轮的本机评测：六个全量微调运行和参考模型的全部评测在本机 RTX 5090（32 GB）上夜间进行。

用户 2026-11-23 决定：Colab 只训练（C71_TRAIN_ONLY=1），评测在本机做。评测项目、命令和设置一律取自 Colab 驱动程序
pipeline/colab/c_runs.py 的 eval_items（同一份代码），这里只换成本机的路径，另做下面几处本机的调整：

- python：读音频的两项（fleurs 即 run_eval，probe 即 instruct_probe）要 soundfile，用 --py-audio（默认
  <工作目录>/envs/mllm-eval）；纯文本的四项（lm_ppl、lm_kl、replay_gap、think_check）用 --py-text（默认 envs/mllm-train，有
  flash-linear-attention 与 mm_assistant_mask，#70 参考模型的 teacher 对数概率也是在这个环境里算的）。本机没有同时装
  这两样的环境；Colab 的训练环境两样都有。envs/mllm-eval 里线性注意力用 transformers 的 PyTorch 实现，数值与 fla
  内核有极小的差别，C 组各运行都在本机用同样的环境评测，彼此可以直接比较。
- 显存：think_check 一批 200 条生成到 16,384 个新 token 约需 52–71 GiB，加 --fit-memory 后按剩余显存分批（5090 上 3 批、
  每批 67 条，见 think_check.py 开头「显存」）。其余各项的批大小在 32 GB 内放得下，保持不变：fleurs 一批 48 条峰值约
  10 GiB（T54 实测），lm_ppl 一批 32 条最长的一批（菲律宾语）词表输出约 11 GB，replay_gap 每批 32,768 个 token（#70 的
  teacher 在本机用 65,536 个 token 一批）。所有子进程设 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True，减少反复
  拼接 KV 缓存造成的显存碎片。
- KL散度（lm_kl，任务 #80，用户 2026-12-08 决定）：不在 c_runs.eval_items 中，本机只对训练后的运行加这一项（kl_item），
  在 replay 评测集与 FLEURS test 原文上算参考模型到训练后模型的全词表 KL散度，只用 transformers（HF_ONLY_ITEMS）。
- 顺序：默认按评测项目排列（--order item）：先对参考模型和全部运行做回放差距与困惑度（几分钟一项），再做 FLEURS、探针，
  最后做最费时的思考检查；一晚做不完时，已完成的部分在各运行之间可以直接比较。--order run 与 Colab 相同，一个运行做完
  全部项目再做下一个，最后做参考模型。

思考检查的注意力实现：用户 2026-11-23 决定语言模型的全注意力层一律用 FlashAttention-2（c_runs.THINK_ATTENTION，命令中的
--attn-implementation），六个运行与参考模型相同，比较才公平。--think-attention auto（默认）时，驱动程序在开始评测之前先做
一次冒烟比较（think_check --smoke，参考模型，约 5 分钟，结果在 <输出目录>/think_smoke/）：sdpa 与 flash_attention_2 在
同样的左填充提问上逐步比较分布，一致时全部思考检查用 flash_attention_2，不一致、flash_attention_2 不能运行或比较本身失败时
全部用 sdpa，并写进 driver.log 与 status.json 的 think_attention。已经有思考检查结果时沿用它们所用的实现，不再比较，同一组
结果始终来自同一种实现；summary.md 列出每个模型实际所用的实现（think_check 出错时会自行改用 sdpa）。--think-attention
flash_attention_2 或 sdpa 直接指定，不做冒烟比较。

下载（用户从 Google Drive 下载，保持 Drive 上的目录结构）：每个运行 <名称> = v2b-2b-cpt77-<c0|c-free_raw|c-free_chat|
c-cont_raw|c-cont_chat|c-mix>，Drive 上的 runs/<名称>/ 对应本机的 <运行目录>/<名称>/（--runs-root，默认环境变量
C71_RUNS_ROOT，再没有时为 <工作目录>/data/T71c/runs）。用户把运行放在 F 盘（WSL 中的 9P 挂载），读取比本机盘慢：
实测顺序读约 150 MB/s，每项评测载入 3.76 GB 的语言模型约 25 秒，已计入时间估计：

- 必需：checkpoint-0030000/language_model.safetensors（约 3.76 GB）、checkpoint-0030000/projector.safetensors；
- 汇总用（缺少时表中留空）：checkpoint-0030000/projector.json、train_config.json（读 projector 的起点）、
  train_log.jsonl（训练损失、回放比例与梯度份额）、eval_log.jsonl（dev 损失）、replay_log.jsonl（C0 没有）。
  trainer_state.pt（约 22.6 GB）不下载。

驱动程序启动时检查哪些运行的两个必需文件齐全（按 safetensors 文件头核对文件长度，下载到一半的文件算缺少），只评测齐全
的运行；每做完一种评测项目重新检查一次，中途下载完成的运行在后面的项目中补上，前面的项目下次运行驱动程序时补做。

检查点的选择（#79）：--runs 中的运行默认评测第 30,000 步的检查点（上面的 checkpoint-0030000）。写成 <运行>@<步数> 时评测这一步
的检查点 checkpoint-<7 位步数>/，需要其中的 language_model.safetensors 与 projector.safetensors（一整轮的运行只在每 25,000 步和
最后一步保留语言模型）；<运行>@last 在驱动程序启动时换成运行目录中这两个文件都完整的最后一个检查点的步数。带步数的运行，标签和
输出目录为 <运行>@<步数>（步数不带前导零，例如 c-sys-kl32tail-lr5e-6-full@25000），与不带步数的结果分开存放；汇总中的训练要点
（dev 损失、回放比例与梯度份额）取到这一步为止的日志，projector 的起点仍读运行目录中的 train_config.json。一整轮的运行
（c_runs.FULL_EPOCH_RUNS）没有第 30,000 步的最终模型，不带步数时报错。bench_local 与 sysprompt_local 用同样的写法和标签。

续跑与失败：结果文件（c_runs 的完成标志，例如 fleurs/summary.json）已存在的项目跳过。单项失败（非零退出、超时）记在
status.json 的 results 中，接着做下一项；重新运行驱动程序只重做缺少结果的项目。单项超过估计时间的 --timeout-factor 倍
（至少 30 分钟）视为超时，结束它的进程组。

只做部分项目与只重写汇总（#80）：--items 只做列出的几种项目（例如 --items lm_kl 给已有其他结果的检查点补 KL散度），汇总仍按 --runs 的全部运行写，所以 --runs 只列这次要做的运行时，summary/ 只含这些运行；之后用 --summary-only 按完整的 --runs 重写一遍 summary/（不做评测、不占用 GPU）。

GPU：每一项开始前持有 <工作目录>/gpu.lock（与 flock 命令同一种锁，fcntl.flock），子进程结束后释放；拿锁之前和之后都看
nvidia-smi 的已用显存，超过 --busy-mib（默认 3,000 MiB，例如 Windows 上的 ComfyUI 还开着）就等 5 分钟再看，不结束别人的
进程。子进程在单独的进程组中运行，结束后（包括超时、驱动程序收到 SIGTERM 或 SIGINT 时）整组结束，不留 GPU 进程。

输出（--out-dir，默认 <工作目录>/data/T71c）：
- eval/<标签>/：各项评测的结果与日志（<项目>.log），标签为 c0、c-free_raw、…、ref，目录结构与 Colab 的 eval/ 相同；
- summary/：summary.md、summary.json（与 c_runs.phase_summary 同样的两张表、report 的 FLEURS 表格，另加与 C0 比较的
  两张表）、report 的 tables.md 与 tables.json；
- think_smoke/：冒烟比较的结果（summary.json 的 use 为结论）与日志；
- status.json（阶段、正在做的项目、各项结果与用时、剩余时间的估计、思考检查的注意力实现）、driver.log。

退出码：0 全部完成；1 有失败的项目；2 缺少基本输入（模型、FLEURS、回放数据、python 环境）；3 能做的都做完了，但有运行的
文件还没下载；143 / 130 收到 SIGTERM / SIGINT 后停下。

用法（在仓库根目录运行；--dry-run 只检查输入、列出计划和时间估计，不占用 GPU）：

    WORK_DIR=<工作目录> DATASET=<数据集目录> python -m pipeline.eval.c71_local --runs-root <运行目录> --dry-run
    WORK_DIR=<工作目录> DATASET=<数据集目录> nohup setsid python -m pipeline.eval.c71_local --runs-root <运行目录> \\
        >> <工作目录>/data/T71c/launch.out 2>&1 < /dev/null &

停下：kill <status.json 中的 pid>（驱动程序结束正在运行的评测进程组后退出），之后重新运行即可续跑。

评测引擎（--engine，默认 vllm）：用户 2026-11-27 决定本机评测一律用 vLLM 的 docker 镜像（把 GPU 用满、尽快出结果），
不再用 transformers 的 generate。--engine vllm 时各项命令另加 --engine vllm 与 vLLM 的参数（见 pipeline/eval/vllm_host.py），
提示、打分和输出文件不变，结果中记下 engine 与 vLLM 的设置；--engine hf 为原来的 transformers 版。vllm 时：

- 语言模型：参考模型直接加载 --ref-lm（已导出的参考模型目录，默认 <工作目录>/data/T70/ref-lm）；每个运行在第一项评测时
  导出到 --vllm-export-root/<标签>（约 3.8 GB，约 1 分钟），这个运行的各项评测共用，最后一项做完（或失败）后删除。默认顺序
  因此为 --order run（一个运行做完全部项目再做下一个，同时只有一份导出）；--order item 时各运行的导出要留到它的最后一项。
- 思考检查不做 sdpa 与 flash_attention_2 的冒烟比较（注意力由 vLLM 选择）。
- 另做严格版指令探针（probe_strict：instruct_probe --instruction-set strict，转写、翻译、时间段三项，聊天格式，输出在
  eval/<标签>/probe_strict/），与以前单独运行的严格版探针的命令相同；参考模型不做。
- 任务目录（与容器交换提示、音频向量和结果）为 --vllm-job-root/<标签>-<项目>，做完删除；容器中的 HOME 为 --vllm-home
  （编译缓存，各项共用）。FLEURS 的音频向量约 9 GB，在任务目录中，做完即删。
"""


from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from pipeline.audio_anchor import resolve_audio_timestamp_interval
from pipeline.colab import c_runs
from pipeline.eval.lm_ppl import LANGS as FLEURS_LANGS
from pipeline.tokenizer_fix import TOKENIZER_CLASS

REPO = Path(__file__).resolve().parents[2]
REF = "ref"
BASE = "c0"
ITEM_ORDER = ("replay_gap", "lm_ppl", "lm_kl", "fleurs", "probe", "probe_strict", "think")
# 各项评测用的 python：audio 为 --py-audio（soundfile），text 为 --py-text（fla、mm_assistant_mask）。
PYTHON_OF_ITEM = {
    "fleurs": "audio",
    "probe": "audio",
    "probe_strict": "audio",
    "lm_ppl": "text",
    "lm_kl": "text",
    "replay_gap": "text",
    "think": "text",
}
# 只有 transformers 版的项目：--engine vllm 时也不加 vLLM 的参数，用时按 local_minutes 估计。KL散度（lm_kl，任务 #80）要两个
# 模型在每个位置的全词表对数概率，vLLM 只返回少数几个，所以只用 transformers；只评测训练后的运行，不评测参考模型本身。
HF_ONLY_ITEMS = ("lm_kl",)
ENGINES = ("hf", "vllm")
# 严格版指令探针（只在 --engine vllm 时加入计划）在 c_runs 的 probe 命令上换掉的参数。
STRICT_PROBE_ARGS = ["--instruction-set", "strict", "--tasks", "transcribe", "translate", "timestamps"]
# vLLM 引擎的估计用时（分钟，RTX 5090），不含运行的导出（VLLM_EXPORT_MINUTES）。2026-11-27 核对时 c-cont_raw-kl32tail 的实测
# （含启动容器与载入约 45 秒）：FLEURS 3.9（其中算音频向量 1.9）、探针 3.4、严格版探针 2.5、困惑度 1.0–1.6、回放差距 3.0、
# 思考检查 2.5–3.3（参考模型 2.4）。
VLLM_MINUTES = {"replay_gap": 3.2, "lm_ppl": 1.5, "fleurs": 4.0, "probe": 3.5, "probe_strict": 2.5, "think": 3.5}
# 运行的导出：从运行目录读 3.76 GB 的检查点（LM_LOAD_MINUTES）、写 3.8 GB，c0 实测共 41 秒
VLLM_EXPORT_MINUTES = 1.0
# 本机在 c_runs 的命令之后追加的参数。
LOCAL_EXTRA = {"think": ["--fit-memory"]}
# 不带步数的运行评测的检查点（第 30,000 步）
CHECKPOINT = f"checkpoint-{c_runs.FULL_STEPS:07d}"
# 检查点中评测必需的两个文件；运行目录中汇总用的文件（另有检查点中的 projector.json，缺少时表中留空，见开头「下载」）。
CHECKPOINT_FILES = ("language_model.safetensors", "projector.safetensors")
RUN_FILES = ("train_config.json", "train_log.jsonl", "eval_log.jsonl", "replay_log.jsonl")
# 运行写法中的检查点（见开头「检查点的选择」）：<运行>@<步数> 或 <运行>@last。
STEP_MARK = "@"
LAST_STEP = "last"
# 各运行每个文件的大约大小（字节），只用来报告下载量。
APPROX_BYTES = {"language_model.safetensors": 3.76e9, "projector.safetensors": 3.4e7}
BUSY_POLL_SECONDS = 300
LOCK_POLL_SECONDS = 30
# 思考检查的注意力实现：auto 为先做冒烟比较再决定（见开头「思考检查的注意力实现」）。
THINK_ATTENTION_CHOICES = ("auto", "flash_attention_2", "sdpa")
SMOKE_DIR = "think_smoke"
SMOKE_MINUTES = 5
# 运行目录在 F 盘（9P 挂载）时，每项评测载入 3.76 GB 的语言模型的用时（分钟）：实测顺序读约 150 MB/s。
LM_LOAD_MINUTES = 3.76e9 / 150e6 / 60
# 思考检查用时的估计（think_minutes）用到的量，2B 模型、RTX 5090：
THINK_PROMPT_TOKENS = 219       # 200 条提示左填充后的长度
THINK_BATCHES = 3               # --fit-memory 时两种实现都分成 3 批（think_check.py 开头「显存」）
THINK_BATCH = 67
FULL_LAYERS = 6
KV_TOKEN_BYTES = 2 * 256 * 2    # 一层、一条样本、一个 token 的 K（或 V）：KV 头数 × 每头维数 × 2 字节
# 逐 token 生成时每个全注意力层每一步读写的数据量，以这一层全部的 K（或 V）的大小为单位。两种实现都有缓存拼接（K、V 各读
# 一遍、写一遍，4 份）。sdpa 另把 K、V 复制到 8 个查询头（读 2、写 8），注意力再读一遍复制后的（8），共 22；
# flash_attention_2 另把 K、V 排成按 token 连续的一份（读 2、写 2）、取出有效部分（读 2、写 2），注意力读一遍（2），共 14。
KV_PASSES = {"sdpa": 22, "flash_attention_2": 14}
MEMORY_BANDWIDTH = 1.5e12       # 字节/秒：RTX 5090 的显存带宽 1.79 TB/s，复制与读取实际约八成
STEP_OTHER_SECONDS = 0.006      # 注意力以外的每步用时：读一遍 3.5 GiB 的语言模型权重、67 条的线性注意力递推状态（约 2.5 GB）、采样
STEP_MIN_SECONDS = 0.015        # transformers 的 generate 每步逐层发起计算的 CPU 用时；GPU 更快时每步仍要这么久
THINK_LOAD_MINUTES = 2          # 载入模型、读提问


def think_minutes(max_new, attention):
    """本机一次思考检查的估计用时（分钟）。

    一批的每一步都要读写全部全注意力层的 KV 缓存，第 t 步的数据量与提示加已生成的 token 数成正比；批内所有样本一直算到
    这一批结束，参考模型约 6% 的样本写到上限，所以每批都按生成满 max_new 步计。每步用时取 STEP_MIN_SECONDS 与
    「STEP_OTHER_SECONDS 加 KV 读写量 ÷ MEMORY_BANDWIDTH」中较大的一个，再乘以批数。按这个模型，16,384 个新 token 时
    flash_attention_2 约 34 分钟、sdpa 约 49 分钟（此前按 Colab 估计换算的 40 分钟偏低）。这是没有实测的估计；驱动程序
    做完第一项思考检查后，剩余时间改按实测用时估计。
    """
    per_token = FULL_LAYERS * KV_PASSES[attention] * KV_TOKEN_BYTES * THINK_BATCH / MEMORY_BANDWIDTH
    seconds = sum(
        max(STEP_MIN_SECONDS, STEP_OTHER_SECONDS + per_token * (THINK_PROMPT_TOKENS + step))
        for step in range(1, max_new + 1)
    )
    return THINK_LOAD_MINUTES + THINK_BATCHES * seconds / 60


def local_minutes(item, think_max_new, think_attention = c_runs.THINK_ATTENTION):
    """本机 RTX 5090 上一项评测的估计用时（分钟），不含从运行目录载入语言模型（LM_LOAD_MINUTES）：

    - fleurs：G4 估计 15；T54 在本机用同样的批大小（48）评测 2B 的 FLEURS test，生成实测 19.6–24.4 分钟，取 22。
    - probe：与 fleurs 同样是逐批贪心生成，按同样的比例换算（G4 15 → 22）。
    - lm_ppl：G4 估计 3，纯前向，本机相同。
    - replay_gap：#70 的参考模型前向在本机约 3 万 token/s，五组评测集约 620 万 token，加载模型，约 5（G4 估计 6）。
    - lm_kl：参考模型与训练后模型各做一遍前向（replay 评测集七组约 105 万个位置、FLEURS test 原文约 50 万），每个位置
      两个模型的全词表投影，加载两个模型，估计约 6（没有实测）。
    - think：见 think_minutes。
    """
    minutes = {"fleurs": 22, "probe": 22, "lm_ppl": 3, "lm_kl": 6, "replay_gap": 5}
    if item == "think":
        return think_minutes(max_new = think_max_new, attention = think_attention)
    return minutes[item]


class Stop(Exception):
    """收到 SIGTERM 或 SIGINT。"""

    def __init__(self, signum):
        super().__init__(f"收到信号 {signum}")
        self.signum = signum


def safetensors_complete(path):
    """safetensors 文件是否完整：按文件头中各张量的数据区间算出的长度应等于文件长度。返回 (是否完整, 原因)。"""
    path = Path(path)
    if not path.exists():
        return False, "不存在"
    size = path.stat().st_size
    try:
        with open(file = path, mode = "rb") as handle:
            head = handle.read(8)
            if len(head) < 8:
                return False, f"只有 {size} 字节"
            header_len = int.from_bytes(bytes = head, byteorder = "little")
            if header_len <= 0 or 8 + header_len > size:
                return False, f"文件头长度 {header_len} 超出文件（{size} 字节）"
            header = json.loads(s = handle.read(header_len))
    except (OSError, ValueError) as error:
        return False, f"读不出文件头：{error}"
    end = max((value["data_offsets"][1] for key, value in header.items() if key != "__metadata__"), default = 0)
    expected = 8 + header_len + end
    if size != expected:
        return False, f"长度 {size} 字节，文件头记录应为 {expected} 字节（没有下载完？）"
    return True, ""


def checkpoint_name(step):
    """第 step 步的检查点目录名（与训练程序相同，7 位步数）。"""
    return f"checkpoint-{step:07d}"


def split_key(key):
    """运行的写法拆成 (运行名, 步数)：不带步数时步数为 None，@last 时为 LAST_STEP，否则为整数（写法已由 check_keys 规范）。"""
    base, mark, step = key.partition(STEP_MARK)
    if not mark:
        return key, None
    return base, step if step == LAST_STEP else int(step)


def check_keys(keys):
    """检查并规范 --runs 中的运行写法，返回 (写法列表, 问题列表)。

    运行名要在 c_runs.ALL_RUNS 中；步数写成正整数（去掉前导零）或 last；同样的写法只留一个。一整轮的运行
    （c_runs.FULL_EPOCH_RUNS）没有第 30,000 步的最终模型，不带步数时记为问题，要写明评测哪个检查点。
    """
    normalized = []
    unknown = []
    problems = []
    for key in keys:
        base, mark, step = key.partition(STEP_MARK)
        if base not in c_runs.ALL_RUNS:
            unknown.append(key)
            continue
        if not mark and base in c_runs.FULL_EPOCH_RUNS:
            problems.append(
                f"{base} 是一整轮的运行，没有第 {c_runs.FULL_STEPS:,} 步的最终模型，要写明检查点：{base}{STEP_MARK}<步数> 或 "
                f"{base}{STEP_MARK}{LAST_STEP}"
            )
            continue
        if not mark and base in c_runs.OPD_RUNS:
            problems.append(
                f"{base} 是 OPD 运行，没有第 {c_runs.FULL_STEPS:,} 步的最终模型，要写明检查点：{base}{STEP_MARK}<步数> 或 "
                f"{base}{STEP_MARK}{LAST_STEP}"
            )
            continue
        if mark and step != LAST_STEP:
            if not re.fullmatch(pattern = r"[0-9]+", string = step) or int(step) == 0:
                problems.append(f"{key} 的步数应为正整数或 {LAST_STEP}")
                continue
            key = f"{base}{STEP_MARK}{int(step)}"
        if key not in normalized:
            normalized.append(key)
    if unknown:
        problems.insert(0, f"未知的运行：{unknown}，可选 {list(c_runs.ALL_RUNS)}")
    return normalized, problems


def key_checkpoint(key):
    """写法对应的检查点目录名：不带步数时为 CHECKPOINT（第 30,000 步），带步数时为这一步的；@last 还没有换成具体步数时为 None。"""
    _, step = split_key(key = key)
    if step is None:
        return CHECKPOINT
    if step == LAST_STEP:
        return None
    return checkpoint_name(step = step)


def run_checkpoint(runs_root, key):
    """写法对应的检查点目录 <运行目录>/<运行名>/checkpoint-<步数>；@last 还没有换成具体步数时为 None。"""
    base, _ = split_key(key = key)
    checkpoint = key_checkpoint(key = key)
    return None if checkpoint is None else Path(runs_root) / c_runs.run_name(key = base) / checkpoint


def checkpoint_of(run):
    """discover_runs 的一项要评测的检查点目录；只有 dir 的项（例如测试中手写的）为第 30,000 步的。"""
    if "checkpoint" in run:
        return run["checkpoint"]
    return Path(run["dir"]) / CHECKPOINT


def last_step(run_dir):
    """运行目录中语言模型与 projector 都完整的最后一个检查点的步数，没有时为 None。"""
    steps = []
    for path in Path(run_dir).glob(pattern = "checkpoint-*"):
        match = re.fullmatch(pattern = r"checkpoint-([0-9]+)", string = path.name)
        if match and path.is_dir():
            steps.append(int(match.group(1)))
    for step in sorted(steps, reverse = True):
        directory = Path(run_dir) / checkpoint_name(step = step)
        if all(safetensors_complete(path = directory / name)[0] for name in CHECKPOINT_FILES):
            return step
    return None


def resolve_keys(runs_root, keys):
    """把 <运行>@last 换成 <运行>@<步数>（运行目录中现有的最后一个完整检查点），返回 (写法列表, 说明列表)。

    驱动程序启动时调用一次，此后标签不变；还没有完整检查点的保留 @last（discover_runs 把它记为缺少），下次启动时再换。
    换完后与已有写法重复的只留一个。
    """
    resolved = []
    notes = []
    for key in keys:
        base, step = split_key(key = key)
        if step == LAST_STEP:
            found = None if runs_root is None else last_step(run_dir = Path(runs_root) / c_runs.run_name(key = base))
            if found is None:
                notes.append(f"{key}：运行目录中还没有语言模型与 projector 都完整的检查点")
            else:
                key = f"{base}{STEP_MARK}{found}"
                notes.append(f"{base}{STEP_MARK}{LAST_STEP} 为第 {found} 步，标签 {key}")
        if key not in resolved:
            resolved.append(key)
    return resolved, notes


def discover_runs(runs_root, keys):
    """各运行的文件状况：{写法: {"name", "dir", "step", "checkpoint", "required", "ready", "missing", "optional_missing"}}。

    写法可以带步数（见 check_keys）。checkpoint 为要评测的检查点目录（@last 还没有换成具体步数时为 None），step 为写法中的
    步数（不带步数时为 None），required 为两个必需文件相对运行目录的路径。ready 为两个必需文件都完整。
    """
    found = {}
    for key in keys:
        base, step = split_key(key = key)
        name = c_runs.run_name(key = base)
        run_dir = Path(runs_root) / name
        checkpoint = key_checkpoint(key = key)
        missing = []
        if checkpoint is None:
            required = ()
            missing.append(f"没有语言模型与 projector 都完整的检查点（{STEP_MARK}{LAST_STEP}）")
            optional_files = RUN_FILES
        else:
            required = tuple(f"{checkpoint}/{file_name}" for file_name in CHECKPOINT_FILES)
            optional_files = (f"{checkpoint}/projector.json", *RUN_FILES)
        for relative in required:
            ok, reason = safetensors_complete(path = run_dir / relative)
            if not ok:
                missing.append(f"{relative}（{reason}）")
        optional = [relative for relative in optional_files if not (run_dir / relative).exists()]
        if base == BASE:
            optional = [relative for relative in optional if relative != "replay_log.jsonl"]
        elif base in c_runs.OPD_RUNS:
            optional = [relative for relative in optional if relative not in ("eval_log.jsonl", "replay_log.jsonl")]
        found[key] = {
            "name": name,
            "dir": run_dir,
            "step": step if isinstance(step, int) else None,
            "checkpoint": None if checkpoint is None else run_dir / checkpoint,
            "required": required,
            "ready": not missing,
            "missing": missing,
            "optional_missing": optional,
        }
    return found


def localize(items, python_audio, python_text, think_max_new, think_attention = c_runs.THINK_ATTENTION, load_minutes = 0.0, vllm_args = None):
    """把 c_runs.eval_items 的项目换成本机的形式：[{item, command, marker, minutes}]。

    只换命令开头的 python 并追加 LOCAL_EXTRA，其余参数与 c_runs 相同。load_minutes 为每项从运行目录载入语言模型的用时。
    vllm_args(item = 项目名) 不为 None 时（--engine vllm）追加它给出的 vLLM 参数，估计用时改用 VLLM_MINUTES。
    """
    pythons = {"audio": str(python_audio), "text": str(python_text)}
    localized = []
    for name, command, marker, _ in items:
        if vllm_args is None or name in HF_ONLY_ITEMS:
            minutes = local_minutes(
                item = name,
                think_max_new = think_max_new,
                think_attention = think_attention,
            ) + load_minutes
            extra = []
        else:
            minutes = VLLM_MINUTES[name] * (think_max_new / c_runs.THINK_MAX_NEW if name == "think" else 1.0)
            extra = vllm_args(item = name)
        localized.append({
            "item": name,
            "command": [pythons[PYTHON_OF_ITEM[name]], *command[1:], *LOCAL_EXTRA.get(name, []), *extra],
            "marker": Path(marker),
            "minutes": minutes,
        })
    return localized


def strict_probe_item(items):
    """由 c_runs 的 probe 项目得出严格版指令探针的项目（只用聊天格式，输出在 probe_strict/），没有 probe 时为 None。"""
    for name, command, marker, minutes in items:
        if name != "probe":
            continue
        command = list(command)
        out = Path(command[command.index("--output-dir") + 1]).parent / "probe_strict"
        command[command.index("--output-dir") + 1] = str(out)
        start = command.index("--prompt-format")
        end = start + 1
        while end < len(command) and not command[end].startswith("--"):
            end += 1
        command[start:end] = ["--prompt-format", "chat"]
        return ("probe_strict", command + STRICT_PROBE_ARGS, out / "summary.json", minutes)
    return None


def kl_item(out, paths, language_model):
    """KL散度（pipeline/eval/lm_kl.py）的项目，形式与 c_runs.eval_items 的项目相同：(名称, 命令, 完成标志文件, 估计分钟)。
    命令开头的 python 由 localize 换成 --py-text。"""
    return (
        "lm_kl",
        [
            "python", "-m", "pipeline.eval.lm_kl", "--model-dir", str(paths["model_dir"]), "--language-model", str(language_model),
            "--replay-dir", str(paths["replay"]), "--manifest-dir", str(paths["fleurs"]), "--output-dir", str(out / "lm_kl"),
        ],
        out / "lm_kl" / "summary.json",
        local_minutes(item = "lm_kl", think_max_new = 0),
    )


def vllm_arguments(paths, label, run, item):
    """--engine vllm 时一项评测追加的参数：参考模型直接加载 --ref-lm，运行导出到 <导出根目录>/<标签> 并保留（由驱动程序在这个
    运行的最后一项之后删除）；任务目录为 <任务根目录>/<标签>-<项目>。"""
    args = ["--engine", "vllm"]
    if run is None:
        args += ["--vllm-model", str(paths["ref_lm"])]
    else:
        args += ["--export-dir", str(paths["vllm_export_root"] / label), "--config-dir", str(paths["ref_lm"]), "--keep-export"]
    return args + [
        "--image", str(paths["vllm_image"]),
        "--docker-home", str(paths["vllm_home"]),
        "--gpu-memory-utilization", str(paths["gpu_memory_utilization"]),
        "--job-dir", str(paths["vllm_job_root"] / f"{label}-{item}"),
    ]


def remove_export(paths, label, log):
    """删除一个运行的导出目录（vllm_host 导出的，有 export.json 才删）。"""
    from pipeline.eval.gpqa_vllm import EXPORT_MARKER, remove_marked

    directory = Path(paths["vllm_export_root"]) / label
    if directory.exists():
        remove_marked(
            directory = directory,
            marker = EXPORT_MARKER,
            log = log,
            what = "导出目录",
        )


def label_items(label, run, paths):
    """一个标签（运行或参考模型）的本机评测项目，按 c_runs.eval_items 生成。run 为 discover_runs 的一项，参考模型为 None。

    思考检查的注意力实现取 paths["think_attention"]（main 按冒烟比较或 --think-attention 决定），没有时用
    c_runs.THINK_ATTENTION。
    """
    out = paths["eval_root"] / label
    engine = paths.get("engine", "hf")
    think_attention = paths.get("think_attention") or c_runs.THINK_ATTENTION
    common = {
        "python": paths["python_audio"],
        "model_dir": paths["model_dir"],
        "fleurs_dir": paths["fleurs"],
        "replay_dir": paths["replay"],
        "think_max_new": paths["think_max_new"],
        "think_attention": think_attention,
    }
    if run is None:
        items = c_runs.eval_items(
            out = out,
            probe = False,
            fleurs = False,
            **common,
        )
    else:
        checkpoint = checkpoint_of(run = run)
        items = c_runs.eval_items(
            out = out,
            projector = checkpoint / "projector.safetensors",
            language_model = checkpoint / "language_model.safetensors",
            **common,
        )
        strict = strict_probe_item(items = items) if engine == "vllm" else None
        if strict is not None:
            position = [name for name, _, _, _ in items].index("probe") + 1
            items = items[:position] + [strict] + items[position:]
        position = [name for name, _, _, _ in items].index("lm_ppl") + 1
        kl = kl_item(
            out = out,
            paths = paths,
            language_model = checkpoint / "language_model.safetensors",
        )
        items = items[:position] + [kl] + items[position:]

    def vllm_args(item):
        return vllm_arguments(
            paths = paths,
            label = label,
            run = run,
            item = item,
        )

    localized = localize(
        items = items,
        python_audio = paths["python_audio"],
        python_text = paths["python_text"],
        think_max_new = paths["think_max_new"],
        think_attention = think_attention,
        load_minutes = 0.0 if run is None else LM_LOAD_MINUTES,
        vllm_args = vllm_args if engine == "vllm" else None,
    )
    if paths.get("items"):
        # --items：只做这几种项目（例如只给已有其他结果的检查点补 lm_kl）
        localized = [entry for entry in localized if entry["item"] in paths["items"]]
    exported = [entry for entry in localized if entry["item"] not in HF_ONLY_ITEMS]
    if engine == "vllm" and run is not None and exported:
        # 运行的语言模型在第一项用 vLLM 的评测时导出，后面的项目共用
        exported[0]["minutes"] += VLLM_EXPORT_MINUTES + LM_LOAD_MINUTES
    interval = resolve_audio_timestamp_interval(
        explicit = paths.get("audio_timestamp_interval"),
        model_dir = paths["model_dir"],
        checkpoint_dir = None if run is None else checkpoint_of(run = run),
        run_dir = None if run is None else run.get("dir"),
    )
    for entry in localized:
        if interval is not None and PYTHON_OF_ITEM.get(entry["item"]) == "audio":
            entry["command"] = [*entry["command"], "--audio-timestamp-interval", str(interval)]
        entry["label"] = label
        entry["log"] = out / f"{entry['item']}.log"
    return localized


def build_plan(runs, keys, paths, order = "item", include_ref = True):
    """全部评测项目的顺序表。runs 为 discover_runs 的结果，只含 ready 的运行；keys 为运行的先后顺序。"""
    per_label = {}
    if include_ref:
        per_label[REF] = label_items(label = REF, run = None, paths = paths)
    for key in keys:
        if runs.get(key, {}).get("ready"):
            per_label[key] = label_items(label = key, run = runs[key], paths = paths)
    if order == "run":
        labels = [key for key in keys if key in per_label] + ([REF] if REF in per_label else [])
        return [entry for label in labels for entry in per_label[label]]
    labels = ([REF] if REF in per_label else []) + [key for key in keys if key in per_label]
    plan = []
    for item in ITEM_ORDER:
        for label in labels:
            plan += [entry for entry in per_label[label] if entry["item"] == item]
    return plan


def smoke_entry(paths):
    """冒烟比较（think_check --smoke，用参考模型）的项目，形式与 build_plan 的项目相同。"""
    out = paths["out_dir"] / SMOKE_DIR
    return {
        "label": REF,
        "item": "think_smoke",
        "command": [
            str(paths["python_text"]), "-m", "pipeline.eval.think_check", "--model-dir", str(paths["model_dir"]),
            "--replay-dir", str(paths["replay"]), "--smoke", "--output-dir", str(out),
        ],
        "marker": out / "summary.json",
        "minutes": SMOKE_MINUTES,
        "log": out / "smoke.log",
    }


def smoke_result(paths):
    """冒烟比较的结论 (实现, 说明)；还没有结果时为 None，结果中没有可用的结论时为 sdpa。"""
    path = paths["out_dir"] / SMOKE_DIR / "summary.json"
    if not path.exists():
        return None
    summary = load_json(path = path) or {}
    use = summary.get("use")
    if use not in ("flash_attention_2", "sdpa"):
        return "sdpa", f"冒烟比较的结果 {path} 中没有结论，为稳妥起见用 sdpa"
    return use, f"冒烟比较：{summary.get('reason', '')}"


def think_attentions(eval_root):
    """已有思考检查结果所用的实现：{标签: 实现}。summary.json 没有这项记录时（加入记录之前的结果）为 sdpa。"""
    root = Path(eval_root)
    found = {}
    if not root.exists():
        return found
    for directory in sorted(root.iterdir()):
        summary = load_json(path = directory / "think" / "summary.json")
        # vLLM 引擎的结果不经过这项选择（注意力由 vLLM 选择）
        if summary is not None and summary.get("engine") != "vllm":
            found[directory.name] = summary.get("attn_implementation_used", "sdpa")
    return found


def engines_used(eval_root, labels):
    """各标签各项结果所用的引擎：{标签: {项目: hf 或 vllm}}（结果中没有 engine 的是 transformers 版）。"""
    files = {
        "replay_gap": ("replay_gap", "summary.json"),
        "lm_ppl": ("lm_ppl.json",),
        "fleurs": ("fleurs", "summary.json"),
        "probe": ("probe", "summary.json"),
        "probe_strict": ("probe_strict", "summary.json"),
        "think": ("think", "summary.json"),
    }
    found = {}
    for label in labels:
        entry = {}
        for item, parts in files.items():
            data = load_json(path = Path(eval_root, label, *parts))
            if data is not None:
                engine = data.get("engine") or (data.get("config") or {}).get("engine") or "hf"
                entry[item] = engine
        if entry:
            found[label] = entry
    return found


def planned_think_attention(requested, paths):
    """不做冒烟比较就能确定的思考检查注意力实现 (实现, 说明)；需要先做冒烟比较时为 None。

    依次看 --think-attention 指定的、已有思考检查结果所用的（同一组结果保持同一种实现）、已有的冒烟比较结论。
    """
    if requested != "auto":
        return requested, "--think-attention 指定"
    existing = think_attentions(eval_root = paths["eval_root"])
    if existing:
        counts = Counter(existing.values())
        use = counts.most_common(1)[0][0]
        mixed = "（已有结果所用的实现不同，取多数）" if len(counts) > 1 else ""
        return use, f"沿用已有思考检查结果的实现{mixed}：" + "，".join(f"{label} {value}" for label, value in existing.items())
    return smoke_result(paths = paths)


def filesystem(path):
    """path（不存在时取最近的已存在的上级）所在的 (挂载点, 文件系统类型)，读 /proc/mounts；读不出时为 None。"""
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        target = str(path.resolve())
        lines = Path("/proc/mounts").read_text(encoding = "utf-8").splitlines()
    except OSError:
        return None
    best = None
    for line in lines:
        fields = line.split()
        if len(fields) < 3:
            continue
        point = fields[1].replace("\\040", " ")
        if target == point or target.startswith(point.rstrip("/") + "/"):
            if best is None or len(point) > len(best[0]):
                best = (point, fields[2])
    return best


def gpu_used_mib():
    """nvidia-smi 报告的已用显存（MiB）；没有 nvidia-smi 或读不出时为 None。"""
    try:
        result = subprocess.run(
            args = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output = True,
            text = True,
            timeout = 30,
            check = False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    try:
        return int(result.stdout.split()[0])
    except (IndexError, ValueError):
        return None


def load_json(path):
    try:
        return json.loads(s = Path(path).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- 汇总


def with_delta(value, base, scale = 100.0, digits = 1, ratio = False):
    """数值加上与 C0 的比较：差（百分比按百分点）或比值。value 为 None 时为空。"""
    if value is None:
        return ""
    text = f"{scale * value:.{digits}f}"
    if base is None:
        return text
    if ratio:
        return f"{text}（{value / base:.2f}×）" if base else text
    return f"{text}（{scale * (value - base):+.{digits}f}）"


def dig(data, path):
    """按键路径 path 取值，路径中任何一层不存在时为 None。"""
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def column(title, path, scale = 100.0, digits = 1, ratio = False):
    """比较表的一列：列名、在一个运行的结果中的取值路径、显示的倍数与小数位、括号中给比值（真）还是差（假）。"""
    return {"title": title, "path": path, "scale": scale, "digits": digits, "ratio": ratio}


# 与 C0 比较的第一张表：识别与遗忘。fleurs 为 report 的 fleurs_mean 中这个运行的一项，其余见 c_runs.summary_tables。
RECOGNITION_COLUMNS = [
    column(title = "FLEURS 平均错误率 %", path = ("fleurs", "basic")),
    column(title = "失控 %", path = ("fleurs", "runaway")),
    column(
        title = "dev 损失",
        path = ("train", "dev_loss"),
        scale = 1.0,
        digits = 4,
    ),
    column(
        title = "KL散度 replay（采样估计，五组平均）",
        path = ("replay_gap", "mean_gap"),
        scale = 1.0,
        digits = 4,
    ),
    column(
        title = "KL散度 replay（各组平均）",
        path = ("lm_kl", "replay", "ALL", "kl_mean_unweighted"),
        scale = 1.0,
        digits = 4,
    ),
    column(
        title = "KL散度 FLEURS（各语言平均）",
        path = ("lm_kl", "fleurs", "ALL", "kl_mean_unweighted"),
        scale = 1.0,
        digits = 4,
    ),
] + [
    column(
        title = "每字困惑度 zh" if lang == "zh" else lang,
        path = ("lm_ppl", lang, "char_ppl"),
        scale = 1.0,
        digits = 2,
        ratio = True,
    )
    for lang in c_runs.PPL_LANGS
]
# 第二张表：思考检查与指令遵循探针（各语言平均）。
FOLLOW_COLUMNS = [
    column(title = "写完 </think> %", path = ("think", "closed")),
    column(title = "循环 %", path = ("think", "loop")),
    column(title = "到上限 %", path = ("think", "capped")),
    column(
        title = "推理中位（token）",
        path = ("think", "reasoning_tokens", "median"),
        scale = 1.0,
        digits = 0,
    ),
    column(title = "你听到了什么·逐字 英", path = ("probe", "what_heard", "heard_en", "verbatim_share")),
    column(title = "中", path = ("probe", "what_heard", "heard_zh", "verbatim_share")),
    column(title = "翻译·照抄原文 英", path = ("probe", "translate", "translate_en", "verbatim_share")),
    column(title = "中", path = ("probe", "translate", "translate_zh", "verbatim_share")),
    column(title = "翻译 chrF 英", path = ("probe", "translate", "translate_en", "chrf"), scale = 1.0),
    column(title = "中", path = ("probe", "translate", "translate_zh", "chrf"), scale = 1.0),
    column(title = "时间段·整段 英", path = ("probe", "timestamps", "segment_en", "whole_share")),
    column(title = "中", path = ("probe", "timestamps", "segment_zh", "whole_share")),
    column(title = "转写错误率 聊天", path = ("probe", "transcribe", "transcribe", "rate_basic")),
    column(title = "CPT", path = ("probe", "transcribe", "transcribe_cpt", "rate_basic")),
]


def compare_table(data, labels, columns, base = BASE):
    """一张与 base 比较的表：每行一个运行，每格为数值加括号中的差或比值（base 自己那一行只有数值）。"""
    lines = [
        "| 运行 | " + " | ".join(spec["title"] for spec in columns) + " |",
        "| --- |" + " ---: |" * len(columns),
    ]
    for label in labels:
        cells = []
        for spec in columns:
            value = dig(data = data.get(label), path = spec["path"])
            reference = None if label == base else dig(data = data.get(base), path = spec["path"])
            cells.append(with_delta(
                value = value,
                base = reference,
                scale = spec["scale"],
                digits = spec["digits"],
                ratio = spec["ratio"],
            ))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def comparison_lines(table, fleurs_mean, labels, base = BASE):
    """与 C0 比较的两张表：识别与遗忘；思考与指令遵循。table 为 c_runs.summary_tables 的第二个返回值，fleurs_mean 为
    report 的 tables.json 中的 fleurs_mean。"""
    data = {label: dict(table.get(label, {}), fleurs = (fleurs_mean or {}).get(label)) for label in labels}
    name = base.upper()
    lines = [
        f"## 与 {name} 的比较",
        "",
        f"括号中是与 {name} 之差（比例按百分点），困惑度括号中是与 {name} 之比。FLEURS 平均错误率为各语言基础分的简单平均"
        "（report 的「各语言平均」），失控为输出字符数超过参考 2 倍加 10 的句子比例。",
        "",
    ]
    lines += compare_table(
        data = data,
        labels = labels,
        columns = RECOGNITION_COLUMNS,
        base = base,
    )
    lines += [
        "",
        "思考检查与指令遵循探针（聊天格式提问，各语言平均）：「你听到了什么」与翻译两项为输出几乎逐字照抄原文转写的比例，"
        "时间段一项为把拼接音频整段转写出来的比例；转写错误率为基础分，聊天格式用训练时的指令提问，CPT 为只有音频标记的提示。",
        "",
    ]
    lines += compare_table(
        data = data,
        labels = labels,
        columns = FOLLOW_COLUMNS,
        base = base,
    )
    return lines


def projector_start(runs):
    """projector 的起点步数（训练配置 init_projector 中的 checkpoint-<步数>），读不出时为 None。"""
    for run in runs.values():
        config = load_json(path = run["dir"] / "train_config.json") or {}
        match = re.search(pattern = r"checkpoint-(\d+)", string = str(config.get("init_projector", "")))
        if match:
            return int(match.group(1)), config["init_projector"]
    return None


def write_summary(paths, runs, keys, with_report, log):
    """写 summary/：c_runs.summary_tables 的两张表、report 的 FLEURS 表格（with_report 时重新运行 report）、与 C0 的比较。"""
    eval_root = paths["eval_root"]
    summary_dir = paths["out_dir"] / "summary"
    summary_dir.mkdir(parents = True, exist_ok = True)
    labels = [key for key in keys if (eval_root / key).exists()] + ([REF] if (eval_root / REF).exists() else [])
    fleurs = [
        f"{key}={eval_root / key / 'fleurs'}"
        for key in keys
        if (eval_root / key / "fleurs" / "summary.json").exists() and (eval_root / key / "fleurs" / "hypotheses.jsonl").exists()
    ]
    if with_report and fleurs:
        with open(file = summary_dir / "report.log", mode = "a", encoding = "utf-8") as handle:
            code = subprocess.run(
                args = [str(paths["python_audio"]), "-m", "pipeline.eval.report", "--out-dir", str(summary_dir), "--fleurs", *fleurs],
                cwd = REPO,
                stdout = handle,
                stderr = subprocess.STDOUT,
                check = False,
            ).returncode
        if code != 0:
            log(f"report 失败（退出码 {code}），见 {summary_dir / 'report.log'}")
    # 带步数的标签只看到这一步为止的训练日志（dev 损失、回放比例等取这个检查点时的）
    train = {key: c_runs.train_stats(out = runs[key]["dir"], until_step = runs[key].get("step")) for key in labels if key in runs}
    start = projector_start(runs = {key: runs[key] for key in keys if key in runs})
    lines = ["# #71 C 组第一轮汇总（本机评测）", ""]
    if start is not None:
        lines += [f"projector 起点：第 {start[0]} 步（训练配置的 init_projector：{start[1]}）", ""]
    attentions = think_attentions(eval_root = eval_root)
    if attentions:
        lines += [
            "思考检查中语言模型全注意力层的实现：" + "，".join(f"{label} {attentions[label]}" for label in labels if label in attentions),
            "",
        ]
    engines = engines_used(eval_root = eval_root, labels = labels)
    kinds = sorted({engine for entry in engines.values() for engine in entry.values()})
    if kinds:
        if len(kinds) == 1:
            lines += [f"评测引擎：全部为 {kinds[0]}（hf 为 transformers，vllm 为 vLLM 的 docker 镜像）", ""]
        else:
            mixed = "；".join(f"{label} " + "、".join(f"{item} {engine}" for item, engine in entry.items()) for label, entry in engines.items())
            lines += [f"评测引擎（hf 为 transformers，vllm 为 vLLM；两种引擎的数值只在内核的舍入上有差别）：{mixed}", ""]
    body, table = c_runs.summary_tables(labels = labels, eval_root = eval_root, runs = train)
    # KL散度（lm_kl）不在 c_runs 的汇总中，在这里补进比较表用的数据
    for label in labels:
        kl = load_json(path = eval_root / label / "lm_kl" / "summary.json")
        if kl is not None:
            table.setdefault(label, {})["lm_kl"] = kl
    lines += body
    tables = load_json(path = summary_dir / "tables.json") or {}
    lines += [""] + comparison_lines(table = table, fleurs_mean = tables.get("fleurs_mean"), labels = labels)
    if (summary_dir / "tables.md").exists():
        lines += ["", "## FLEURS test（report）", "", (summary_dir / "tables.md").read_text(encoding = "utf-8")]
    (summary_dir / "summary.md").write_text(data = "\n".join(lines) + "\n", encoding = "utf-8")
    data = {"labels": labels, "fleurs_mean": tables.get("fleurs_mean"), "think_attention": attentions, "engines": engines, "runs": table}
    (summary_dir / "summary.json").write_text(
        data = json.dumps(obj = data, ensure_ascii = False, indent = 1),
        encoding = "utf-8",
    )
    return labels


# ---------------------------------------------------------------- 运行


class Driver:
    """按计划依次运行评测，维护 status.json 与 driver.log。"""

    def __init__(self, paths, busy_mib, timeout_factor):
        self.paths = paths
        self.busy_mib = busy_mib
        self.timeout_factor = timeout_factor
        self.status_path = paths["out_dir"] / "status.json"
        self.log_path = paths["out_dir"] / "driver.log"
        self.child = None
        self.lock_handle = None
        self.measured = {}
        # 超时的下限（分钟）；测试中改小
        self.min_timeout_minutes = 30.0

    def log(self, message):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush = True)
        with open(file = self.log_path, mode = "a", encoding = "utf-8") as handle:
            handle.write(line + "\n")

    def read_status(self):
        return load_json(path = self.status_path) or {}

    def set_status(self, **fields):
        status = self.read_status()
        status.update(fields)
        status["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        temporary = self.status_path.with_name(self.status_path.name + ".tmp")
        text = json.dumps(
            obj = status,
            ensure_ascii = False,
            indent = 1,
            default = str,
        )
        temporary.write_text(data = text, encoding = "utf-8")
        os.replace(src = temporary, dst = self.status_path)

    def record(self, entry, result, minutes = None):
        status = self.read_status()
        results = status.get("results", {})
        results[f"{entry['label']}:{entry['item']}"] = {
            "status": result,
            "minutes": None if minutes is None else round(number = minutes, ndigits = 1),
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "log": str(entry["log"]),
        }
        self.set_status(results = results)

    def estimate_minutes(self, entry):
        """一项的估计用时：本次已经做完的同类项目的平均用时，没有时用 local_minutes。"""
        done = self.measured.get(entry["item"])
        return sum(done) / len(done) if done else entry["minutes"]

    def remaining_minutes(self, plan):
        return sum(self.estimate_minutes(entry = entry) for entry in plan if not entry["marker"].exists())

    def wait_gpu_free(self, entry):
        """已用显存超过 busy_mib 时每 5 分钟看一次，直到空出来。"""
        announced = False
        while True:
            used = gpu_used_mib()
            if used is None or used <= self.busy_mib:
                return
            if not announced:
                self.log(f"GPU 已用 {used} MiB（超过 {self.busy_mib} MiB），等其他程序释放后再做 {entry['label']} {entry['item']}")
                self.set_status(phase = "waiting_gpu", gpu_used_mib = used)
                announced = True
            time.sleep(BUSY_POLL_SECONDS)

    def acquire_lock(self, entry):
        """拿 gpu.lock；之后显存仍被锁外的程序占着时放开锁、等一会儿再来。"""
        lock_path = self.paths["gpu_lock"]
        announced = False
        while True:
            self.wait_gpu_free(entry = entry)
            handle = open(file = lock_path, mode = "a")
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                if not announced:
                    self.log(f"gpu.lock 被其他任务持有，等待（{entry['label']} {entry['item']}）")
                    self.set_status(phase = "waiting_lock")
                    announced = True
                time.sleep(LOCK_POLL_SECONDS)
                continue
            used = gpu_used_mib()
            if used is not None and used > self.busy_mib:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                handle.close()
                continue
            self.lock_handle = handle
            return

    def release_lock(self):
        if self.lock_handle is not None:
            fcntl.flock(self.lock_handle.fileno(), fcntl.LOCK_UN)
            self.lock_handle.close()
            self.lock_handle = None

    def kill_child(self):
        """结束子进程所在的整个进程组（先 SIGTERM，30 秒后 SIGKILL）。"""
        if self.child is None:
            return
        try:
            os.killpg(self.child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self.child.wait(timeout = 30)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(self.child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.child.wait()
        self.child = None

    def run_entry(self, entry, plan):
        """运行一项（结果已存在时跳过）。返回 "ok"、"skipped" 或失败说明。"""
        if entry["marker"].exists():
            return "skipped"
        entry["log"].parent.mkdir(parents = True, exist_ok = True)
        self.acquire_lock(entry = entry)
        # 超时按「实测平均」与「事先估计」中较大的一个计算：某个模型异常地快（例如 C0 的思考检查 200 条都在几个 token 内结束，
        # 0.3 分钟）时，不让后面正常的同类项目因为超时被结束。
        timeout = max(
            self.min_timeout_minutes,
            self.timeout_factor * max(self.estimate_minutes(entry = entry), entry["minutes"]),
        )
        self.log(
            f"开始 {entry['label']} {entry['item']}（估计 {self.estimate_minutes(entry = entry):.0f} 分钟，超时 {timeout:.0f} 分钟），"
            f"日志 {entry['log']}"
        )
        self.set_status(
            phase = "running",
            current = {"label": entry["label"], "item": entry["item"], "started": time.strftime("%Y-%m-%d %H:%M:%S"), "log": str(entry["log"])},
            remaining_hours = round(number = self.remaining_minutes(plan = plan) / 60, ndigits = 1),
        )
        env = dict(os.environ)
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env["PYTHONUNBUFFERED"] = "1"
        start = time.time()
        result = None
        try:
            with open(file = entry["log"], mode = "a", encoding = "utf-8") as handle:
                handle.write(f"\n# {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(entry['command'])}\n")
                handle.flush()
                self.child = subprocess.Popen(
                    args = entry["command"],
                    cwd = REPO,
                    stdin = subprocess.DEVNULL,
                    stdout = handle,
                    stderr = subprocess.STDOUT,
                    start_new_session = True,
                    env = env,
                )
                try:
                    code = self.child.wait(timeout = timeout * 60)
                except subprocess.TimeoutExpired:
                    result = f"timeout（{timeout:.0f} 分钟）"
                    code = None
            if result is None:
                result = "ok" if code == 0 and entry["marker"].exists() else f"failed（退出码 {code}）"
        finally:
            # 正常结束时进程组里通常已经没有进程；超时或收到信号时整组结束，不留 GPU 进程
            self.kill_child()
            self.release_lock()
        minutes = (time.time() - start) / 60
        if result == "ok":
            self.measured.setdefault(entry["item"], []).append(minutes)
        self.record(entry = entry, result = result, minutes = minutes)
        self.log(f"{entry['label']} {entry['item']}：{'完成' if result == 'ok' else result}，{minutes:.1f} 分钟")
        return result


def check_inputs(paths, check_python = True):
    """基本输入的检查：[(是否通过, 说明)]。"""
    checks = []
    model_dir = Path(paths["model_dir"])
    weights = model_dir / "model.safetensors"
    tokenizer_class = (load_json(path = model_dir / "tokenizer_config.json") or {}).get("tokenizer_class")
    model_ok = (model_dir / "config.json").exists() and weights.exists() and tokenizer_class == TOKENIZER_CLASS
    size = f"{weights.stat().st_size / 1e9:.2f} GB" if weights.exists() else "缺少"
    checks.append((
        model_ok,
        f"模型目录 {model_dir}：model.safetensors {size}，分词器 {tokenizer_class}（应为 {TOKENIZER_CLASS}，#77）",
    ))
    fleurs = Path(paths["fleurs"])
    rows = 0
    missing_audio = 0
    missing_langs = []
    for lang in FLEURS_LANGS:
        manifest = fleurs / lang / "test.jsonl"
        if not manifest.exists():
            missing_langs.append(lang)
            continue
        for line in manifest.read_text(encoding = "utf-8").splitlines():
            if line.strip():
                rows += 1
                if not (fleurs / json.loads(s = line)["audio_path"]).exists():
                    missing_audio += 1
    checks.append((
        not missing_langs and not missing_audio and rows > 0,
        f"FLEURS test {fleurs}：{len(FLEURS_LANGS) - len(missing_langs)} 种语言 {rows} 条"
        + (f"，缺少语言 {missing_langs}" if missing_langs else "")
        + (f"，缺少音频 {missing_audio} 个" if missing_audio else "，音频齐全"),
    ))
    replay = Path(paths["replay"])
    missing = [
        f"{group}/eval/{name}"
        for group in c_runs.REPLAY_GROUPS
        for name in ("samples.jsonl", "teacher/meta.json", "raw")
        if not (replay / group / "eval" / name).exists()
    ]
    checks.append((not missing, f"回放评测集 {replay}：五组 eval" + (f"，缺少 {missing}" if missing else " 齐全（samples、raw、teacher）")))
    if check_python:
        for role, modules in (("audio", "soundfile, torch, transformers, safetensors"), ("text", "fla, mm_assistant_mask, torch, transformers")):
            python = Path(paths[f"python_{role}"])
            ok = python.exists()
            detail = "不存在"
            if ok:
                result = subprocess.run(
                    args = [str(python), "-c", f"import {modules}"],
                    capture_output = True,
                    text = True,
                    cwd = REPO,
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES = ""),
                    check = False,
                )
                ok = result.returncode == 0
                detail = f"import {modules}：" + ("通过" if ok else result.stderr.strip().splitlines()[-1][:200])
            items = [item for item, kind in PYTHON_OF_ITEM.items() if kind == role]
            checks.append((ok, f"python（{'、'.join(items)}）{python}：{detail}"))
    lock = Path(paths["gpu_lock"])
    checks.append((lock.parent.exists(), f"GPU 锁 {lock}" + ("" if lock.exists() else "（还不存在，运行时创建）")))
    if paths.get("engine") == "vllm":
        checks += vllm_checks(paths = paths)
    return checks


def vllm_checks(paths):
    """--engine vllm 的输入检查：参考模型的语言模型目录（分词器已按 #77 修正）与 docker 镜像是否在本机（不启动容器）。"""
    ref_lm = Path(paths["ref_lm"])
    tokenizer_class = (load_json(path = ref_lm / "tokenizer_config.json") or {}).get("tokenizer_class")
    ok = (ref_lm / "model.safetensors").exists() and (ref_lm / "config.json").exists() and tokenizer_class == TOKENIZER_CLASS
    checks = [(ok, f"参考模型的语言模型目录（vLLM）{ref_lm}：分词器 {tokenizer_class}（应为 {TOKENIZER_CLASS}）")]
    try:
        result = subprocess.run(
            args = ["docker", "image", "inspect", "--format", "{{.Id}}", str(paths["vllm_image"])],
            capture_output = True,
            text = True,
            check = False,
        )
        ok = result.returncode == 0
        detail = result.stdout.strip()[:19] if ok else (result.stderr.strip().splitlines() or ["失败"])[-1][:200]
    except FileNotFoundError:
        ok = False
        detail = "没有 docker 命令"
    checks.append((ok, f"vLLM 镜像 {paths['vllm_image']}：{detail}"))
    return checks


def dry_run(paths, keys, order, include_ref, think_attention = "auto", notes = ()):
    """检查输入、列出计划和时间估计，不占用 GPU。notes 为 resolve_keys 的说明。返回退出码（基本输入不全时为 2）。"""
    print("#71 C 组第一轮的本机评测：演习（只检查和列出计划，不占用 GPU）")
    for note in notes:
        print(f"  检查点：{note}")
    for name in ("model_dir", "fleurs", "replay", "runs_root", "out_dir", "python_audio", "python_text"):
        print(f"  {name}: {paths[name]}")
    print(f"  思考检查的生成上限：{paths['think_max_new']}")
    print(f"  评测引擎：{paths['engine']}")
    if paths["engine"] == "vllm":
        for name in ("ref_lm", "vllm_image", "vllm_export_root", "vllm_job_root", "vllm_home", "gpu_memory_utilization"):
            print(f"  {name}: {paths[name]}")
    if paths["engine"] == "vllm":
        # 注意力由 vLLM 选择；命令中的 --attn-implementation 只对 transformers 版有用，保持 c_runs 的默认
        planned = (c_runs.THINK_ATTENTION, "--engine vllm：不用这项设置，注意力由 vLLM 选择，不做冒烟比较")
    else:
        planned = planned_think_attention(requested = think_attention, paths = paths)
    if planned is None:
        paths["think_attention"] = c_runs.THINK_ATTENTION
        print(
            f"  思考检查的注意力实现：开始评测前先做冒烟比较（约 {SMOKE_MINUTES} 分钟，结果在 {paths['out_dir'] / SMOKE_DIR}），"
            f"一致时全部用 {c_runs.THINK_ATTENTION}，否则全部用 sdpa；下面按 {c_runs.THINK_ATTENTION} 估计"
        )
    else:
        paths["think_attention"], reason = planned
        print(f"  思考检查的注意力实现：{paths['think_attention']}（{reason}）")
    print("\n输入检查")
    checks = check_inputs(paths = paths)
    for ok, text in checks:
        print(f"  {'通过' if ok else '缺少'}  {text}")
    disk = shutil.disk_usage(path = paths["out_dir"] if paths["out_dir"].exists() else paths["out_dir"].parent)
    print(f"  信息  输出所在磁盘剩余 {disk.free / 1e9:.0f} GB")
    runs_root = Path(paths["runs_root"])
    mount = filesystem(path = runs_root)
    print(
        f"  信息  运行目录 {runs_root}：{'存在' if runs_root.exists() else '还不存在（下载后出现）'}；"
        + ("所在文件系统读不出" if mount is None else f"在 {mount[0]}（{mount[1]}）上")
        + (f"，按约 150 MB/s 读，每项载入语言模型约 {LM_LOAD_MINUTES * 60:.0f} 秒" if mount is not None and mount[1] in ("9p", "drvfs") else "")
    )
    root_disk = shutil.disk_usage(path = runs_root if runs_root.exists() else runs_root.parent if runs_root.parent.exists() else "/")
    print(f"  信息  运行目录所在磁盘剩余 {root_disk.free / 1e9:.0f} GB")
    used = gpu_used_mib()
    print(f"  信息  GPU 已用显存：{'读不出（没有 nvidia-smi？）' if used is None else f'{used} MiB'}")
    print("\n运行（下载）")
    runs = discover_runs(runs_root = paths["runs_root"], keys = keys)
    pending_bytes = 0.0
    for key in keys:
        run = runs[key]
        if run["ready"]:
            text = "齐全" if run["step"] is None else f"齐全（{run['checkpoint'].name}）"
        else:
            text = "缺少 " + "；".join(run["missing"])
            if run["required"]:
                pending_bytes += sum(APPROX_BYTES[Path(relative).name] for relative in run["required"] if any(item.startswith(relative) for item in run["missing"]))
            else:
                pending_bytes += sum(APPROX_BYTES.values())
        if run["optional_missing"]:
            text += "；汇总用的文件缺少 " + "、".join(run["optional_missing"])
        print(f"  {key:<12} {run['dir']}：{text}")
    print(f"  还要下载的必需文件约 {pending_bytes / 1e9:.1f} GB")
    plan_now = build_plan(
        runs = runs,
        keys = keys,
        paths = paths,
        order = order,
        include_ref = include_ref,
    )
    # 下载齐全后的计划；@last 还没有换成具体步数的运行不知道评测哪个检查点，不列出
    all_ready = {key: dict(runs[key], ready = runs[key]["checkpoint"] is not None) for key in keys}
    plan_full = build_plan(
        runs = all_ready,
        keys = keys,
        paths = paths,
        order = order,
        include_ref = include_ref,
    )
    print(f"\n计划（--order {order}；已有结果的项目跳过）")
    ready_ids = {(entry["label"], entry["item"]) for entry in plan_now}
    for entry in plan_full:
        if entry["marker"].exists():
            state = "已有结果，跳过"
        elif (entry["label"], entry["item"]) in ready_ids:
            state = "运行"
        else:
            state = "等待下载"
        print(f"  {entry['item']:<11} {entry['label']:<12} {state:<10} 约 {entry['minutes']:.0f} 分钟")
    smoke = SMOKE_MINUTES if planned is None else 0
    now = smoke + sum(entry["minutes"] for entry in plan_now if not entry["marker"].exists())
    full = smoke + sum(entry["minutes"] for entry in plan_full if not entry["marker"].exists())
    example = BASE if BASE in keys or not keys else keys[0]
    per_run = sum(entry["minutes"] for entry in plan_full if entry["label"] == example)
    per_ref = sum(entry["minutes"] for entry in plan_full if entry["label"] == REF)
    if paths["engine"] == "vllm":
        detail = f"vLLM，含导出语言模型约 {VLLM_EXPORT_MINUTES + LM_LOAD_MINUTES:.1f} 分钟"
    else:
        think = local_minutes(
            item = "think",
            think_max_new = paths["think_max_new"],
            think_attention = paths["think_attention"],
        )
        detail = (
            f"其中思考检查约 {think:.0f} 分钟，{paths['think_attention']}；"
            f"sdpa 时约 {think_minutes(max_new = paths['think_max_new'], attention = 'sdpa'):.0f} 分钟"
        )
    print(f"\n时间估计（RTX 5090）：每个运行约 {per_run:.0f} 分钟（{detail}），参考模型约 {per_ref:.0f} 分钟"
          + (f"，冒烟比较约 {SMOKE_MINUTES} 分钟" if smoke else "") + "；"
          f"现在能做的 {len([e for e in plan_now if not e['marker'].exists()])} 项约 {now / 60:.1f} 小时，"
          f"全部下载后共 {len([e for e in plan_full if not e['marker'].exists()])} 项约 {full / 60:.1f} 小时")
    print("\n各项的命令（以第一个运行为例；参考模型不给 --projector、--language-model）")
    if planned is None:
        print("  [think_smoke] " + " ".join(smoke_entry(paths = paths)["command"]))
    shown = set()
    for entry in plan_full:
        if entry["item"] not in shown and entry["label"] != REF:
            shown.add(entry["item"])
            print(f"  [{entry['item']}] " + " ".join(entry["command"]))
    return 0 if all(ok for ok, _ in checks) else 2


def resolve_paths(args):
    work = Path(args.work_dir)
    dataset = args.dataset
    out_dir = Path(args.out_dir) if args.out_dir else work / "data" / "T71c"
    return {
        "work": work,
        "model_dir": Path(args.model_dir),
        "fleurs": Path(args.fleurs_dir) if args.fleurs_dir else work / "data" / "T02",
        "replay": Path(args.replay_dir) if args.replay_dir else Path(dataset or "") / "text" / "qwen3.5-asr" / "replay-noloop",
        "runs_root": Path(args.runs_root) if args.runs_root else out_dir / "runs",
        "out_dir": out_dir,
        "eval_root": out_dir / "eval",
        "python_audio": Path(args.py_audio) if args.py_audio else work / "envs" / "mllm-eval" / "bin" / "python",
        "python_text": Path(args.py_text) if args.py_text else work / "envs" / "mllm-train" / "bin" / "python",
        "gpu_lock": Path(args.gpu_lock) if args.gpu_lock else work / "gpu.lock",
        "think_max_new": args.think_max_new,
        # 思考检查的注意力实现，main 或 dry_run 按冒烟比较或 --think-attention 填入
        "think_attention": None,
        "engine": args.engine,
        "items": set(args.items.split(",")) if args.items else None,
        "ref_lm": Path(args.ref_lm) if args.ref_lm else work / "data" / "T70" / "ref-lm",
        "vllm_image": args.vllm_image,
        "vllm_export_root": Path(args.vllm_export_root) if args.vllm_export_root else work / "tmp" / "T71c" / "vllm-lm",
        "vllm_job_root": Path(args.vllm_job_root) if args.vllm_job_root else work / "tmp" / "T71c" / "vllm-job",
        "vllm_home": Path(args.vllm_home) if args.vllm_home else work / "tmp" / "T71c" / "vllm-home",
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "audio_timestamp_interval": args.audio_timestamp_interval,
    }


def parse_args(argv = None):
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default = os.environ.get("WORK_DIR", str(REPO.parent / "qwen3.5-asr-work")), help = "工作目录，默认环境变量 WORK_DIR")
    parser.add_argument("--dataset", default = os.environ.get("DATASET"), help = "数据集目录，默认环境变量 DATASET（回放数据在其下）")
    parser.add_argument("--model-dir", default = os.environ.get("MODEL_DIR", str(REPO / "qwen3.5-2b-mllm")), help = "2B 融合模型目录（分词器已按 #77 修正）")
    parser.add_argument(
        "--audio-timestamp-interval",
        default = None,
        type = float,
        help = "显式覆盖音频时间锚点间隔（秒）；不给时自动从检查点 / train_config.json / model_dir 读取",
    )
    parser.add_argument(
        "--runs-root",
        default = os.environ.get("C71_RUNS_ROOT"),
        help = "下载的运行目录的上级（Drive 上的 runs/），默认环境变量 C71_RUNS_ROOT，再没有时为 <输出目录>/runs",
    )
    parser.add_argument("--out-dir", default = None, help = "输出目录，默认 <工作目录>/data/T71c")
    parser.add_argument("--fleurs-dir", default = None, help = "FLEURS 评测清单目录，默认 <工作目录>/data/T02")
    parser.add_argument("--replay-dir", default = None, help = "回放数据目录，默认 <数据集目录>/text/qwen3.5-asr/replay-noloop")
    parser.add_argument("--py-audio", default = None, help = "fleurs、probe 用的 python，默认 <工作目录>/envs/mllm-eval/bin/python")
    parser.add_argument("--py-text", default = None, help = "lm_ppl、lm_kl、replay_gap、think 用的 python，默认 <工作目录>/envs/mllm-train/bin/python")
    parser.add_argument("--gpu-lock", default = None, help = "GPU 锁文件，默认 <工作目录>/gpu.lock")
    parser.add_argument(
        "--runs",
        default = ",".join(c_runs.RUNS),
        help = "逗号分隔的运行，默认第一轮的六个；第二轮的 kl32 运行（c_runs.KL_RUNS）要点名；<运行>@<步数> 或 <运行>@last "
        "评测这个检查点（一整轮的运行必须这样写，见开头「检查点的选择」）",
    )
    parser.add_argument("--no-ref", action = "store_true", help = "不评测参考模型")
    parser.add_argument(
        "--order",
        default = None,
        choices = ("item", "run"),
        help = "item：按评测项目排列（--engine hf 时的默认）；run：一个运行做完全部项目再做下一个（--engine vllm 时的默认）",
    )
    parser.add_argument("--engine", default = "vllm", choices = ENGINES, help = "评测引擎：vllm（默认，vLLM 的 docker 镜像）或 hf（transformers）")
    parser.add_argument("--ref-lm", default = None, help = "vllm 时参考模型的语言模型目录，默认 <工作目录>/data/T70/ref-lm")
    parser.add_argument("--vllm-image", default = "vllm/vllm-openai:nightly-x86_64", help = "vllm 时的 docker 镜像")
    parser.add_argument("--vllm-export-root", default = None, help = "vllm 时各运行导出语言模型的上级目录，默认 <工作目录>/tmp/T71c/vllm-lm")
    parser.add_argument("--vllm-job-root", default = None, help = "vllm 时任务目录的上级，默认 <工作目录>/tmp/T71c/vllm-job")
    parser.add_argument("--vllm-home", default = None, help = "vllm 时容器中的 HOME（编译缓存），默认 <工作目录>/tmp/T71c/vllm-home")
    parser.add_argument("--gpu-memory-utilization", type = float, default = 0.9, help = "vllm 时 vLLM 可用的显存比例")
    parser.add_argument(
        "--think-max-new",
        type = int,
        default = c_runs.THINK_MAX_NEW,
        help = "思考检查的生成上限（各模型要用同一个）",
    )
    parser.add_argument(
        "--think-attention",
        default = "auto",
        choices = THINK_ATTENTION_CHOICES,
        help = "思考检查中全注意力层的实现：auto 先做冒烟比较再决定（默认），也可以直接指定（见开头「思考检查的注意力实现」）",
    )
    parser.add_argument(
        "--busy-mib",
        type = int,
        default = 3000,
        help = "已用显存超过它时等待（MiB）",
    )
    parser.add_argument(
        "--timeout-factor",
        type = float,
        default = 3.0,
        help = "单项超过估计用时的这么多倍（至少 30 分钟）时结束它",
    )
    parser.add_argument(
        "--items",
        default = None,
        help = f"逗号分隔，只做这几种评测项目（{'、'.join(ITEM_ORDER)}），默认全部；汇总仍按 --runs 的全部运行写",
    )
    parser.add_argument(
        "--summary-only",
        action = "store_true",
        help = "不做任何评测，只按 --runs 重写 summary/（含 report 的 FLEURS 表格），不占用 GPU",
    )
    parser.add_argument("--dry-run", action = "store_true", help = "只检查输入、列出计划与时间估计")
    args = parser.parse_args(args = argv)
    keys, problems = check_keys(keys = [key for key in args.runs.split(",") if key])
    if problems:
        parser.error("；".join(problems))
    if not args.dataset and not args.replay_dir:
        parser.error("需要 --dataset（或环境变量 DATASET）或 --replay-dir")
    if args.items:
        unknown = sorted(set(args.items.split(",")) - set(ITEM_ORDER))
        if unknown:
            parser.error(f"--items 中有未知的项目：{unknown}（可用：{', '.join(ITEM_ORDER)}）")
    if args.order is None:
        args.order = "run" if args.engine == "vllm" else "item"
    args.keys = keys
    return args


def main(argv = None):
    args = parse_args(argv = argv)
    paths = resolve_paths(args = args)
    # @last 在启动时换成具体步数，这次运行中的标签不再改变
    keys, notes = resolve_keys(runs_root = paths["runs_root"], keys = args.keys)
    include_ref = not args.no_ref
    if args.dry_run:
        return dry_run(
            paths = paths,
            keys = keys,
            order = args.order,
            include_ref = include_ref,
            think_attention = args.think_attention,
            notes = notes,
        )
    paths["out_dir"].mkdir(parents = True, exist_ok = True)
    if args.summary_only:
        # 只重写汇总：不拿 GPU 锁、不改 status.json（另一个驱动程序可能正在用同一个输出目录评测）
        write_summary(
            paths = paths,
            runs = discover_runs(runs_root = paths["runs_root"], keys = keys),
            keys = keys,
            with_report = True,
            log = lambda text: print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}", flush = True),
        )
        print(f"汇总已写到 {paths['out_dir'] / 'summary'}", flush = True)
        return 0
    driver = Driver(paths = paths, busy_mib = args.busy_mib, timeout_factor = args.timeout_factor)

    def on_signal(signum, frame):
        raise Stop(signum = signum)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    driver.set_status(
        pid = os.getpid(),
        started = time.strftime("%Y-%m-%d %H:%M:%S"),
        phase = "start",
        current = None,
        order = args.order,
        think_max_new = args.think_max_new,
        runs_root = str(paths["runs_root"]),
    )
    driver.log(
        f"开始（pid {os.getpid()}，引擎 {args.engine}，顺序 {args.order}，运行 {keys}，参考模型 {'评测' if include_ref else '不评测'}，"
        f"运行目录 {paths['runs_root']}）"
    )
    for note in notes:
        driver.log(f"检查点：{note}")
    failed_inputs = [text for ok, text in check_inputs(paths = paths, check_python = True) if not ok]
    if failed_inputs:
        driver.log(f"缺少基本输入：{failed_inputs}")
        driver.set_status(phase = "error", error = failed_inputs)
        return 2
    failures = []

    def current_plan():
        """重新检查下载并生成计划，返回 (runs, plan)。"""
        runs = discover_runs(runs_root = paths["runs_root"], keys = keys)
        driver.set_status(
            runs_ready = [key for key in keys if runs[key]["ready"]],
            runs_missing = {key: runs[key]["missing"] for key in keys if not runs[key]["ready"]},
        )
        plan = build_plan(
            runs = runs,
            keys = keys,
            paths = paths,
            order = args.order,
            include_ref = include_ref,
        )
        return runs, plan

    def summarize(runs, with_report):
        write_summary(
            paths = paths,
            runs = runs,
            keys = keys,
            with_report = with_report,
            log = driver.log,
        )

    attempted = set()

    def finish_label(entry, plan):
        """vllm：一个运行的最后一项做完（或失败）后删除它的导出目录。"""
        if paths["engine"] != "vllm" or entry["label"] == REF:
            return
        remaining = [
            other for other in plan
            if other["label"] == entry["label"] and not other["marker"].exists() and (other["label"], other["item"]) not in attempted
        ]
        if not remaining:
            remove_export(paths = paths, label = entry["label"], log = driver.log)

    def run(entries, plan, runs):
        for entry in entries:
            result = driver.run_entry(entry = entry, plan = plan)
            attempted.add((entry["label"], entry["item"]))
            if result not in ("ok", "skipped"):
                failures.append(f"{entry['label']}:{entry['item']}")
            if result != "skipped":
                finish_label(entry = entry, plan = plan)
            if result == "ok":
                # FLEURS 的 report 要重新打分全部运行，只在 FLEURS 做完一项时重算
                summarize(runs = runs, with_report = entry["item"] == "fleurs")

    def decide_think_attention():
        """思考检查的注意力实现：能直接确定时用它，否则先做冒烟比较；比较没有结论时用 sdpa。vllm 时不需要。"""
        if paths["engine"] == "vllm":
            paths["think_attention"] = c_runs.THINK_ATTENTION
            driver.set_status(think_attention = {"use": "vllm", "reason": "--engine vllm：注意力由 vLLM 选择"})
            return
        if paths.get("items") and "think" not in paths["items"]:
            # --items 不含思考检查时不需要决定注意力实现，也不做冒烟比较
            paths["think_attention"] = c_runs.THINK_ATTENTION
            return
        decided = planned_think_attention(requested = args.think_attention, paths = paths)
        if decided is None:
            entry = smoke_entry(paths = paths)
            driver.log("思考检查的注意力实现：先做冒烟比较（sdpa 与 flash_attention_2，参考模型）")
            result = driver.run_entry(entry = entry, plan = [entry])
            decided = smoke_result(paths = paths) or (
                "sdpa",
                f"冒烟比较没有完成（{result}，见 {entry['log']}），为稳妥起见全部用 sdpa",
            )
        paths["think_attention"], reason = decided
        driver.log(f"思考检查的注意力实现：{paths['think_attention']}（{reason}）")
        driver.set_status(think_attention = {"use": paths["think_attention"], "reason": reason})

    try:
        decide_think_attention()
        if args.order == "run":
            runs, plan = current_plan()
            driver.log(f"计划 {len(plan)} 项，估计剩余 {driver.remaining_minutes(plan = plan) / 60:.1f} 小时")
            run(entries = plan, plan = plan, runs = runs)
        else:
            for item in ITEM_ORDER:
                # 每种项目开始前重新检查下载，中途下载完成的运行在后面的项目中补上
                runs, plan = current_plan()
                entries = [entry for entry in plan if entry["item"] == item]
                pending = [entry["label"] for entry in entries if not entry["marker"].exists()]
                driver.log(f"{item}：要做 {pending or '无'}；估计全部剩余 {driver.remaining_minutes(plan = plan) / 60:.1f} 小时")
                run(entries = entries, plan = plan, runs = runs)
        runs = discover_runs(runs_root = paths["runs_root"], keys = keys)
        summarize(runs = runs, with_report = True)
    except Stop as stop:
        driver.kill_child()
        driver.release_lock()
        driver.log(f"停下：{stop}；重新运行驱动程序即可续跑")
        driver.set_status(phase = "stopped", current = None)
        return 128 + stop.signum
    except Exception as error:
        driver.kill_child()
        driver.release_lock()
        driver.log(f"出错：{error!r}")
        driver.set_status(phase = "error", error = repr(error), current = None)
        raise
    missing = [key for key in keys if not runs[key]["ready"]]
    summary = paths["out_dir"] / "summary" / "summary.md"
    if failures:
        driver.log(f"结束，有失败的项目：{failures}（重新运行只重做这些）；汇总 {summary}")
        driver.set_status(phase = "done_with_failures", failed = failures, current = None)
        return 1
    if missing:
        driver.log(f"能做的都做完了；还没下载的运行：{missing}（下载后重新运行）；汇总 {summary}")
        driver.set_status(phase = "done_partial", current = None)
        return 3
    driver.log(f"全部完成；汇总 {summary}")
    driver.set_status(phase = "done", current = None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
