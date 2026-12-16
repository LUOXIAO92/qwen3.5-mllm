"""#71 C 组第一轮（纯 CPT 全量微调 + 自生成回放）在 Colab 上的无人值守流程。

用户 2026-11-23 的安排（2B，CPT 格式，AdamW，拼接批次，分词器已按 #77 修正）：

0. 检查输入（模型、分片索引、回放数据、FLEURS 评测清单），打印时间与算力的估计。
1. 冒烟测试（smoke）：回放的单元测试（在 GPU 上，含拼接内核下音频与文本同一行的检查）；C-mix（五组等量，ntp）训练
   100 步，第 1 步另加最长的回放样本测峰值显存（--replay-probe-longest），第 50 步停下再续训到第 100 步，然后按训练配置
   重新模拟抽样器核对续训后取到的样本（pipeline.train.replay verify-log）；C-mix 用 kl32（加尾部项）训练 20 步。任何一项
   失败就停下，长训练不开始。
2. projector：CPT 格式的 2B projector 从随机初始化训练（设置同 t71 的 crit：峰值 3e-3、预热 12,000 步、每 100 步保存），
   训练损失突降的那一步（突降规则同 t71_cpt_run.drop_step）的检查点作为全量微调的起点，随即停止。到第 15,000 步仍未突降
   视为阻塞点。
3. 六个运行依次全量微调 3 万步（语言模型 1e-5、projector 1e-4、预热 1,000 步、每 2,500 步 dev 损失与检查点）并评测：
   C0（不加回放，新的对照）、C-free_raw、C-free_chat、C-cont_raw、C-cont_chat（单一组）、C-mix（五组按 token 等量，含
   free_chat_think），回放比例 r = 0.5，ntp。ASR 数据与 B 组完全相同（同一份清单、同一个训练计划、同一批分片）。
   评测用第 30,000 步（最后）的检查点：
   - FLEURS test 18 种语言，CPT 格式提示（run_eval --prompt-format cpt），汇总时给出错误率与解码失控比例（report）；
   - 指令遵循探针（instruct_probe，聊天格式提问，另用 CPT 格式转写）；
   - 语言模型对 FLEURS 参考文本的每字困惑度（lm_ppl）；
   - 回放差距：五组回放评测集上的每 token NLL 减去参考模型的（replay_gap，前向 KL 估计）；
   - 思考检查：free_chat_think 评测集的 200 条提问开启思考生成（think_check，温度 1、上限见 C71_THINK_MAX_NEW）。
4. 参考模型（未训练的 2B 语言模型）：思考检查、回放差距（应接近 0，核对评测实现）、困惑度，各一次。
5. 汇总：report 的 FLEURS 表格加各运行的回放差距、困惑度、思考检查、探针要点，写到 Drive 的 runs/c71-summary/。

无人值守与续跑：
- 状态写在 $WORK_DIR/c71/status.json，日志 driver.log，两者随时复制到 Drive 的 runs/c71-status/。已完成的阶段记在
  status 的 done 中，重新运行驱动程序时跳过；换了新的 Colab 会话（本地盘清空）时从 Drive 取回状态。
- 训练输出在本地盘，后台每 10 分钟把检查点（projector、日志、回放日志，不含 trainer_state.pt 和
  language_model.safetensors）同步到 Drive 的 runs/<运行名>/，本地只保留最近一个检查点的 language_model.safetensors。
  训练结束或中途停下时，把最近检查点的 trainer_state.pt 复制到 Drive（Drive 上每个运行只留这一份，较早的删除），
  训练完成时再复制最后检查点的 language_model.safetensors。C71_STATE_SYNC_STEPS 大于 0 时，训练中每隔这么多步也把最新的
  trainer_state.pt 同步一次（约 26 GB，Drive 删除的旧文件会进回收站占空间，默认不做）。
- 会话时限：从会话开始起算 C71_DEADLINE_HOURS（默认 23 小时）；Colab 上会话开始取虚拟机启动的时刻，开机时长超过时限的机器取驱动程序启动的时刻（session.py）。训练用 --stop-after-minutes 在时限前保存并停下，
  评测开始前估计放不下就不开始；这时把状态写成 paused、同步到 Drive 后退出（退出码 75），下一个会话重新运行即可从
  Drive 上的 trainer_state.pt 续训。会话意外断开时，正在训练的运行从 Drive 上最近的 trainer_state.pt 续训，没有时
  把 Drive 上的这个运行目录改名为 <运行名>-aborted-<时间> 后从头开始（不删除）。
- 阻塞性错误（冒烟测试失败、训练非正常退出、找不到突降点）时同步并停下，状态为 blocked；单项评测失败只记下，继续。

环境变量（与 t71_cpt_run.py 相同）：REPO、WORK_DIR、DRIVE_DIR、DATASET、PY、INDEX、SHARDS_DRIVE、SHARDS_LOCAL；
回放数据须已由 setup.sh 解到 $DATASET/text/qwen3.5-asr/replay-noloop，FLEURS test 已由 fleurs_prepare 准备在
$WORK_DIR/data/T02。可选：C71_TAG（输出名后缀）、C71_RATIO（默认 0.5）、C71_REPLAY_NORM（asr 或 step，默认 asr，按 token 归一化）、
C71_RUNS（逗号分隔，只跑这些运行，默认第一轮的六个；第二轮的 kl32 运行 c-cont_raw-kl32、c-cont_think-kl32、c-cont_raw-kl32tail、第三轮的 c-cont_raw-kl32tail-lr5e-6、-lr1e-6、第四轮的 LoRA 运行 c-cont_raw-kl32tail-lora32、-lora90 与第五轮加系统提示回放的
c-sys-kl32tail-lora90、c-sys-kl32tail-lr5e-6 要点名）、
C71_SKIP_SMOKE=1、C71_THINK_MAX_NEW（默认 16384）、C71_THINK_ATTENTION（思考检查全注意力层的实现，默认 flash_attention_2）、
C71_DEADLINE_HOURS、C71_CU_PER_HOUR（默认 10，#65 实测的 G4 消耗）、
C71_STATE_SYNC_STEPS、C71_ESTIMATE_ONLY=1（只打印估计后退出）、C71_TRAIN_ONLY=1（只训练：跳过各运行的评测、参考模型的评测和
汇总，训练全部完成后状态为 trained；以后去掉它重新运行驱动程序，只补做评测）。

一整轮的运行（#79，用 #71 小规模测试的配方，c-sys-kl32tail-lr5e-6-full、c-frmix-kl32tail-lr5e-6-full，要点名）：--epochs 1（总步数由训练计划算出，
v2b 为 317,483 步），开始前用 pipeline.replay.topup check 核对回放样本整轮不重复（需要 C71_ASR_TOKENS，默认
$DRIVE_DIR/upload/replay-topup-inputs/asr_tokens-v2b-e0.npy；C71_ALLOW_REPLAY_REPEAT=1 时只记下）；语言模型权重只在每
C71_FULL_KEEP_LM_EVERY（默认 25,000）步和最后一步保留，训练中复制到 Drive；续训状态默认每 C71_FULL_STATE_SYNC_STEPS
（默认 25,000）步同步一次（C71_STATE_SYNC_STEPS 明确给出时以它为准）。一个运行约 21–22 小时，跨两个会话。

用法（Colab 单元格中，环境变量已设置，已运行 setup.sh、fleurs_prepare；见 pipeline/colab/README.md「#71 C 组」）：

    subprocess.Popen([os.environ["PY"], "-m", "pipeline.colab.c_runs"], cwd = REPO, start_new_session = True, ...)
"""

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from pipeline.colab.session import session_started

ENV = os.environ
REPO = Path(ENV.get("REPO", "."))
WORK = Path(ENV.get("WORK_DIR", "/content/work"))
DRIVE = Path(ENV.get("DRIVE_DIR", "/content/drive/MyDrive"))
DATASET = ENV.get("DATASET", "")
PY = ENV.get("PY", sys.executable)
MODEL = REPO / "qwen3.5-2b-mllm"
MANIFEST = f"{DATASET}/audio/qwen3.5-asr/v2/train/manifest-v2b.jsonl"
NOISE = f"{DATASET}/audio/qwen3.5-asr/nonspeech/v2/background.jsonl"
REPLAY_DIR = f"{DATASET}/text/qwen3.5-asr/replay-noloop"
FLEURS = WORK / "data" / "T02"
TAG = ENV.get("C71_TAG", "")
STAGE = WORK / ("c71" + TAG)
STATUS = STAGE / "status.json"
LOG = STAGE / "driver.log"
DRIVE_STATUS = DRIVE / "runs" / ("c71-status" + TAG)
EVAL_ROOT = WORK / "eval" / ("c71" + TAG)
RATIO = ENV.get("C71_RATIO", "0.5")
# 一步损失的分母（train.py --replay-norm）：step 是用户 2026-11-23 的决定；asr 见 pipeline/train/replay.py「损失归一化与实际权重」。
REPLAY_NORM = ENV.get("C71_REPLAY_NORM", "asr")
THINK_MAX_NEW = int(ENV.get("C71_THINK_MAX_NEW", "16384"))
# 思考检查中语言模型全注意力层的实现（think_check --attn-implementation）。用户 2026-11-23 决定所有模型（六个运行与参考模型）
# 一律用 FlashAttention-2；think_check 在它出错时自动改用 sdpa，并在 summary.json 中记下实际的实现。
THINK_ATTENTION = ENV.get("C71_THINK_ATTENTION", "flash_attention_2")
DEADLINE_HOURS = float(ENV.get("C71_DEADLINE_HOURS", "23"))
CU_PER_HOUR = float(ENV.get("C71_CU_PER_HOUR", "10"))
STATE_SYNC_STEPS = int(ENV.get("C71_STATE_SYNC_STEPS", "0"))
# 只训练（用户 2026-11-23：先训练，评测以后在本机或其他平台另做）
TRAIN_ONLY = ENV.get("C71_TRAIN_ONLY", "0") == "1"
# 名字中的 cpt77：CPT 格式、#77 修正后的分词器，与 t71 的输出（旧分词器）区分开。
PROJECTOR_NAME = "v2b-2b-cpt77-projector" + TAG
PROJECTOR_SAVE_EVERY = 100
PROJECTOR_EVAL_EVERY = 2500
MAX_PROJECTOR_STEPS = 15000
FULL_STEPS = 30000
SAVE_EVERY = 2500
ALL_GROUPS = "free_raw=1,free_chat=1,cont_raw=1,cont_chat=1,free_chat_think=1"
RUNS = {
    "c0": None,
    "c-free_raw": "free_raw=1",
    "c-free_chat": "free_chat=1",
    "c-cont_raw": "cont_raw=1",
    "c-cont_chat": "cont_chat=1",
    "c-mix": ALL_GROUPS,
}
# 第二轮：回放损失改用 kl32（参考模型 top-32 的截断前向 KL，不加尾部项，即有偏的近似 KL；用户 2026-11-25 决定试）。
# c-cont_raw-kl32 与第一轮的 c-cont_raw 只差损失，c-cont_think-kl32 另加思考模式的自生成数据。只在 C71_RUNS 中点名时运行。
KL_RUNS = {
    "c-cont_raw-kl32": "cont_raw=1",
    "c-cont_think-kl32": "cont_raw=1,free_chat_think=1",
    "c-cont_raw-kl32tail": "cont_raw=1",
    "c-cont_raw-kl32tail-lr5e-6": "cont_raw=1",
    "c-cont_raw-kl32tail-lr1e-6": "cont_raw=1",
}
# 另加尾部项（train.py --replay-kl-tail）：top-32 之外合成一个桶，目标概率为参考模型的剩余概率（用户 2026-11-25 决定加跑）。
# 续写组参考模型 top-32 之外平均还有 7.2% 的概率，不加尾部时学生的这部分被压向 0。
KL_TAIL_RUNS = {"c-cont_raw-kl32tail", "c-cont_raw-kl32tail-lr5e-6", "c-cont_raw-kl32tail-lr1e-6"}
# 语言模型的峰值学习率（默认 1e-5）。第三轮（用户 2026-11-26）：c-cont_raw-kl32tail 降到 5e-6、1e-6，看训练与验证损失的变化；
# projector 的学习率不变（1e-4）。
LM_LR = {"c-cont_raw-kl32tail-lr5e-6": "5e-6", "c-cont_raw-kl32tail-lr1e-6": "1e-6"}
# 第四轮（用户 2026-11-27）：c-cont_raw-kl32tail 的语言模型改用 LoRA（train.py --language-model-lora-rank，基座冻结，只训练
# 各解码层线性层上的低秩增量和 projector），看能否在保留同样 ASR 能力的同时减轻遗忘。秩 32，以及使 LoRA 参数约为语言模型
# 参数 5% 的秩 90（94,608,000 个，5.03%）；α 等于秩，LoRA 学习率 1e-4，其余设置与 c-cont_raw-kl32tail 相同。在本机训练，
# 登记在这里是为了让 Colab 驱动程序和本机评测（pipeline/eval/c71_local.py、bench_local.py）都能点名。
LORA_RANK = {"c-cont_raw-kl32tail-lora32": 32, "c-cont_raw-kl32tail-lora90": 90}
LORA_LR = "1e-4"
KL_RUNS.update({key: "cont_raw=1" for key in LORA_RANK})
KL_TAIL_RUNS.update(LORA_RANK)
# 第五轮（用户 2026-11-28）：回放加入参考模型从系统轮开始自写的两组（free_sys_chat 接普通回答、free_sys_chat_think 接思考块），
# 保留无系统提示的续写组 cont_raw，按 token 2 : 1 : 1 混合；其余设置与第四轮的 LoRA 秩 90、第三轮的全量微调 5e-6 相同
# （kl32 加尾部项），看系统提示词的遵循能否恢复。在本机训练，登记在这里是为了让本机评测（c71_local、bench_local、
# sysprompt_local）能点名。
SYS_REPLAY = "cont_raw=2,free_sys_chat=1,free_sys_chat_think=1"
SYS_RUNS = ("c-sys-kl32tail-lora90", "c-sys-kl32tail-lr5e-6")
KL_RUNS.update({key: SYS_REPLAY for key in SYS_RUNS})
KL_TAIL_RUNS.update(SYS_RUNS)
LORA_RANK["c-sys-kl32tail-lora90"] = 90
LM_LR["c-sys-kl32tail-lr5e-6"] = "5e-6"
# 第六轮（用户 2026-11-28）：把回放的基础组从续写 cont_raw 换成无模板自由生成 free_raw（连文档开头都不需要，数据成本最低），
# 全量微调、语言模型学习率 5e-6、kl32 加尾部项，在本机训练（8 位 AdamW 状态，与 c-sys-kl32tail-lr5e-6 相同）：
# c-free_raw-kl32tail-lr5e-6 只用 free_raw；c-frsys-kl32tail-lr5e-6 为 free_raw : 系统非思考 : 系统思考 = 2 : 1 : 1。
FREE_RUNS = {
    "c-free_raw-kl32tail-lr5e-6": "free_raw=1",
    "c-frsys-kl32tail-lr5e-6": "free_raw=2,free_sys_chat=1,free_sys_chat_think=1",
}
KL_RUNS.update(FREE_RUNS)
KL_TAIL_RUNS.update(FREE_RUNS)
LM_LR.update({key: "5e-6" for key in FREE_RUNS})
# 第四轮在本机用 8 位 AdamW 状态训练的 c-sys-kl32tail-lr5e-6 改名为 -8bit 保留（归档与评测目录同样改名）；c-sys-kl32tail-lr5e-6
# 改为用默认精度重训（--lm-blocks-to-swap 11，主机内存中的梯度累加），与第三轮 Colab 的 c-cont_raw-kl32tail-lr5e-6 只差回放数据。
KL_RUNS["c-sys-kl32tail-lr5e-6-8bit"] = SYS_REPLAY
KL_TAIL_RUNS.add("c-sys-kl32tail-lr5e-6-8bit")
LM_LR["c-sys-kl32tail-lr5e-6-8bit"] = "5e-6"
# 第七轮（用户 2026-11-30）：以 free_raw 为主，各加少量自写对话、系统提示词对话、系统提示词思考和 cont_raw（按 token 4 : 1 : 1 : 1 : 1），
# 看能否在数据成本接近只用 free_raw 的情况下兼顾 c-frsys 的文本能力与 c-sys 的困惑度、思考和音频指令遵循。其余与第六轮相同（默认精度）。
MIX_RUN = "c-frmix-kl32tail-lr5e-6"
KL_RUNS[MIX_RUN] = "free_raw=4,free_chat=1,free_sys_chat=1,free_sys_chat_think=1,cont_raw=1"
KL_TAIL_RUNS.add(MIX_RUN)
LM_LR[MIX_RUN] = "5e-6"
# #79（用户 2026-12-01，用 #71 小规模测试找到的配方做全数据训练）：c-sys（cont_raw : 系统 : 系统思考 = 2 : 1 : 1）与 c-frmix 两个配方各训练一整轮（v2b 共 317,483 步，
# 由训练计划算出：--epochs 1，余弦日程覆盖整轮，预热 1,000 步与学习率同 3 万步的运行），回放数据含补充生成的 topup1
# （pipeline/replay/topup.py、pipeline/colab/replay_topup.py），一次训练中没有回放样本重复，开始前用 topup check 核对。
# 检查点仍每 2,500 步保存（续训用，trainer_state.pt 只留最近一个）；language_model.safetensors 只在每 FULL_KEEP_LM_EVERY 步
# 和最后一步保留，同步到 Drive 供评测。
FULL_EPOCH_RUNS = {
    "c-sys-kl32tail-lr5e-6-full": SYS_REPLAY,
    "c-frmix-kl32tail-lr5e-6-full": KL_RUNS[MIX_RUN],
}
LM_LR.update({key: "5e-6" for key in FULL_EPOCH_RUNS})
# #80（用户 2026-12-07）：c-frmix 回放配方、语言模型峰值学习率 1e-6 的一整轮，其余设置与 c-frmix-kl32tail-lr5e-6-full 逐项相同。
# 在本机开始训练（<工作目录>/data/T80/run_full_local.sh），用户 12-10 决定从本机停下的第 216,641 步起改在 Colab 上续训：
# 本机的检查点（trainer_state.pt 等）已上传到 Drive 的 runs/v2b-2b-cpt77-c-frmix-kl32tail-lr1e-6-full/，由 restore_run 取回。
FULL_EPOCH_RUNS["c-frmix-kl32tail-lr1e-6-full"] = KL_RUNS[MIX_RUN]
LM_LR["c-frmix-kl32tail-lr1e-6-full"] = "1e-6"
KL_RUNS.update(FULL_EPOCH_RUNS)
KL_TAIL_RUNS.update(FULL_EPOCH_RUNS)
FULL_KEEP_LM_EVERY = int(ENV.get("C71_FULL_KEEP_LM_EVERY", "25000"))
# 一整轮的运行跨两个会话、无人值守：训练中每隔这么多步把续训状态同步到 Drive（会话意外断开时最多损失这么多步）。
# C71_STATE_SYNC_STEPS 明确给出时以它为准。
FULL_STATE_SYNC_STEPS = int(ENV.get("C71_FULL_STATE_SYNC_STEPS", "25000"))
# 一整轮中每一步的 ASR 损失 token 数（topup.py asr-tokens 的输出），用来在开始前核对回放样本不重复
ASR_TOKENS = Path(ENV.get("C71_ASR_TOKENS", str(DRIVE / "upload" / "replay-topup-inputs" / "asr_tokens-v2b-e0.npy")))
# #84（用户 2026-12-14）：全模态纯 OPD（rkl32 加尾部项）+ 三路抗重复 DPO，800 步（每 100 步保存，每 200 步保留语言模型权重），
# 在本机训练（pipeline/opd/run_t84.py），没有第 30,000 步的检查点；登记在这里是为了让本机评测（c71_local、bench_local、sysprompt_local）能点名。
# #88（用户 2026-12-15）：1.0 秒音频时间锚点下纯音频特权教师自回放 + 严格穿帮过滤 + 硬标签 CE 小规模验证（pipeline/opd/run_t88.py），
# 同样没有第 30,000 步检查点，需以 <运行>@<步数> 点名评测。
OPD_RUNS = {
    "opd84-cjk-av-rkl32-dpo-800": None,
    "sft88-audio-ce-1s": None,
}
KL_TAIL_RUNS.add("opd84-cjk-av-rkl32-dpo-800")
LM_LR["opd84-cjk-av-rkl32-dpo-800"] = "1e-6"
LM_LR["sft88-audio-ce-1s"] = "1e-6"
ALL_RUNS = {**RUNS, **KL_RUNS, **OPD_RUNS}
SELECTED = [key for key in ENV.get("C71_RUNS", ",".join(RUNS)).split(",") if key]
UNKNOWN = [key for key in SELECTED if key not in ALL_RUNS]
if UNKNOWN:
    raise SystemExit(f"C71_RUNS 中有未知的运行：{UNKNOWN}，可选 {list(ALL_RUNS)}")


def replay_loss(key):
    """运行 key 的回放损失：KL_RUNS 中的为 kl32，其余为 ntp。"""
    return "kl32" if key in KL_RUNS else "ntp"
# 训练结束、停下后留给同步 trainer_state.pt（约 26 GB）和写状态的时间（分钟）。
RESERVE_MINUTES = 40
# 时限的起点：Colab 上为虚拟机启动的时刻（session.py）
STARTED = session_started(deadline_hours = DEADLINE_HOURS)

# 时间估计（分钟）。训练速度取 t71 crit（CPT 格式，拼接批次，G4）：每秒约 5.5 步、3 万步约 100 分钟，另加每 2,500 步的
# dev 损失和检查点；回放 r = 0.5 时语言模型一侧多出约 10–15% 的 token，另有长样本的纯文本微批，估计慢 15%。冒烟测试后按
# 实测速度重估。评测按本机与 G4 的已有用时估计。
ESTIMATE = {
    "shards_first_copy": 18,
    "smoke": 15,
    "projector": 12,
    "train_c0": 110,
    "train_replay": 127,
    # 一整轮：G4 上 3 万步的回放运行实测约 122 分钟（含每 2,500 步的 dev 损失与检查点），按步数放大，另加每个会话开始的准备
    "train_full": 122 * 317483 / 30000 + 30,
    "eval_fleurs": 15,
    "eval_probe": 15,
    "eval_lm_ppl": 3,
    "eval_replay_gap": 6,
    "eval_think": 16 * THINK_MAX_NEW / 16384 + 2,
}


def train_log(out):
    """训练日志 train_log.jsonl 的各行（正在写入的最后一行跳过）。与 t71_cpt_run.py 相同。"""
    path = Path(out) / "train_log.jsonl"
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding = "utf-8").splitlines():
        try:
            rows.append(json.loads(s = line))
        except json.JSONDecodeError:
            pass
    return rows


def drop_step(rows):
    """训练损失突降的步数：第 1,000 步以后，第一次低于第 500–1,500 步损失中位数的 0.6 倍；没有则返回 None。与 t71 相同。"""
    early = sorted(row["loss"] for row in rows if 500 <= row["step"] <= 1500)
    if len(early) < 3:
        return None
    plateau = early[len(early) // 2]
    for row in rows:
        if row["step"] >= 1000 and row["loss"] < 0.6 * plateau:
            return row["step"]
    return None


def checkpoints(out):
    """已经完整保存的检查点步数（有 projector.safetensors 的 checkpoint-<步数> 目录）。"""
    steps = []
    for path in Path(out).glob(pattern = "checkpoint-*"):
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match and (path / "projector.safetensors").exists():
            steps.append(int(match.group(1)))
    return sorted(steps)


def trainer_pid(out):
    """训练程序本身的进程号（以虚拟环境的 python 开头，不匹配外层的 flock）。"""
    result = subprocess.run(args = ["pgrep", "-f", f"^{PY} -m pipeline.train.train .*{out}"], capture_output = True, text = True)
    pids = [int(pid) for pid in result.stdout.split()]
    return pids[0] if pids else None


class Pause(Exception):
    """会话时限前停下，下一个会话接着做。"""


class Blocked(Exception):
    """阻塞性错误：停下等协调者处理。"""


def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush = True)
    with open(file = LOG, mode = "a", encoding = "utf-8") as handle:
        handle.write(line + "\n")


def read_status():
    return json.loads(s = STATUS.read_text(encoding = "utf-8")) if STATUS.exists() else {}


def set_status(**fields):
    status = read_status()
    status.update(fields)
    status["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATUS.write_text(data = json.dumps(obj = status, ensure_ascii = False, indent = 1), encoding = "utf-8")
    push_status()


def mark_done(key, **fields):
    status = read_status()
    done = status.get("done", [])
    if key not in done:
        done.append(key)
    set_status(done = done, **fields)


def is_done(key):
    return key in read_status().get("done", [])


def push_status():
    DRIVE_STATUS.mkdir(parents = True, exist_ok = True)
    for path in (STATUS, LOG):
        if path.exists():
            shutil.copy2(src = path, dst = DRIVE_STATUS / path.name)


def restore_status():
    """新会话本地没有状态时，从 Drive 取回。"""
    STAGE.mkdir(parents = True, exist_ok = True)
    for name in ("status.json", "driver.log"):
        remote = DRIVE_STATUS / name
        if not (STAGE / name).exists() and remote.exists():
            shutil.copy2(src = remote, dst = STAGE / name)


def remaining_minutes():
    return DEADLINE_HOURS * 60 - (time.time() - STARTED) / 60


def need(minutes, what):
    """剩余时间放不下 minutes 分钟的 what 时停下（Pause）。"""
    left = remaining_minutes()
    if left < minutes + 10:
        raise Pause(f"会话剩余约 {left:.0f} 分钟，不够{what}（估计 {minutes:.0f} 分钟）")


def estimate(train_minutes = None):
    """各阶段的估计用时与算力，没有完成的阶段计入合计。"""
    train_c0 = ESTIMATE["train_c0"] if train_minutes is None else train_minutes[0]
    train_replay = ESTIMATE["train_replay"] if train_minutes is None else train_minutes[1]
    per_eval = sum(ESTIMATE[key] for key in ESTIMATE if key.startswith("eval_"))
    stages = {"smoke": ESTIMATE["shards_first_copy"] + ESTIMATE["smoke"], "projector": ESTIMATE["projector"]}
    if ENV.get("C71_SKIP_SMOKE") == "1":
        # 不做冒烟测试时只剩第一次复制常驻分片
        stages["smoke"] = ESTIMATE["shards_first_copy"]
    for key in SELECTED:
        if key in FULL_EPOCH_RUNS:
            stages[f"train:{key}"] = ESTIMATE["train_full"]
        else:
            stages[f"train:{key}"] = train_c0 if ALL_RUNS[key] is None else train_replay
        if not TRAIN_ONLY:
            stages[f"eval:{key}"] = per_eval
    if not TRAIN_ONLY:
        stages["ref"] = ESTIMATE["eval_think"] + ESTIMATE["eval_replay_gap"] + ESTIMATE["eval_lm_ppl"]
    remaining = {key: value for key, value in stages.items() if not is_done(key)}
    hours = sum(remaining.values()) / 60
    return {
        "stages_minutes": {key: round(number = value) for key, value in stages.items()},
        "remaining_hours": round(number = hours, ndigits = 1),
        "remaining_compute_units": round(number = hours * CU_PER_HOUR),
        "cu_per_hour": CU_PER_HOUR,
    }


def background(command, log_file, env = None):
    handle = open(file = log_file, mode = "a")
    return subprocess.Popen(
        args = command,
        cwd = REPO,
        stdin = subprocess.DEVNULL,
        stdout = handle,
        stderr = subprocess.STDOUT,
        start_new_session = True,
        env = env,
    )


def run_logged(command, log_file, env = None):
    """前台运行，输出追加到 log_file，返回退出码。"""
    with open(file = log_file, mode = "a") as handle:
        return subprocess.run(
            args = command,
            cwd = REPO,
            stdout = handle,
            stderr = subprocess.STDOUT,
            env = env,
            check = False,
        ).returncode


def window(out, ahead_steps = 10000):
    """为 out 维护分片窗口（先停掉旧的窗口程序）。领先 1 万步、预算 80 GB，避免 t71 时窗口预取过远占满本地盘。"""
    subprocess.run(args = ["pkill", "-f", "pipeline.colab.shard_window run"], check = False)
    common = [
        "--index", ENV["INDEX"],
        "--source", ENV["SHARDS_DRIVE"],
        "--pool-dir", ENV["SHARDS_LOCAL"] + "/pool",
        "--window-dir", ENV["SHARDS_LOCAL"] + "/window",
        "--output-dir", str(out),
    ]
    code = run_logged(command = [PY, "-m", "pipeline.colab.shard_window", "prepare"] + common, log_file = WORK / "shard_window.log")
    if code != 0:
        raise Blocked(f"分片窗口准备失败（退出码 {code}），见 shard_window.log")
    return background(
        command = [PY, "-m", "pipeline.colab.shard_window", "run"] + common + [
            "--ahead-steps", str(ahead_steps),
            "--disk-budget-gb", "80",
        ],
        log_file = WORK / "shard_window.log",
    )


def train_command(out, extra):
    return [
        "pipeline/train/run.sh", MANIFEST, "original", str(out),
        "--model-dir", str(MODEL),
        "--prompt-format", "cpt",
        "--noise-manifest", NOISE,
        "--audio-shards", ENV["INDEX"],
        "--audio-shard-dirs", ENV["SHARDS_LOCAL"] + "/window:" + ENV["SHARDS_LOCAL"] + "/pool",
        "--audio-shard-fallback", ENV["SHARDS_DRIVE"],
        "--num-workers", "16",
        "--pack-sequences",
        "--rows-cache-dir", str(WORK / "rows" / "v2b-2b"),
    ] + extra


def replay_arguments(spec, loss = "ntp", tail = False):
    if spec is None:
        return []
    return [
        "--replay-dir", REPLAY_DIR,
        "--replay-groups", spec,
        "--replay-ratio", RATIO,
        "--replay-loss", loss,
        "--replay-norm", REPLAY_NORM,
    ] + (["--replay-kl-tail"] if tail else [])


def full_arguments(init, lm_lr = "1e-5", lora_rank = None, full_epoch = False):
    """全量微调的参数；lora_rank 给出时语言模型改用这个秩的 LoRA（学习率 LORA_LR），其余不变。full_epoch 为真时训练一整轮：
    步数由训练计划算出（--epochs 1，余弦日程覆盖整轮），较早检查点的语言模型权重只在每 FULL_KEEP_LM_EVERY 步保留。"""
    language = (
        ["--train-language-model", "--language-model-lr", lm_lr] if lora_rank is None
        else ["--language-model-lora-rank", str(lora_rank), "--language-model-lora-lr", LORA_LR]
    )
    length = ["--epochs", "1", "--keep-language-model-every", str(FULL_KEEP_LM_EVERY)] if full_epoch else ["--max-steps", str(FULL_STEPS)]
    return language + [
        "--lr", "1e-4", "--warmup-steps", "1000",
        *length, "--eval-every", str(SAVE_EVERY), "--save-every", str(SAVE_EVERY),
        "--init-projector", str(init),
    ]


def progress(out):
    try:
        return json.loads(s = (Path(out) / "progress.json").read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return {}


def rsync(source, target, excludes = ()):
    Path(target).mkdir(parents = True, exist_ok = True)
    command = ["rsync", "-a"]
    for pattern in excludes:
        command += ["--exclude", pattern]
    return subprocess.run(args = command + [f"{source}/", f"{target}/"], check = False).returncode


# 定期同步时不传的文件：续训状态与语言模型权重只在停下、结束时复制；latest 只在 Drive 上有对应的续训状态时才写。
PERIODIC_EXCLUDES = ("trainer_state.pt", "language_model.safetensors", "dataset", "latest", "*.tmp")


def same_size(local, remote):
    return Path(remote).exists() and Path(remote).stat().st_size == Path(local).stat().st_size


def copy_to_drive(src, dst):
    """把 src 复制成 dst（先写 dst.tmp 再改名）。先打开源文件再复制：训练程序保存下一个检查点时会删掉较早的 trainer_state.pt，
    打开之后被删也能读完（2026-12-01 第 75,000 步的同步因复制途中源文件被删而出错，见 #79）。源文件已经不在时返回 False。"""
    try:
        reader = open(src, "rb")
    except FileNotFoundError:
        return False
    tmp = Path(str(dst) + ".tmp")
    with reader:
        size = os.fstat(reader.fileno()).st_size
        with open(tmp, "wb") as writer:
            shutil.copyfileobj(reader, writer, 64 << 20)
    if tmp.stat().st_size != size:
        raise OSError(f"{tmp} 大小 {tmp.stat().st_size}，应为 {size}")
    os.replace(src = tmp, dst = dst)
    return True


def prune_local(out, name = None, keep_lm_every = 0):
    """本地只留最近一个检查点的 language_model.safetensors（评测用最后一个检查点，较早的不再需要）。keep_lm_every 大于 0 时
    （一整轮的运行）步数是它的整数倍的检查点要留给评测：Drive 上有同样大小的副本（push_models）之后才删本地的。"""
    steps = checkpoints(out = out)
    for step in steps[:-1]:
        path = Path(out) / f"checkpoint-{step:07d}" / "language_model.safetensors"
        if not path.exists():
            continue
        if keep_lm_every > 0 and step % keep_lm_every == 0:
            if not same_size(local = path, remote = DRIVE / "runs" / name / path.parent.name / path.name):
                continue
        path.unlink()


def push_models(out, name, keep_lm_every):
    """一整轮的运行：把步数是 keep_lm_every 整数倍的检查点的 language_model.safetensors 复制到 Drive（先写 .tmp 再改名），
    返回复制的检查点。最近的检查点也是整数倍时同样复制（它的 trainer_state.pt 仍由 push_state 处理）。"""
    copied = []
    if keep_lm_every <= 0:
        return copied
    for step in checkpoints(out = out):
        if step % keep_lm_every != 0:
            continue
        local = Path(out) / f"checkpoint-{step:07d}" / "language_model.safetensors"
        remote = DRIVE / "runs" / name / local.parent.name / local.name
        if not local.exists() or same_size(local = local, remote = remote):
            continue
        remote.parent.mkdir(parents = True, exist_ok = True)
        if copy_to_drive(src = local, dst = remote):
            copied.append(step)
    return copied


def push_state(out, name, with_model = False):
    """把最近检查点的 trainer_state.pt（与 with_model 时的 language_model.safetensors）复制到 Drive，再写 Drive 上的
    latest，删掉 Drive 上较早检查点的 trainer_state.pt。"""
    out = Path(out)
    target = DRIVE / "runs" / name
    rsync(source = out, target = target, excludes = PERIODIC_EXCLUDES)
    if not (out / "latest").exists():
        return None
    latest = (out / "latest").read_text().strip()
    names = ["trainer_state.pt"] + (["language_model.safetensors"] if with_model else [])
    for file_name in names:
        local = out / latest / file_name
        remote = target / latest / file_name
        if local.exists() and not same_size(local = local, remote = remote):
            remote.parent.mkdir(parents = True, exist_ok = True)
            if not copy_to_drive(src = local, dst = remote):
                # 复制前训练程序已保存了更新的检查点并删掉了这一份，下次同步时再复制新的
                return None
    if not (target / latest / "trainer_state.pt").exists():
        return None
    (target / "latest").write_text(data = latest + "\n")
    # 较早检查点的续训状态与中途留下的 .tmp 一起删掉
    for state in target.glob(pattern = "checkpoint-*/trainer_state.pt*"):
        if state.parent.name != latest:
            state.unlink()
    return latest


def sync_loop(out, name, stop, keep_lm_every = 0, state_sync_steps = None):
    """训练期间每 10 分钟同步一次（不含大文件）并清理本地较早的语言模型权重；state_sync_steps（默认 C71_STATE_SYNC_STEPS）
    大于 0 时按步数同步续训状态。keep_lm_every 大于 0 时（一整轮的运行）另把整数倍步数的语言模型权重复制到 Drive。"""
    state_sync_steps = STATE_SYNC_STEPS if state_sync_steps is None else state_sync_steps
    # 续训的会话从取回的检查点算起，不在开始后的第一个检查点就再同步一次
    last_state_step = (checkpoints(out = out) or [0])[-1]
    while not stop.wait(timeout = 600):
        # 出错时记下、下一轮再试：线程停掉后训练照常进行，但不再有中途的同步（#79 第 75,000 步）
        try:
            if keep_lm_every > 0:
                copied = push_models(out = out, name = name, keep_lm_every = keep_lm_every)
                if copied:
                    log(f"{name}：第 {copied} 步的 language_model.safetensors 已复制到 Drive")
            if rsync(source = out, target = DRIVE / "runs" / name, excludes = PERIODIC_EXCLUDES) == 0:
                prune_local(out = out, name = name, keep_lm_every = keep_lm_every)
            steps = checkpoints(out = out)
            if state_sync_steps > 0 and steps and steps[-1] >= last_state_step + state_sync_steps:
                if push_state(out = out, name = name) is not None:
                    last_state_step = steps[-1]
        except Exception as error:
            log(f"{name}：同步出错，下一轮再试：{error!r}")


def restore_run(out, name):
    """新会话中本地没有这个运行的输出时，从 Drive 取回可以续训的部分。返回是否取回。"""
    out = Path(out)
    remote = DRIVE / "runs" / name
    if (out / "progress.json").exists() or not remote.exists():
        return False
    states = sorted(remote.glob(pattern = "checkpoint-*/trainer_state.pt"))
    if not states:
        aside = remote.with_name(f"{name}-aborted-{time.strftime('%Y%m%d-%H%M%S')}")
        remote.rename(target = aside)
        log(f"{name}：Drive 上没有可续训的 trainer_state.pt，原目录改名为 {aside.name}，从头开始")
        return False
    latest = states[-1].parent.name
    rsync(source = remote, target = out, excludes = ("language_model.safetensors",))
    (out / "latest").write_text(data = latest + "\n")
    log(f"{name}：从 Drive 取回，续训起点 {latest}")
    return True


def run_training(name, extra, stop_check = None, keep_lm_every = 0, state_sync_steps = None):
    """训练一个运行（续训安全），返回 progress。stop_check(out) 返回真时向训练程序发 SIGTERM（projector 阶段用）。
    keep_lm_every、state_sync_steps 见 sync_loop（一整轮的运行用）。"""
    out = WORK / "runs" / name
    out.mkdir(parents = True, exist_ok = True)
    restore_run(out = out, name = name)
    if progress(out = out).get("status") == "finished":
        log(f"{name} 已训练完成")
        return progress(out = out)
    minutes = int(remaining_minutes() - RESERVE_MINUTES)
    if minutes < 30:
        raise Pause(f"会话剩余时间不够训练 {name}")
    window_proc = window(out = out)
    stop_sync = threading.Event()
    sync_thread = threading.Thread(
        target = sync_loop,
        kwargs = {
            "out": out,
            "name": name,
            "stop": stop_sync,
            "keep_lm_every": keep_lm_every,
            "state_sync_steps": state_sync_steps,
        },
        daemon = True,
    )
    sync_thread.start()
    proc = background(
        command = train_command(out = out, extra = extra + ["--stop-after-minutes", str(minutes)]),
        log_file = WORK / f"{name}.log",
    )
    stopped_early = False
    while proc.poll() is None:
        time.sleep(30)
        if stop_check is not None and not stopped_early and stop_check(out):
            pid = trainer_pid(out = out)
            if pid:
                os.kill(pid, signal.SIGTERM)
            stopped_early = True
    stop_sync.set()
    sync_thread.join(timeout = 900)
    window_proc.terminate()
    state = progress(out = out)
    if keep_lm_every > 0:
        push_models(out = out, name = name, keep_lm_every = keep_lm_every)
        prune_local(out = out, name = name, keep_lm_every = keep_lm_every)
    push_state(out = out, name = name, with_model = state.get("status") == "finished")
    shutil.copy2(src = WORK / f"{name}.log", dst = DRIVE / "runs" / name / f"{name}.log")
    state["exit_code"] = proc.returncode
    state["stopped_early"] = stopped_early
    return state


def train_stats(out, until_step = None):
    """训练日志的要点：最后的 dev 损失、平均速度、峰值显存、回放的实际比例（兼容 OPD 训练日志）。

    until_step 给出时只看到这一步为止的日志（本机评测在中间的检查点上评测时，取这个检查点时的 dev 损失等）。
    """
    rows = train_log(out = out)
    if until_step is not None:
        rows = [row for row in rows if row.get("step", 0) <= until_step]
    if not rows:
        return {}
    speeds = [row["it_per_s"] for row in rows if row.get("it_per_s")]
    mems = [
        row["mem_gb"] if row.get("mem_gb") is not None else (row.get("max_memory_allocated_gib") or 0)
        for row in rows
    ]
    last = rows[-1]
    stats = {
        "last_step": last.get("step"),
        "it_per_s": round(number = sum(speeds) / len(speeds), ndigits = 3) if speeds else None,
        "max_mem_gb": max(mems),
        "train_loss": last.get("loss") if "loss" in last else last.get("opd_loss"),
    }
    for key in ("replay_loss", "replay_ratio_total", "replay_grad_share", "opd_loss", "opd_nll", "dpo_loss"):
        if key in last:
            stats[key] = last[key]
    eval_path = Path(out) / "eval_log.jsonl"
    if eval_path.exists():
        lines = [json.loads(s = line) for line in eval_path.read_text(encoding = "utf-8").splitlines() if line.strip()]
        if until_step is not None:
            lines = [line for line in lines if line["step"] <= until_step]
        if lines:
            stats["dev_loss"] = round(number = lines[-1]["overall"]["loss"], ndigits = 4)
            stats["dev_step"] = lines[-1]["step"]
    return stats


def has_replay_loss(rows):
    """日志中至少一行有有限的回放损失。回放按预算整条取样，某一段日志（例如 kl32 冒烟测试的第 11–20 步）可能正好没有取到回放，
    只看最后一行会误判。"""
    return any(row.get("replay_loss") is not None and math.isfinite(row["replay_loss"]) for row in rows)


def phase_smoke():
    log("冒烟测试：回放单元测试（GPU）")
    smoke = STAGE / "smoke"
    smoke.mkdir(parents = True, exist_ok = True)
    env = dict(ENV, REPLAY_DIR = REPLAY_DIR)
    code = run_logged(
        command = [PY, "-m", "unittest", "pipeline.train.tests.test_replay", "pipeline.eval.tests.test_replay_evals"],
        log_file = smoke / "unittest.log",
        env = env,
    )
    if code != 0:
        raise Blocked("回放单元测试失败，见 smoke/unittest.log")
    results = {}
    # 1. C-mix ntp：100 步，第 50 步停下再续训；第一步另加最长样本测峰值显存
    out = WORK / "smoke-c71" / "mix-ntp"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents = True)
    window_proc = window(out = out)
    base = train_command(out = out, extra = [
        "--train-language-model", "--language-model-lr", "1e-5", "--lr", "1e-4", "--warmup-steps", "10",
        "--max-steps", "100", "--eval-every", "0", "--save-every", "50", "--log-every", "10",
    ] + replay_arguments(spec = ALL_GROUPS))
    first = run_logged(command = base + ["--stop-at-step", "50", "--replay-probe-longest"], log_file = smoke / "mix-ntp.log")
    second = run_logged(command = base, log_file = smoke / "mix-ntp.log")
    rows = train_log(out = out)
    results["ntp"] = {
        "exit_codes": [first, second],
        "status": progress(out = out).get("status"),
        "probe_step_mem_gb": rows[0].get("mem_gb") if rows else None,
        **train_stats(out = out),
    }
    verify = subprocess.run(
        args = [PY, "-m", "pipeline.train.replay", "verify-log", str(out)],
        cwd = REPO,
        capture_output = True,
        text = True,
        check = False,
    )
    results["ntp"]["verify_log"] = verify.stdout.strip()[-500:]
    bad = (
        first != 75 or second != 0 or results["ntp"]["status"] != "finished" or verify.returncode != 0
        or not has_replay_loss(rows = rows)
    )
    # 2. C-mix kl32（加尾部项）：20 步
    out_kl = WORK / "smoke-c71" / "mix-kl"
    if out_kl.exists():
        shutil.rmtree(out_kl)
    out_kl.mkdir(parents = True)
    code = run_logged(command = train_command(out = out_kl, extra = [
        "--train-language-model", "--language-model-lr", "1e-5", "--lr", "1e-4", "--warmup-steps", "10",
        "--max-steps", "20", "--eval-every", "0", "--save-every", "20", "--log-every", "10", "--replay-kl-tail",
    ] + replay_arguments(spec = ALL_GROUPS, loss = "kl32")), log_file = smoke / "mix-kl.log")
    window_proc.terminate()
    rows_kl = train_log(out = out_kl)
    results["kl32"] = {"exit_code": code, "status": progress(out = out_kl).get("status"), **train_stats(out = out_kl)}
    replay_rows = [row for row in rows_kl if row.get("replay_loss") is not None]
    if replay_rows:
        results["kl32"]["replay_loss"] = replay_rows[-1]["replay_loss"]
        results["kl32"]["replay_nll"] = replay_rows[-1].get("replay_nll")
    bad = bad or code != 0 or not has_replay_loss(rows = rows_kl)
    for directory in (out, out_kl):
        rsync(source = directory, target = DRIVE_STATUS / "smoke" / directory.name, excludes = ("trainer_state.pt", "language_model.safetensors", "dataset"))
    rsync(source = smoke, target = DRIVE_STATUS / "smoke")
    log(f"冒烟测试结果：{json.dumps(obj = results, ensure_ascii = False)}")
    if bad:
        set_status(smoke = results)
        raise Blocked("冒烟测试没有通过，见 smoke/ 下的日志")
    # 按实测速度重估回放运行的训练用时：取最后一个日志窗口（第 91–100 步）的速度，另加 dev 损失与检查点约 15 分钟
    speed = rows[-1].get("it_per_s") if rows else None
    if speed:
        ESTIMATE["train_replay"] = FULL_STEPS / speed / 60 + 15
    for directory in (out, out_kl):
        shutil.rmtree(directory, ignore_errors = True)
    mark_done("smoke", smoke = results, smoke_it_per_s = speed)


def phase_projector():
    log("projector：CPT 格式，从随机初始化开始，取训练损失突降那一步的检查点")
    found = {}

    def stop_check(out):
        rows = train_log(out = out)
        if "step" not in found:
            step = drop_step(rows = rows)
            if step is not None:
                found["step"] = step
                log(f"训练损失在第 {step} 步突降")
        if "step" in found:
            return any(step >= found["step"] for step in checkpoints(out = out))
        return False

    out = WORK / "runs" / PROJECTOR_NAME
    if out.exists() and progress(out = out).get("status") != "finished":
        # 上次没跑完（例如会话中断）：projector 阶段很短，从头再来，旧的输出改名保留
        aside = out.with_name(f"{PROJECTOR_NAME}-aborted-{time.strftime('%Y%m%d-%H%M%S')}")
        out.rename(target = aside)
    remote = DRIVE / "runs" / PROJECTOR_NAME
    if remote.exists():
        remote.rename(target = remote.with_name(f"{PROJECTOR_NAME}-aborted-{time.strftime('%Y%m%d-%H%M%S')}"))
    need(minutes = ESTIMATE["projector"], what = "训练 projector")
    state = run_training(
        name = PROJECTOR_NAME,
        extra = [
            "--epochs", "1", "--warmup-steps", "12000", "--eval-every", str(PROJECTOR_EVAL_EVERY),
            "--save-every", str(PROJECTOR_SAVE_EVERY), "--stop-at-step", str(MAX_PROJECTOR_STEPS),
        ],
        stop_check = stop_check,
    )
    rows = train_log(out = out)
    if "step" not in found:
        found_step = drop_step(rows = rows)
        if found_step is None:
            raise Blocked(f"阻塞点：到第 {rows[-1]['step'] if rows else 0} 步训练损失仍未突降（退出码 {state.get('exit_code')}）")
        found["step"] = found_step
    after = [step for step in checkpoints(out = out) if step >= found["step"]]
    if not after:
        raise Blocked(f"突降在第 {found['step']} 步，但没有之后的检查点")
    chosen = after[0]
    init = DRIVE / "runs" / PROJECTOR_NAME / f"checkpoint-{chosen:07d}"
    if not (init / "projector.safetensors").exists():
        raise Blocked(f"Drive 上没有 {init}/projector.safetensors")
    mark_done(
        "projector",
        drop_step = found["step"],
        projector_checkpoint = chosen,
        projector_init = str(init),
    )
    log(f"projector 起点：第 {chosen} 步（突降在第 {found['step']} 步）")


def run_name(key):
    return f"v2b-2b-cpt77-{key}{TAG}"


def total_steps(name):
    """运行的总步数：训练配置 train_config.json 中的 total_steps（一整轮的运行由训练计划算出），没有时为 FULL_STEPS。"""
    for directory in (WORK / "runs" / name, DRIVE / "runs" / name):
        config = load_json(path = directory / "train_config.json")
        if config and config.get("total_steps"):
            return int(config["total_steps"])
    return FULL_STEPS


def final_checkpoint(name):
    """最后一个检查点（3 万步的运行为第 30,000 步，一整轮的为最后一步）的目录：本地有语言模型权重时用本地，否则用 Drive 上的。"""
    step = total_steps(name = name)
    local = WORK / "runs" / name / f"checkpoint-{step:07d}"
    if (local / "language_model.safetensors").exists():
        return local
    remote = DRIVE / "runs" / name / f"checkpoint-{step:07d}"
    if (remote / "language_model.safetensors").exists():
        return remote
    raise Blocked(f"找不到 {name} 第 {step} 步的 language_model.safetensors")


def check_replay_pool(key):
    """一整轮的运行开始前，用回放目录中的全部样本（含补充生成的）按每步的 ASR token 数模拟一整轮（topup.py check），
    有组会重复取样时停下（阻塞）。C71_ALLOW_REPLAY_REPEAT=1 时只记下。"""
    if not ASR_TOKENS.exists():
        raise Blocked(f"找不到每步的 ASR token 数 {ASR_TOKENS}（topup.py asr-tokens 的输出，C71_ASR_TOKENS 可改路径），无法核对回放样本是否重复")
    result = subprocess.run(
        args = [
            PY, "-m", "pipeline.replay.topup", "check",
            "--asr-tokens", str(ASR_TOKENS),
            "--replay-dir", REPLAY_DIR,
            "--groups", ALL_RUNS[key],
            "--ratio", RATIO,
        ],
        cwd = REPO,
        capture_output = True,
        text = True,
        check = False,
    )
    lines = result.stdout.strip().splitlines()
    report = json.loads(s = lines[-1]) if lines else {}
    log(f"{key} 回放取样模拟：{json.dumps(obj = report, ensure_ascii = False)[:1500]}")
    if result.returncode == 0:
        return report
    if result.returncode == 1 and report.get("repeated") and ENV.get("C71_ALLOW_REPLAY_REPEAT") == "1":
        log(f"{key}：{report['repeated']} 会重复取样，C71_ALLOW_REPLAY_REPEAT=1，照常训练")
        return report
    raise Blocked(f"{key} 的回放数据不够一整轮不重复（{report.get('repeated')}，退出码 {result.returncode}）：{result.stderr[-500:]}")


def free_local(name):
    """训练完成、Drive 上已有同样大小的副本后，删掉本地最后检查点的 trainer_state.pt（约 26 GB）；只训练时
    language_model.safetensors 也删（评测时从 Drive 取）。六个运行的这些文件都留在本地会写满 Colab 的磁盘。"""
    out = WORK / "runs" / name
    latest_file = out / "latest"
    if not latest_file.exists():
        return
    latest = latest_file.read_text().strip()
    names = ["trainer_state.pt"] + (["language_model.safetensors"] if TRAIN_ONLY else [])
    for file_name in names:
        local = out / latest / file_name
        remote = DRIVE / "runs" / name / latest / file_name
        if local.exists() and remote.exists() and remote.stat().st_size == local.stat().st_size:
            local.unlink()
            log(f"已删除本地的 {local}（Drive 上有同样大小的副本）")


def state_sync_steps(key):
    """训练中同步续训状态的间隔：C71_STATE_SYNC_STEPS 明确给出时用它，否则一整轮的运行为 FULL_STATE_SYNC_STEPS，其余为 0。"""
    if "C71_STATE_SYNC_STEPS" in ENV:
        return STATE_SYNC_STEPS
    return FULL_STATE_SYNC_STEPS if key in FULL_EPOCH_RUNS else 0


def phase_train(key):
    name = run_name(key = key)
    init = read_status()["projector_init"]
    tail = key in KL_TAIL_RUNS
    full_epoch = key in FULL_EPOCH_RUNS
    log(
        f"训练 {key}（{name}）：从 {init} 全量微调 {'一整轮（--epochs 1）' if full_epoch else f'{FULL_STEPS} 步'}，回放 {ALL_RUNS[key] or '无'}，"
        f"损失 {replay_loss(key = key)}{'（加尾部项）' if tail else ''}，"
        + (f"语言模型 LoRA 秩 {LORA_RANK[key]}、学习率 {LORA_LR}" if key in LORA_RANK else f"语言模型学习率 {LM_LR.get(key, '1e-5')}")
    )
    set_status(phase = f"train:{key}")
    if full_epoch and ALL_RUNS[key] is not None:
        check_replay_pool(key = key)
    state = run_training(
        name = name,
        extra = full_arguments(
            init = init,
            lm_lr = LM_LR.get(key, "1e-5"),
            lora_rank = LORA_RANK.get(key),
            full_epoch = full_epoch,
        )
        + replay_arguments(spec = ALL_RUNS[key], loss = replay_loss(key = key), tail = tail),
        keep_lm_every = FULL_KEEP_LM_EVERY if full_epoch else 0,
        state_sync_steps = state_sync_steps(key = key),
    )
    stats = train_stats(out = WORK / "runs" / name)
    runs = read_status().get("runs", {})
    runs[key] = {"name": name, "status": state.get("status"), "exit_code": state.get("exit_code"), **stats}
    set_status(runs = runs)
    if state.get("status") == "finished":
        free_local(name = name)
        mark_done(f"train:{key}")
        log(f"{key} 训练完成：{json.dumps(obj = stats, ensure_ascii = False)}")
        return
    if state.get("status") == "stopped" and state.get("exit_code") == 75:
        raise Pause(f"{key} 在第 {state.get('step')} 步停下（时限），trainer_state 已同步到 Drive")
    raise Blocked(f"{key} 训练没有完成（{state.get('status')}，第 {state.get('step')} 步，退出码 {state.get('exit_code')}）")


def eval_items(
    out,
    projector = None,
    language_model = None,
    probe = True,
    fleurs = True,
    python = None,
    model_dir = None,
    fleurs_dir = None,
    replay_dir = None,
    think_max_new = None,
    think_attention = None,
):
    """一个模型的各项评测：[(名称, 命令, 完成标志文件, 估计分钟)]。都不给时评测参考模型（原始语言模型）。

    python、model_dir、fleurs_dir、replay_dir、think_max_new、think_attention 不给时用本驱动程序的设置（PY、MODEL、FLEURS、
    REPLAY_DIR、C71_THINK_MAX_NEW、C71_THINK_ATTENTION）。本机评测（pipeline.eval.c71_local）传入本机的路径，评测项目和设置
    都以这里为准。
    """
    python = PY if python is None else str(python)
    model = str(MODEL if model_dir is None else model_dir)
    manifests = str(FLEURS if fleurs_dir is None else fleurs_dir)
    replay = str(REPLAY_DIR if replay_dir is None else replay_dir)
    think_max_new = THINK_MAX_NEW if think_max_new is None else int(think_max_new)
    think_attention = THINK_ATTENTION if think_attention is None else str(think_attention)
    lm_args = ["--language-model", str(language_model)] if language_model is not None else []
    audio_args = (["--projector", str(projector)] if projector is not None else []) + lm_args
    items = []
    if fleurs:
        items.append(("fleurs", [
            python, "-m", "pipeline.eval.run_eval", "--model-dir", model, *audio_args, "--manifest-dir", manifests,
            "--batch-size", "48", "--prompt-format", "cpt", "--output-dir", str(out / "fleurs"),
        ], out / "fleurs" / "summary.json", ESTIMATE["eval_fleurs"]))
    if probe:
        items.append(("probe", [
            python, "-m", "pipeline.eval.instruct_probe", "--model-dir", model, *audio_args, "--manifest-dir", manifests,
            "--batch-size", "16", "--prompt-format", "chat", "cpt", "--output-dir", str(out / "probe"),
        ], out / "probe" / "summary.json", ESTIMATE["eval_probe"]))
    items += [
        ("lm_ppl", [
            python, "-m", "pipeline.eval.lm_ppl", "--model-dir", model, *lm_args, "--manifest-dir", manifests,
            "--output", str(out / "lm_ppl.json"),
        ], out / "lm_ppl.json", ESTIMATE["eval_lm_ppl"]),
        ("replay_gap", [
            python, "-m", "pipeline.eval.replay_gap", "--model-dir", model, *lm_args, "--replay-dir", replay,
            "--output-dir", str(out / "replay_gap"),
        ], out / "replay_gap" / "summary.json", ESTIMATE["eval_replay_gap"]),
        ("think", [
            python, "-m", "pipeline.eval.think_check", "--model-dir", model, *lm_args, "--replay-dir", replay,
            "--max-new-tokens", str(think_max_new), "--attn-implementation", think_attention, "--output-dir", str(out / "think"),
        ], out / "think" / "summary.json", 16 * think_max_new / 16384 + 2),
    ]
    return items


def run_evals(label, out, remote, items):
    """依次运行评测，已有结果（本地或 Drive）的跳过；单项失败只记下，返回失败的项目。每项结束后同步到 Drive。"""
    out.mkdir(parents = True, exist_ok = True)
    if remote.exists():
        rsync(source = remote, target = out)
    results = read_status().get("evals", {})
    failed = []
    for name, command, marker, minutes in items:
        if marker.exists():
            results[f"{label}:{name}"] = "ok"
            continue
        need(minutes = minutes, what = f"评测 {label} {name}")
        log(f"评测 {label}：{name}")
        start = time.time()
        code = run_logged(command = command, log_file = out / f"{name}.log")
        ok = code == 0 and marker.exists()
        results[f"{label}:{name}"] = "ok" if ok else f"failed ({code})"
        log(f"评测 {label} {name}：{'完成' if ok else f'失败（退出码 {code}）'}，{(time.time() - start) / 60:.1f} 分钟")
        if not ok:
            failed.append(name)
        rsync(source = out, target = remote)
        set_status(evals = results)
    return failed


def phase_eval(key):
    name = run_name(key = key)
    checkpoint = final_checkpoint(name = name)
    set_status(phase = f"eval:{key}")
    failed = run_evals(
        label = key,
        out = EVAL_ROOT / key,
        remote = DRIVE / "runs" / name / "eval",
        items = eval_items(
            out = EVAL_ROOT / key,
            projector = checkpoint / "projector.safetensors",
            language_model = checkpoint / "language_model.safetensors",
        ),
    )
    # 有失败的项目时不记为完成：继续后面的运行，下次运行驱动程序时只重做失败的项目
    if not failed:
        mark_done(f"eval:{key}")


def phase_reference():
    set_status(phase = "ref")
    out = EVAL_ROOT / "ref"
    failed = run_evals(
        label = "ref",
        out = out,
        remote = DRIVE / "runs" / ("c71-ref" + TAG) / "eval",
        items = eval_items(out = out, probe = False, fleurs = False),
    )
    if not failed:
        mark_done("ref")


def load_json(path):
    try:
        return json.loads(s = Path(path).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return None


REPLAY_GROUPS = ("free_raw", "free_chat", "cont_raw", "cont_chat", "free_chat_think")
PPL_LANGS = ("zh", "ja", "ko", "th", "en")


def probe_overview(probe):
    """探针 summary.json 中各任务、各指令的 ALL（各语言平均）。summary.json 另有 config 一项（模型与设置），不是任务，跳过。"""
    return {
        task: {instruction: value["ALL"] for instruction, value in instructions.items()}
        for task, instructions in probe.items()
        if task != "config"
    }


def summary_tables(labels, eval_root, runs):
    """汇总的两张表（训练要点与回放差距；思考检查与每字困惑度）和 summary.json 的内容。

    eval_root/<label>/ 下是各项评测的结果（replay_gap/、lm_ppl.json、think/、probe/），runs 为 {label: 训练要点（train_stats）}。
    返回 (lines, table)。Colab 驱动程序的 phase_summary 和本机评测（pipeline.eval.c71_local）都用它，两边的表格式相同。
    """
    eval_root = Path(eval_root)
    lines = [
        "| 运行 | dev 损失 | 回放比例 | 回放在损失中所占的权重 | KL散度 replay（采样估计） free_raw | free_chat | cont_raw | cont_chat | free_chat_think | 五组平均 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    table = {}
    for label in labels:
        run = runs.get(label, {})
        gap = load_json(path = eval_root / label / "replay_gap" / "summary.json") or {}
        groups = gap.get("groups", {})
        cells = [
            f"{groups[g]['gap']:.4f}" if isinstance((groups.get(g) or {}).get("gap"), (int, float)) else ""
            for g in REPLAY_GROUPS
        ]
        lines.append(
            f"| {label} | {run.get('dev_loss', '')} | {run.get('replay_ratio_total', '')} | {run.get('replay_grad_share', '')} | "
            + " | ".join(cells) + f" | {gap.get('mean_gap', '')} |"
        )
        table[label] = {
            "train": run,
            "replay_gap": gap,
            "lm_ppl": load_json(path = eval_root / label / "lm_ppl.json"),
            "think": load_json(path = eval_root / label / "think" / "summary.json"),
        }
        probe = load_json(path = eval_root / label / "probe" / "summary.json")
        if probe:
            table[label]["probe"] = probe_overview(probe = probe)
    lines += [
        "",
        "| 运行 | 写完 </think> | 循环 | 到上限 | 推理中位 | 回答中位 | 每字困惑度 zh / ja / ko / th / en |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for label in labels:
        think = table[label]["think"] or {}
        ppl = table[label]["lm_ppl"] or {}
        ppl_cells = " / ".join(str(ppl.get(lang, {}).get("char_ppl", "")) for lang in PPL_LANGS)
        reasoning = (think.get("reasoning_tokens") or {}).get("median", "")
        answer = (think.get("answer_tokens") or {}).get("median", "")
        lines.append(f"| {label} | {think.get('closed', '')} | {think.get('loop', '')} | {think.get('capped', '')} | {reasoning} | {answer} | {ppl_cells} |")
    return lines, table


def phase_summary():
    """report 的 FLEURS 表格，加各运行的回放差距、困惑度、思考检查、探针要点。"""
    summary_dir = EVAL_ROOT / "summary"
    summary_dir.mkdir(parents = True, exist_ok = True)
    labels = SELECTED + ["ref"]
    for label in labels:
        remote = DRIVE / "runs" / (run_name(key = label) if label != "ref" else "c71-ref" + TAG) / "eval"
        if remote.exists():
            rsync(source = remote, target = EVAL_ROOT / label, excludes = ("generations.ids.i32",))
    fleurs = [f"{key}={EVAL_ROOT / key / 'fleurs'}" for key in SELECTED if (EVAL_ROOT / key / "fleurs" / "hypotheses.jsonl").exists()]
    if fleurs:
        run_logged(
            command = [PY, "-m", "pipeline.eval.report", "--out-dir", str(summary_dir), "--fleurs", *fleurs],
            log_file = summary_dir / "report.log",
        )
    status = read_status()
    lines = ["# #71 C 组第一轮汇总", "", f"projector 起点：第 {status.get('projector_checkpoint')} 步（突降在第 {status.get('drop_step')} 步）", ""]
    body, table = summary_tables(labels = labels, eval_root = EVAL_ROOT, runs = status.get("runs", {}))
    lines += body
    if (summary_dir / "tables.md").exists():
        lines += ["", "## FLEURS test（report）", "", (summary_dir / "tables.md").read_text(encoding = "utf-8")]
    (summary_dir / "summary.md").write_text(data = "\n".join(lines) + "\n", encoding = "utf-8")
    (summary_dir / "summary.json").write_text(data = json.dumps(obj = table, ensure_ascii = False, indent = 1), encoding = "utf-8")
    rsync(source = summary_dir, target = DRIVE / "runs" / ("c71-summary" + TAG))
    mark_done("summary")


def check_inputs():
    missing = [
        str(path) for path in (
            MODEL / "config.json",
            Path(MANIFEST),
            Path(NOISE),
            Path(ENV["INDEX"]),
            FLEURS / "zh" / "test.jsonl",
            Path(REPLAY_DIR) / "templates.json",
        )
        # 只训练时不用 FLEURS test（评测才用）
        if not path.exists() and not (TRAIN_ONLY and path == FLEURS / "zh" / "test.jsonl")
    ]
    for group in ("free_raw", "free_chat", "cont_raw", "cont_chat", "free_chat_think"):
        for split in ("train", "eval"):
            for name in ("samples.jsonl", "teacher/meta.json"):
                path = Path(REPLAY_DIR) / group / split / name
                if not path.exists():
                    missing.append(str(path))
    if missing:
        raise Blocked(f"缺少输入：{missing[:8]}")


def main():
    restore_status()
    disk = shutil.disk_usage("/")
    set_status(
        pid = os.getpid(),
        session_started = time.strftime("%Y-%m-%d %H:%M:%S"),
        phase = "start",
        disk_free_gb = round(number = disk.free / 1e9),
    )
    plan = estimate()
    log(f"计划：运行 {SELECTED}，回放比例 {RATIO}；估计剩余 {plan['remaining_hours']} 小时、约 {plan['remaining_compute_units']} 个计算单元"
        f"（按每小时 {CU_PER_HOUR}）；各阶段分钟数 {plan['stages_minutes']}")
    set_status(estimate = plan)
    if ENV.get("C71_ESTIMATE_ONLY") == "1":
        return 0
    try:
        check_inputs()
        if not is_done("smoke") and ENV.get("C71_SKIP_SMOKE") != "1":
            set_status(phase = "smoke")
            need(minutes = ESTIMATE["shards_first_copy"] + ESTIMATE["smoke"], what = "冒烟测试")
            phase_smoke()
            speed = read_status().get("smoke_it_per_s")
            plan = estimate()
            log(f"冒烟测试通过（C-mix 第 91–100 步每秒 {speed} 步）；重估剩余 {plan['remaining_hours']} 小时、约 "
                f"{plan['remaining_compute_units']} 个计算单元")
            set_status(estimate = plan)
        if not is_done("projector"):
            set_status(phase = "projector")
            phase_projector()
        for key in SELECTED:
            if not is_done(f"train:{key}"):
                phase_train(key = key)
            if not TRAIN_ONLY and not is_done(f"eval:{key}"):
                phase_eval(key = key)
        if TRAIN_ONLY:
            set_status(phase = "trained")
            log("训练全部完成（只训练模式，C71_TRAIN_ONLY=1）；评测另行进行：去掉 C71_TRAIN_ONLY 重新运行驱动程序只补做评测")
            return 0
        if not is_done("ref"):
            phase_reference()
        phase_summary()
        unfinished = [key for key in [f"eval:{key}" for key in SELECTED] + ["ref"] if not is_done(key)]
        if unfinished:
            set_status(phase = "done_with_failures", unfinished = unfinished)
            log(f"训练全部完成，评测中有失败的项目：{unfinished}（见 status.json 的 evals；修好后重新运行驱动程序只重做这些）")
            return 1
        set_status(phase = "done")
        log("全部完成")
        return 0
    except Pause as reason:
        log(f"暂停：{reason}；下一个会话重新运行驱动程序即可接着做")
        set_status(phase = "paused", pause_reason = str(reason))
        return 75
    except Blocked as reason:
        log(f"阻塞：{reason}")
        set_status(phase = "blocked", error = str(reason))
        return 1
    except Exception as error:  # 任何意外都记下后停止，等协调者处理
        log(f"出错：{error!r}")
        set_status(phase = "error", error = repr(error))
        return 1
    finally:
        subprocess.run(args = ["pkill", "-f", "pipeline.colab.shard_window run"], check = False)
        push_status()


if __name__ == "__main__":
    sys.exit(main())
