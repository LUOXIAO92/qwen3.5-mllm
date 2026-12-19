"""全模态在线蒸馏（OPD）与三路抗重复 DPO 训练流水线（任务 #83）。

子模块：
- media：跨模态输入构造与特权教师提示嫁接（支持 text、audio、image、video、av）；
- dpo：三路抗重复 DPO 掩码与 81,920 token 双微批精确链式反传；
- rollout：调用 vLLM 树外模型采样学生轨迹与三路循环检测重采样，并计算 DPO 参考对数概率；
- teacher_score：特权参考模型（无音频）单次前向计算学生生成轨迹的 Top-32 分布与全词表对数概率；
- train：OPD（rkl32 带尾部桶）与抗重复 DPO 联合小轮次训练（支持检查点续训与主机卸载）。
"""

OPD_LOSSES = ("rkl32", "rkl64", "kl32", "kl64", "ntp")
OPD_LOSS_TO_TOPK = {
    "rkl32": 32,
    "rkl64": 64,
    "kl32": 32,
    "kl64": 64,
}
DPO_PATHS = ("A", "B", "C")
STUDENT_MODALITIES = ("text", "audio", "image", "video", "av")
TEACHER_MODALITIES = ("text", "image", "video")
SAMPLING_RATE = 16000

THINK_SEED_PREFIXES = {
    "zh": "让我先按时间顺序分段听清内容：\n1. [0.0, ",
    "en": "Let me listen chronologically segment by segment first:\n1. [0.0, ",
    "ja": "まず時系列に沿って区間ごとに内容を聞き取ってみよう：\n1. [0.0, ",
    "ko": "먼저 시간 순서대로 구간별 내용을 들어보겠습니다:\n1. [0.0, ",
    "de": "Lass mich zuerst chronologisch Abschnitt für Abschnitt anhören:\n1. [0.0, ",
    "fr": "Écoutons d'abord chronologiquement segment par segment :\n1. [0.0, ",
    "ru": "Сначала прослушаю содержание по порядку, отрезок за отрезком:\n1. [0.0, ",
    "pt": "Vou ouvir primeiro em ordem cronológica, segmento por segmento:\n1. [0.0, ",
    "es": "Primero voy a escuchar cronológicamente segmento por segmento:\n1. [0.0, ",
    "it": "Ascoltiamo prima in ordine cronologico segmento per segmento:\n1. [0.0, ",
}
