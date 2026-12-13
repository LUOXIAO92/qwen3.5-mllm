"""任务 #82：纯自博弈（zero external SFT）五类造题、双模式回答抽样与质检看板流水线。

包含：
- stem_meta：五维正交组合（18 语言 × 12 学科 240 个细分考点 × 7 题型 × 3 难度）STEM 元指令生成与 CPU 过滤；
- prepare_pools：CPU 上抽样并预处理五类各 50 条（共 250 条）零泄漏原始素材池；
- generate_questions：使用原始 Qwen3.5-2B（非思考）按固定模型卡参数生成自博弈题目；
- sample_answers：使用原始 Qwen3.5-2B 对 250 题分别在 nothink 与 think 下各抽样 1 次（共 500 条）；
- qc_dashboard：统计质检指标并生成带缩略图、时间轴高亮与折叠回答的单文件离线 HTML 看板。
"""

SEED = 1234

TARGET_LANGS_18 = (
    "zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es",
    "it", "id", "ms", "th", "vi", "fil", "ar", "tr", "fa",
)

# Qwen3-ForcedAligner-0.6B 原生支持的 10 种项目语言（第 5 类时间段定位限定语言）
ALIGNER_LANGS_10 = ("zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it")

# Qwen3.5-2B 模型卡固定非思考造题参数
QUESTION_GEN_SAMPLING = {
    "text": {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 2.0,
        "repetition_penalty": 1.0,
        "max_tokens": 1024,
        "enable_thinking": False,
    },
    "mm": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": 1024,
        "enable_thinking": False,
    },
}

# Qwen3.5-2B 模型卡固定回答抽样参数（81,920 上限 + 三路循环检测）
ANSWER_SAMPLING = {
    "text_nothink": {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 2.0,
        "repetition_penalty": 1.0,
        "max_tokens": 81920,
        "enable_thinking": False,
    },
    "text_think": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": 81920,
        "enable_thinking": True,
    },
    "mm_nothink": {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": 81920,
        "enable_thinking": False,
    },
    "mm_think": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
        "max_tokens": 81920,
        "enable_thinking": True,
    },
}

LOOP_CHECK_EVERY = 512
LOOP_NEAR_WAIT = 1024
LLM_REPEAT_START = 32768
LLM_REPEAT_EVERY = 16384
