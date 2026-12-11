# 用户的编程与教材要求

## Python 写法

- 支持关键字传参的接口必须显式写出 `参数名 = 值`。仅在接口强制要求位置参数时保留位置参数。
- 赋值、关键字参数和默认参数中的 `=` 两侧各留一个空格。
- 赋值很长时换行；调用参数达到四个及以上时，参数逐行书写。
- Notebook、独立 `.py` 和文档中的 Python 示例遵守同一套格式。

示例：

```python
with safe_open(filename = shard_path, framework = "pt", device = "cpu") as shard:
    ...

model = AutoModel.from_pretrained(
    pretrained_model_name_or_path = export_dir,
    trust_remote_code = True,
    dtype = torch.float32,
    attn_implementation = "eager",
)
```

## Jupyter 自学教材

- 使用 Jupyter notebook 组织教学，按理解和操作的先后顺序说明每一步的目的、代码及结果。
- 使用容易理解的中文。必要术语就地解释，说明直接围绕当前操作展开。
- 自定义模块可以放在 `.py` 中；notebook 必须展示相关代码，说明用途、修改位置和对应文件。
- `.py` 源码用普通 Markdown Python 代码块展示。
- 教材只包含用户要求的学习内容。内部检查在教材之外执行；未经要求，不加入版本哈希固定、环境版本打印、成串的 `assert`、新进程与缓存隔离验证等工程步骤。
- 输出用于帮助理解当前操作，避免把教材扩展成验收流程。

## 范围与表达

- 依据完整对话中的用户要求确定范围；技术上相关的内容也需要符合用户指定的学习目标。
- 用户后续明确删减的内容从教材中移除，不以此前助手提出的计划作为保留理由。
- 直接说明是什么、做什么。禁止使用“不是……而是……”句式，禁止预设用户没有提出的误解或问题，再展开防御性解释。
- 撰写或修改讲解文案时，必须阅读并参考 `$eli5` 技能（项目：[dreambigou/eli5](https://github.com/dreambigou/eli5)）。文案以容易理解为前提保持简洁，必要概念和步骤解释清楚。
- 解释围绕用户当前问题展开，只保留理解当前操作所需的细节，禁止无限扩张到大量工程细节。
- 使用连贯的自然段，同一意思的相关句子放在同一段中。禁止一句话换一行；按内容层次分段，仅在确有并列或步骤关系时使用列表。
- 用户要求审查写作结果时，审查需求对应、教学顺序、表达和范围；按完整对话历史判断。

## 当前进度

- 阶段 1 模块准备已完成，教材为 `01-module-preparation-zh.ipynb`，源码在 `qwen3.5-0.8b-mllm/`。音频塔从 Qwen3-Omni 提取，只将 `thinker.audio_tower.*` 改为 `model.audio_tower.*`，保留内部结构、参数值和原有 `forward`；自定义 `.py` 随模型目录保存，支持 remote code 加载。Projector 为 `Linear → SiLU → Linear`，参数新初始化，尚未训练。音频塔、projector 已与 Qwen3.5 的视觉塔、语言模型融合，完整模型可以保存、加载并调用 `generate`。
- 阶段 2 训练数据准备的第一次完整实验（v1）已完成，教材为 `02-training-data-preparation-zh.ipynb`。目标语言共 18 种：中文、英语、日语、韩语、德语、法语、俄语、葡萄牙语、西班牙语、意大利语，以及印尼语、马来语、泰语、越南语、菲律宾语、阿拉伯语、土耳其语、波斯语。朗读文本从现有数据集抽取，再合成 TTS 音频用于训练 projector；数据集清单见 `datasets.md`。项目纯开源，不涉及商业使用；对外只发布教程和清洗、TTS 合成脚本，合成数据和训练权重都不发布。LLM 无提示自由续写会产出大量代码，按主题提示生成又因种子提示词单一而内容重复严重，因此不再用 LLM 生成文本。`research/` 保存 TTS、ASR 选型调查 `research/training-data-selection-zh.md` 和文本规范化调查 `research/text-normalization-zh.md`。
- 实验 v1 覆盖阶段 2 的数据生成、阶段 3 的 projector 训练和真人语音评测，总览为 #26（已完成，`exp/v1` 已合入 main）。任务与进度用 GitHub issue 管理；当前工作分支 `exp/v2`，共用约定见 `pipeline/CONVENTIONS.md`，工作目录在仓库外的 `/home/luoxiao/workspace/qwen3.5-asr-work/`（环境、临时文件、任务产出），留在原处；数据集存放在 `$DATASET` 下，音频为 `$DATASET/audio/qwen3.5-asr/<名称>`，文本为 `$DATASET/text/qwen3.5-asr/<名称>`。每个关键节点完成、代码或文档修改合并后都要 commit 并 push：子任务只在自己的 worktree 分支提交，由协调者验收、合并进当前实验分支后推送。
- 阶段 3 projector 训练与评测的 v1 已完成，教材为 `03-projector-training-zh.ipynb`，结果见 `results/v1-zh.md`：81 小时合成音频只训练 projector，FLEURS 上英语、西班牙语等约 20%–30% 词错误率；验证损失约 6 轮后稳定，瓶颈在数据量和多样性。可复用脚本都在 `pipeline/`，命令顺序见 `pipeline/README.md`。
- 实验 v2 扩大数据。第一阶段总览为 #41（2026-11-22 验收关闭，已关闭任务汇总在 #67），第二阶段总览为 #68（验收节点 #69），任务图的状态用工作目录的 `tools/issues/epic_v2.py` 更新。真人语音的导入与核对在 `pipeline/realspeech/`：人工转写直接使用；早期 ASR 生成的转写用新模型重新识别，再用第二个 ASR 核对；波斯语只用 nemotron-farsi，马来语、菲律宾语只用 omniASR。WorldSpeech 拼回原始片段（多为 20–30 秒），长于 15 秒的随机抽 60% 在停顿处虚拟切分（切点记在 `virtual_split.jsonl`，读取时在内存中截取），40% 保持整段，只用主 ASR 识别。改变音频长度或长度分布的处理都要先问用户。
- v2b 训练清单共 9,044 小时：中文封顶 900 小时，英语不封顶，其余语言 600 小时 ±10%（东南亚语言不强求），缺少真人录音的语言用 WorldSpeech 和 TTS 补足，另有无人声样本 88 小时。训练音频打包成 619 个约 1 GB 的 tar 分片，F 盘与 Drive 各一份，Colab 上的步骤见 `pipeline/colab/README.md`（#65）。0.8B、2B、4B 三个尺寸只训练 projector 的结果、4B 学习率测试的曲线和错误率偏高语言的原因分析在 `results/v2-zh.md`。4B 学习率测试（#63：只训练 projector 时峰值 3e-3 偏高，1e-3 最好）的检查点和续训状态在 `data/T63`，不许删除；低学习率的完整训练（#64）暂不进行。
- 放开语言模型的对齐实验（#66、#71，2B，每次 3 万步，用来小规模搜索配方与超参数）的结论如下，各轮的数值在 #71 的评论和工作目录 `data/T71e`。下文的错误率指 FLEURS test 各语言平均错误率（中文、日语、韩语、泰语用字错误率，其余用词错误率）。projector 用续写格式（音频后直接接转写和结束符，不套对话模板）训练，在训练损失突降的临界点放开语言模型，好于指令格式。混入参考模型的自生成回放（#70 生成，另存每个位置的 top-32 logits 和全词表 log-sum-exp），回放损失用 KL损失（top-32，replay）加尾部项（top-32 之外合成一个桶）。遗忘主要来自过大的语言模型学习率：全量微调 1e-5 时选择题掉 7–13 个百分点，5e-6 时掉 0–3 个百分点、错误率 18.4%，1e-6 时各基准与参考模型相差不到 1 个百分点、错误率 20.9%。回放配方中 c-sys（cont_raw : 系统提示词非思考 : 系统提示词思考 = 2 : 1 : 1）综合最好，以 free_raw 为主的 c-frmix（free_raw : free_chat : 系统 : 系统思考 : cont_raw = 4 : 1 : 1 : 1 : 1）没有一项超过它。互相比较的运行用相同的数值精度（float32 主权重、梯度与 AdamW 状态）。评测用 vLLM docker；FLEURS dev 损失与贪心解码错误率的排序不一致，比较 ASR 以 test 错误率为准。用户的目标是以最低的数据成本完成对齐、尽量保持原有能力，不加外部 SFT 数据；多次只改训练配方都不理想时才放开 SFT，并做从少量混入到 100% SFT 的消融。
- 整轮训练（#79、#80，一整轮 v2b 为 317,483 步）：语言模型峰值学习率 5e-6 时，c-sys 与 c-frmix 的错误率分别为 11.9% 和 12.4%（3 万步的运行约 18%），遗忘也明显加重（选择题比参考模型低 8–13 个百分点，IFEval 低约 20 个百分点）。中间检查点显示，遗忘来自学习率在高位停留的时间。用户因此决定之后的整轮用 1e-6：#80 用 c-frmix 回放，12-10 22:17 在本机训完，FLEURS dev 损失 0.4560（5e-6 为 0.5060）。#80 的 13 个检查点已在本机测完（`data/T80/eval_lr1e6.sh`，结果在 `data/T71e`，各步数数值见 #80 评论）：最后一步错误率 13.1%（5e-6 为 12.4%），遗忘明显轻于 5e-6，选择题比参考模型低 1–4 个百分点，系统提示词约束遵循仍低约 10 个百分点；没有兼顾两者的中间检查点。权重放在 Drive 的 `qwen3.5-asr/runs/<运行名>/`，大文件经 G:（Google 云端硬盘桌面应用）上传，rclone 只核对大小。
- 识图、视频、音频问答与指令、音视频混合的评测集（#76 第三批，12 个，232.7 GB）在 F 盘 `dataset/eval/`，评测在 #72 进行：驱动 `pipeline/eval/mm_local.py`（工作目录 `data/T72/run_mm.sh`），四类输入都用 vLLM 树外模型 `pipeline/eval/vllm_mllm.py`（语言模型与视觉塔用 vLLM 的 Qwen3.5，音频塔、projector、processor 用融合模型目录的模块，已与 transformers 核对），识图、视频以原始 Qwen3.5-2B 为参照；原版 Qwen3.5 不能接收音频，语音类以 #80 起点（原始语言模型加只训练 2,700 步的续写格式 projector）和另训的只训练 projector 的整轮 2B（从 #80 的起点出发、projector 设置与 #80 相同、语言模型始终冻结，`data/T72/v2b-2b-cpt77-projector-only-full`）为对照，结果写明各自是什么。生成上限一律用模型卡建议的 81,920，思考、非思考两种模式都测，采样按模型卡，生成时检测到循环即提前结束。多语言有声视频（#75）各来源合计约 2,162 小时，中文、英语以外每种语言做训练清单时按视频抽到 100 小时以内；其中 YouTube 部分 941.8 小时在 F 盘 `dataset/video/youtube`（清单 `youtube/manifest.jsonl`）。
- transformers 5.16.1 把 Qwen3.5 的分词器按 `Qwen2Tokenizer` 重建，泰语、阿拉伯语、波斯语的组合用符号会被单独切开；现已改用 `Qwen3_5Tokenizer`，所有加载路径都会检查（#77）。此前的训练用旧切法，修正前后的泰语结果和 FLEURS dev 损失不能直接比较。v2 训练完成后，再尝试网址、代码、公式按读法合成、以书面形式为训练目标的数据（#56）。
- 阶段 4 完整模块融合等待用户后续指示。
