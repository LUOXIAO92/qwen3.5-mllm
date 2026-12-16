"""projector 检查点的保存、读取，以及把 projector 合入阶段 1 模型导出完整模型目录。

检查点目录 <output-dir>/checkpoint-<步数>/ 中有三个文件：

- projector.safetensors：projector 权重，只含完整模型 state_dict 中以 model.audio_projector.
  开头的四个键，键名与完整模型一致，float32。
- projector.json：训练配置、步数、训练目标、最近的训练损失与 dev 损失。
- trainer_state.pt：断点续训用的优化器、学习率调度器、随机数状态和数据位置。默认只在最近的
  检查点中保留，较早检查点只保留前两个文件。

全量微调（--train-language-model）时另有：

- language_model.safetensors：语言模型的全部参数（键名与完整模型一致，以 model.language_model. 开头；
  与输出层共用的词嵌入只存 model.language_model.embed_tokens.weight 一份），bfloat16，即训练中参与计算的权重，
  每个检查点都有，评测时在加载模型和 projector 之后载入（pipeline/eval/run_eval.py --language-model）。
  --keep-language-model-every N 时较早的检查点只在步数是 N 的整数倍时保留它（一整轮的长训练用），最近的检查点总是保留。
- trainer_state.pt 中多一项 language_model_master：语言模型的 float32 主权重，续训用；不用主权重时
  （--language-model-master-weights none）换成 language_model_weights：优化器直接更新的语言模型参数（bfloat16）。
  它在 trainer_state.pt 里面，随较早检查点的 trainer_state.pt 一起删除。AdamW 状态的格式由精度选项决定（precision.py）。
  语言模型参数放在主机内存中更新时（--lm-blocks-to-swap、--offload-optimizer，placement.py），主权重和 AdamW 状态
  并回同样的格式保存（主机上的那部分是 CPU 张量），rng 中另有 host_rounding（主机内存中随机舍入的随机数状态）。

--optimizer muon（任务 #78，muon.py）时 trainer_state.pt 的 optimizer 为 {"adamw": AdamW 部分, "muon": Muon 部分}，
其余各项不变。

语言模型用 LoRA 时（--language-model-lora-rank，任务 #71，lora.py）另有：

- lora.safetensors：LoRA 参数（各线性层的 .lora_A、.lora_B，float32），续训时载入，每个检查点都有。
- language_model.safetensors：合并了 LoRA 增量的语言模型权重，键名、形状、精度与全量微调的相同，评测程序直接使用。
  --language-model-lora-keep-merged K 大于 0 时只在最近 K 个检查点中保留，较早的可以用 python -m pipeline.train.lora merge
  从 lora.safetensors 重新生成（只删有 lora.safetensors 的检查点中的这个文件）。
- trainer_state.pt 的 optimizer 是 projector 与 LoRA 两个参数组的 AdamW 状态。

<output-dir>/latest 记录最近一个完整写出的检查点目录名。
"""

import json
import shutil
from pathlib import Path

import torch

from pipeline.audio_anchor import resolve_audio_timestamp_interval, write_processor_config_interval
from pipeline.train.model import PROJECTOR_PREFIX, projector_state_dict

PROJECTOR_FILE = "projector.safetensors"
LANGUAGE_MODEL_FILE = "language_model.safetensors"
LORA_FILE = "lora.safetensors"
INFO_FILE = "projector.json"
STATE_FILE = "trainer_state.pt"
LATEST_FILE = "latest"
FORMAT_NAME = "qwen3.5-mllm-audio-projector/1"


def checkpoint_name(step):
    return f"checkpoint-{step:07d}"


def save_checkpoint(
    output_dir,
    step,
    model,
    info,
    trainer_state,
    keep_trainer_states = 1,
    language_model = None,
    lora = None,
    keep_language_models = 0,
    keep_language_model_every = 0,
):
    """写出一个检查点。先写到临时目录再改名，中途中断不会留下不完整的检查点。

    language_model 是全量微调时语言模型的 {名称: CPU 上的 bfloat16 张量}（master.py 中两个类的 model_state），
    或 LoRA 时合并后的权重（lora.merged_state），给出时写成 language_model.safetensors。lora 是 LoRA 参数
    {名称: CPU 上的 float32 张量}，给出时写成 lora.safetensors。keep_language_models 大于 0 时，有 lora.safetensors 的
    较早检查点只在最近这么多个中保留 language_model.safetensors（全量微调的检查点不删）。
    keep_language_model_every 大于 0 时（一整轮的长训练，每个检查点 3.8 GB 的权重放不下），较早的检查点只在步数是它的
    整数倍时保留 language_model.safetensors，最近的检查点（续训与最后的评测用）总是保留。
    """
    from safetensors.torch import save_file

    output_dir = Path(output_dir)
    directory = output_dir / checkpoint_name(step = step)
    staging = output_dir / (directory.name + ".tmp")
    if staging.exists():
        shutil.rmtree(path = staging)
    staging.mkdir(parents = True)

    state = projector_state_dict(model = model)
    save_file(
        tensors = state,
        filename = str(staging / PROJECTOR_FILE),
        metadata = {"format": "pt"},
    )
    info = {
        "format": FORMAT_NAME,
        "step": step,
        "projector_keys": sorted(state),
        "dtype": "float32",
        **info,
    }
    if language_model is not None:
        save_file(
            tensors = language_model,
            filename = str(staging / LANGUAGE_MODEL_FILE),
            metadata = {"format": "pt"},
        )
        dtypes = sorted({str(tensor.dtype).removeprefix("torch.") for tensor in language_model.values()})
        info["language_model"] = {
            "file": LANGUAGE_MODEL_FILE,
            "tensors": len(language_model),
            "parameters": sum(tensor.numel() for tensor in language_model.values()),
            "dtype": ",".join(dtypes),
        }
    if lora is not None:
        save_file(
            tensors = lora,
            filename = str(staging / LORA_FILE),
            metadata = {"format": "pt"},
        )
        info["lora"] = {
            "file": LORA_FILE,
            "tensors": len(lora),
            "parameters": sum(tensor.numel() for tensor in lora.values()),
        }
    (staging / INFO_FILE).write_text(
        data = json.dumps(obj = info, ensure_ascii = False, indent = 2) + "\n",
        encoding = "utf-8",
    )
    torch.save(obj = trainer_state, f = staging / STATE_FILE)

    if directory.exists():
        shutil.rmtree(path = directory)
    staging.rename(target = directory)
    (output_dir / LATEST_FILE).write_text(data = directory.name + "\n", encoding = "utf-8")

    if keep_trainer_states > 0:
        with_state = sorted(
            path for path in output_dir.glob(pattern = "checkpoint-*")
            if (path / STATE_FILE).is_file()
        )
        for path in with_state[:-keep_trainer_states]:
            (path / STATE_FILE).unlink()
    if keep_language_models > 0:
        # 只删能从 lora.safetensors 重新合并出来的文件。
        mergeable = sorted(
            path for path in output_dir.glob(pattern = "checkpoint-*")
            if (path / LORA_FILE).is_file() and (path / LANGUAGE_MODEL_FILE).is_file()
        )
        for path in mergeable[:-keep_language_models]:
            (path / LANGUAGE_MODEL_FILE).unlink()
    if keep_language_model_every > 0:
        prune_language_models(output_dir = output_dir, latest = directory, every = keep_language_model_every)
    return directory


def prune_language_models(output_dir, latest, every):
    """删掉较早检查点中步数不是 every 整数倍的 language_model.safetensors（latest 是最近的检查点，总是保留），返回删掉的目录名。"""
    removed = []
    for path in sorted(Path(output_dir).glob(pattern = "checkpoint-*")):
        if path == Path(latest) or not (path / LANGUAGE_MODEL_FILE).is_file():
            continue
        number = checkpoint_step(path = path)
        if number is not None and number % every != 0:
            (path / LANGUAGE_MODEL_FILE).unlink()
            removed.append(path.name)
    return removed


def checkpoint_step(path):
    """检查点目录 checkpoint-<步数> 的步数；不是这种名字（例如写到一半的 .tmp）时返回 None。"""
    name = Path(path).name
    prefix = "checkpoint-"
    if not name.startswith(prefix) or not name[len(prefix):].isdigit():
        return None
    return int(name[len(prefix):])


def latest_checkpoint(output_dir):
    """返回最近一个可用于续训的检查点目录，没有时返回 None。"""
    output_dir = Path(output_dir)
    latest = output_dir / LATEST_FILE
    if latest.is_file():
        directory = output_dir / latest.read_text(encoding = "utf-8").strip()
        if (directory / STATE_FILE).is_file():
            return directory
    candidates = sorted(
        path for path in output_dir.glob(pattern = "checkpoint-*")
        if path.is_dir() and (path / STATE_FILE).is_file()
    )
    return candidates[-1] if candidates else None


def read_projector(path):
    """读取 projector 权重。path 可以是 safetensors 文件，也可以是检查点目录。"""
    from safetensors.torch import load_file

    path = Path(path)
    if path.is_dir():
        path = path / PROJECTOR_FILE
    state = load_file(filename = str(path), device = "cpu")
    outside = [name for name in state if not name.startswith(PROJECTOR_PREFIX)]
    if outside:
        raise ValueError(f"{path} 含有 projector 以外的键：{outside[:5]}")
    return state


def read_language_model(path):
    """读取语言模型权重。path 可以是 safetensors 文件，也可以是检查点目录。"""
    from safetensors.torch import load_file

    path = Path(path)
    if path.is_dir():
        path = path / LANGUAGE_MODEL_FILE
    return load_file(filename = str(path), device = "cpu")


def _weight_files(model_dir):
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(s = index_path.read_text(encoding = "utf-8"))
        return sorted(set(index["weight_map"].values()))
    return ["model.safetensors"]


def export_full_model(model_dir, projector_path, output_dir, audio_timestamp_interval = None):
    """把 projector 权重合入阶段 1 模型，导出一个可以直接加载的完整模型目录。

    除权重文件以外的文件（配置、remote code、processor、chat template）原样复制；
    权重文件中只替换 projector 的四个张量，其余张量按原精度原样写回，不经过模型加载。
    返回逐张量核对的结果。
    """
    from safetensors import safe_open
    from safetensors.torch import save_file

    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    if output_dir.resolve() == model_dir.resolve():
        raise ValueError("导出目录不能是阶段 1 模型目录本身。")
    effective_interval = resolve_audio_timestamp_interval(
        explicit = audio_timestamp_interval,
        model_dir = model_dir,
        projector = projector_path,
    )
    projector = read_projector(path = projector_path)
    output_dir.mkdir(parents = True, exist_ok = True)

    weight_files = _weight_files(model_dir = model_dir)
    for path in model_dir.iterdir():
        if path.is_file() and path.name not in weight_files:
            shutil.copy2(src = path, dst = output_dir / path.name)
    write_processor_config_interval(
        out_dir = output_dir,
        audio_timestamp_interval = effective_interval,
    )

    replaced = set()
    for file_name in weight_files:
        source = model_dir / file_name
        with safe_open(filename = str(source), framework = "pt", device = "cpu") as handle:
            names = list(handle.keys())
            if not any(name in projector for name in names):
                shutil.copy2(src = source, dst = output_dir / file_name)
                continue
            metadata = handle.metadata()
            tensors = {}
            for name in names:
                tensor = handle.get_tensor(name = name)
                if name in projector:
                    new_tensor = projector[name]
                    if tuple(new_tensor.shape) != tuple(tensor.shape):
                        raise ValueError(f"{name} 形状为 {tuple(new_tensor.shape)}，模型中为 {tuple(tensor.shape)}")
                    tensor = new_tensor.to(dtype = tensor.dtype).contiguous()
                    replaced.add(name)
                tensors[name] = tensor
        save_file(
            tensors = tensors,
            filename = str(output_dir / file_name),
            metadata = metadata,
        )
    missing = sorted(set(projector) - replaced)
    if missing:
        raise ValueError(f"模型权重中找不到这些 projector 键：{missing}")

    info_path = Path(projector_path)
    info_path = info_path / INFO_FILE if info_path.is_dir() else info_path.with_name(name = INFO_FILE)
    if info_path.is_file():
        shutil.copy2(src = info_path, dst = output_dir / INFO_FILE)
    return verify_export(model_dir = model_dir, output_dir = output_dir, projector = projector)


def verify_export(model_dir, output_dir, projector):
    """逐张量比较导出目录与阶段 1 模型：projector 等于检查点，其余张量逐位相同。"""
    from safetensors import safe_open

    counts = {"projector_equal": 0, "other_equal": 0, "other_changed": [], "projector_mismatch": []}
    for file_name in _weight_files(model_dir = Path(model_dir)):
        with safe_open(filename = str(Path(model_dir) / file_name), framework = "pt", device = "cpu") as before, \
                safe_open(filename = str(Path(output_dir) / file_name), framework = "pt", device = "cpu") as after:
            if set(before.keys()) != set(after.keys()):
                raise ValueError(f"{file_name} 导出前后的键不一致。")
            for name in before.keys():
                new_tensor = after.get_tensor(name = name)
                if name in projector:
                    expected = projector[name].to(dtype = new_tensor.dtype)
                    if torch.equal(input = new_tensor, other = expected):
                        counts["projector_equal"] += 1
                    else:
                        counts["projector_mismatch"].append(name)
                elif torch.equal(input = new_tensor, other = before.get_tensor(name = name)):
                    counts["other_equal"] += 1
                else:
                    counts["other_changed"].append(name)
    return counts
