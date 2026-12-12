"""多模态评测（任务 #72）的 transformers 引擎：融合模型自己的 forward 与 generate，用来与 vLLM 核对。

正式评测四类（识图、视频、纯音频、音视频）都用 vLLM（pipeline/eval/vllm_mllm.py）。这里在少量样本上用同一条提示、
同样的图片 / 视频帧 / 音频，贪心解码，记下展开后的提示 token、首步 logits 最大的几个 token 与生成结果，由
pipeline/eval/mm_local.py --check 比较。音视频直接把视频文件交给融合 processor（use_audio_in_video = True，由它自己解码、
按时间交错），与 vLLM 一侧读 mm_media.prepare_av 写出的文件对照。带时间标签的纯音频（tsaudio）：融合 processor 只在联合
音视频时写时间标签，这里用它联合音视频时的 replace_video_token（_Qwen3_5AudioVideoProcessor，视频部分为空）写出序列，
整串分词，与 vLLM 一侧逐个标签分词拼接的序列（mm_media.timed_audio_ids）对照；特征与纯音频相同。

模型：run_eval.load_model（融合模型目录，换上 --projector 与 --language-model），bfloat16，transformers 默认的注意力实现
（sdpa）。视频与音视频的序列较长，线性注意力层需要 flash-linear-attention，所以这两类用 envs/mllm-train 运行；纯音频读
FLAC 要 soundfile，用 envs/mllm-eval。
"""

from __future__ import annotations

import time
from pathlib import Path

from pipeline.eval.run_eval import STOP_TOKENS, clean_output


def load(model_dir: Path, projector: Path | None, language_model: Path | None, log = print):
    from pipeline.eval.run_eval import load_model

    start = time.perf_counter()
    model, processor = load_model(
        model_dir = model_dir,
        projector_path = projector,
        language_model_path = language_model,
    )
    log(f"载入融合模型 {time.perf_counter() - start:.0f} 秒（projector {projector}，语言模型 {language_model or '融合模型自带'}）")
    return model, processor


def video_metadata(meta: dict):
    from transformers.video_utils import VideoMetadata

    return VideoMetadata(
        total_num_frames = meta["total_num_frames"],
        fps = meta["fps"],
        width = meta["width"],
        height = meta["height"],
        duration = meta["duration"],
        video_backend = "torchcodec",
        frames_indices = list(meta["frames_indices"]),
    )


def timed_audio_reference(processor, samples: int) -> str:
    """融合 processor 自己的代码写出的带时间标签音频序列（含首尾的 <|audio_start|>、<|audio_end|>）：联合音视频时的
    _Qwen3_5AudioVideoProcessor.replace_video_token，音频各位置的秒数与 processor 联合音视频时相同（get_audio_token_timestamps，
    纯音频从 0 秒开始），视频部分为空（没有帧组，归并后只有音频位置；帧网格只用来算每组帧的 token 数，用不到）。"""
    from pipeline.eval.mm_media import fused_module

    module = fused_module(processor = processor, name = None)
    utils = fused_module(processor = processor, name = "audio_video_utils")
    extractor = processor.feature_extractor
    writer = module._Qwen3_5AudioVideoProcessor(
        image_processor = processor.image_processor,
        tokenizer = processor.tokenizer,
        video_processor = processor.video_processor,
        chat_template = processor.chat_template,
    )
    writer.audio_timestamps = [utils.get_audio_token_timestamps(
        feature_length = int(samples) // extractor.hop_length,
        n_window = processor.audio_n_window,
        hop_length = extractor.hop_length,
        sampling_rate = extractor.sampling_rate,
    )]
    writer.video_timestamps = [[]]
    return writer.replace_video_token(video_inputs = {"video_grid_thw": [[1, 2, 2]]}, video_idx = 0)


def timed_audio_inputs(processor, prompt: str, wave):
    """带时间标签的纯音频的模型输入：特征由融合 processor 按纯音频算出（与 audio 相同），提示中的
    <|audio_start|><|audio_pad|><|audio_end|> 换成 timed_audio_reference 的序列后整串分词；mm_token_type_ids 与 processor
    的写法相同（音频位置为 3，其余为 0）。"""
    import torch
    from transformers.feature_extraction_utils import BatchFeature

    from pipeline.eval.run_eval import SAMPLING_RATE

    marker = processor.audio_start_token + processor.audio_token + processor.audio_end_token
    if prompt.count(marker) != 1:
        raise ValueError(f"带时间标签的音频要求提示中正好有一个音频标记，现在有 {prompt.count(marker)} 个")
    plain = processor(text = [prompt], audio = [wave], sampling_rate = SAMPLING_RATE, return_tensors = "pt")
    text = prompt.replace(marker, timed_audio_reference(processor = processor, samples = len(wave)))
    input_ids = processor.tokenizer(text = [text], add_special_tokens = False, return_tensors = "pt")["input_ids"]
    audio_id = processor.tokenizer.convert_tokens_to_ids(tokens = processor.audio_token)
    plain_count = int((plain["input_ids"] == audio_id).sum())
    if int((input_ids == audio_id).sum()) != plain_count:
        raise ValueError(f"带时间标签的序列中 <|audio_pad|> 有 {int((input_ids == audio_id).sum())} 个，纯音频为 {plain_count} 个")
    token_types = torch.zeros_like(input = input_ids)
    token_types[input_ids == audio_id] = 3
    return BatchFeature(data = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input = input_ids),
        "mm_token_type_ids": token_types,
        "input_features": plain["input_features"],
        "feature_attention_mask": plain["feature_attention_mask"],
    })


def build_inputs(processor, prompt: str, media: dict):
    """一条提示的模型输入。media：{"images": [路径]}、{"video": {"frames", "meta"}}、{"audio": [波形]}、
    {"tsaudio": 波形}（带时间标签的纯音频）、{"av": 视频文件路径} 之一或为空。图片与视频帧已经缩放好（mm_media），预处理
    不再改变尺寸。"""
    import numpy as np
    from PIL import Image

    from pipeline.eval.run_eval import SAMPLING_RATE

    if media.get("tsaudio") is not None:
        return timed_audio_inputs(processor = processor, prompt = prompt, wave = media["tsaudio"])
    kwargs = {"text": [prompt], "return_tensors": "pt"}
    if media.get("images"):
        images = []
        for path in media["images"]:
            with Image.open(fp = path) as handle:
                images.append(handle.convert(mode = "RGB"))
        kwargs["images"] = images
    if media.get("video"):
        kwargs["videos"] = [np.load(file = media["video"]["frames"])]
        kwargs["video_metadata"] = [video_metadata(meta = media["video"]["meta"])]
        kwargs["do_sample_frames"] = False
        kwargs["cap_pixels_per_frame"] = True
    if media.get("audio") is not None:
        kwargs["audio"] = media["audio"]
        kwargs["sampling_rate"] = SAMPLING_RATE
    if media.get("av"):
        kwargs["videos"] = [str(media["av"])]
        kwargs["use_audio_in_video"] = True
        kwargs["cap_pixels_per_frame"] = True
    return processor(**kwargs)


def generate(
    model,
    processor,
    inputs,
    max_new_tokens: int,
    first_logits: int = 0,
    sampling: dict | None = None,
    seed: int = 0,
) -> dict:
    """生成一条：贪心（sampling 为空）或按 sampling（temperature、top_p、top_k、presence_penalty 中给出的项）采样。

    返回 {"token_ids"（生成的，含结束符）, "text"（清理后的回答）, "prompt_token_ids", "first_logits"（首步 logits 最大的
    first_logits 个 [token id, logit]，first_logits 为 0 时为 None）, "seconds"}。
    """
    import torch

    device = next(model.parameters()).device
    inputs = inputs.to(device = device)
    for key in ("input_features", "pixel_values", "pixel_values_videos"):
        if key in inputs:
            inputs[key] = inputs[key].to(dtype = torch.bfloat16)
    extra = {"return_dict_in_generate": True, "output_logits": first_logits > 0}
    if sampling:
        torch.manual_seed(seed = seed)
        extra.update(do_sample = True, **{key: value for key, value in sampling.items() if key != "presence_penalty"})
        if sampling.get("presence_penalty"):
            raise ValueError("transformers 的 generate 没有 presence_penalty，带惩罚的采样只用 vLLM")
    else:
        extra["do_sample"] = False
    stop_ids = processor.tokenizer.convert_tokens_to_ids(tokens = STOP_TOKENS)
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens = max_new_tokens,
            use_cache = True,
            pad_token_id = processor.tokenizer.pad_token_id,
            eos_token_id = stop_ids,
            **extra,
        )
    seconds = time.perf_counter() - start
    prompt_ids = inputs["input_ids"][0].tolist()
    new_ids = output.sequences[0, len(prompt_ids):].tolist()
    # 截到第一个结束符（含结束符），与 vLLM 的结果写法相同
    for position, token in enumerate(new_ids):
        if token in stop_ids:
            new_ids = new_ids[: position + 1]
            break
    first = None
    if first_logits > 0:
        values, ids = torch.topk(input = output.logits[0][0].float(), k = first_logits, dim = -1)
        first = [[int(token), float(value)] for token, value in zip(ids.tolist(), values.tolist())]
    text = processor.tokenizer.decode(token_ids = new_ids, skip_special_tokens = False)
    return {
        "token_ids": new_ids,
        "raw_text": text,
        "text": clean_output(text = processor.tokenizer.decode(token_ids = new_ids, skip_special_tokens = True)),
        "prompt_token_ids": prompt_ids,
        "first_logits": first,
        "seconds": round(number = seconds, ndigits = 3),
    }


# ---------------------------------------------------------------- 独立进程：逐条生成（mm_local 启动）


def read_jsonl(path: Path) -> list:
    import json

    if not Path(path).exists():
        return []
    with open(file = path, encoding = "utf-8") as handle:
        return [json.loads(s = line) for line in handle if line.strip()]


def run(args, log) -> int:
    """读 --requests（每行 rid、prompt、media、max_tokens，可选 sampling、seed、first_logits），逐条生成，结果逐行追加到
    --out（已有的 rid 跳过，中途结束后可以续跑）。后面几条的预处理（解码视频、算特征）在后台线程中提前做。"""
    import json
    from concurrent.futures import ThreadPoolExecutor

    import torch

    requests = read_jsonl(path = args.requests)
    done = {row["rid"] for row in read_jsonl(path = args.out)}
    todo = [request for request in requests if request["rid"] not in done]
    log(f"{len(requests)} 条请求，已完成 {len(done)}，待做 {len(todo)}")
    if not todo:
        return 0
    model, processor = load(
        model_dir = args.model_dir,
        projector = args.projector,
        language_model = args.language_model,
        log = log,
    )

    def prepare(request):
        media = dict(request.get("media") or {})
        try:
            if media.get("audio_paths"):
                from pipeline.eval.run_eval import load_waveform

                media["audio"] = [load_waveform(path = path) for path in media.pop("audio_paths")]
            if media.get("tsaudio_path"):
                from pipeline.eval.run_eval import load_waveform

                media["tsaudio"] = load_waveform(path = media.pop("tsaudio_path"))
            return build_inputs(processor = processor, prompt = request["prompt"], media = media), None
        except Exception as error:  # 单条失败（例如视频没有可解码的音轨）时记下原因，不中断
            return None, f"{type(error).__name__}: {error}"

    start = time.perf_counter()
    count = 0
    ahead = max(1, args.prefetch) * 2
    with ThreadPoolExecutor(max_workers = max(1, args.prefetch)) as pool, open(file = args.out, mode = "a", encoding = "utf-8") as out:
        futures = [pool.submit(prepare, request) for request in todo[:ahead]]
        for position, request in enumerate(todo):
            inputs, error = futures[position].result()
            futures[position] = None
            if position + ahead < len(todo):
                futures.append(pool.submit(prepare, todo[position + ahead]))
            if error is not None:
                row = {"rid": request["rid"], "error": error}
                log(f"{request['rid']} 预处理失败：{error[:200]}")
            else:
                try:
                    result = generate(
                        model = model,
                        processor = processor,
                        inputs = inputs,
                        max_new_tokens = int(request["max_tokens"]),
                        first_logits = int(request.get("first_logits", 0)),
                        sampling = request.get("sampling"),
                        seed = int(request.get("seed", 0)),
                    )
                except torch.OutOfMemoryError as oom:
                    torch.cuda.empty_cache()
                    row = {"rid": request["rid"], "error": f"OutOfMemoryError: {str(oom)[:200]}"}
                    log(f"{request['rid']} 显存不足，跳过")
                else:
                    if not args.keep_prompt_ids:
                        result["prompt_len"] = len(result.pop("prompt_token_ids"))
                    row = {"rid": request["rid"], **result}
            del inputs
            out.write(json.dumps(obj = row, ensure_ascii = False) + "\n")
            out.flush()
            count += 1
            if count % 50 == 0 or count == len(todo):
                elapsed = time.perf_counter() - start
                log(f"{count} / {len(todo)} 条，{elapsed:.0f} 秒（每条 {elapsed / count:.2f} 秒）")
    return 0


def main(argv: list | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required = True, type = Path)
    parser.add_argument("--projector", default = None, type = Path)
    parser.add_argument("--language-model", default = None, type = Path)
    parser.add_argument("--requests", required = True, type = Path)
    parser.add_argument("--out", required = True, type = Path)
    parser.add_argument("--prefetch", default = 3, type = int, help = "后台预处理的线程数（提前准备两倍于此的条数）")
    parser.add_argument("--keep-prompt-ids", action = "store_true", help = "结果中保留展开后的提示 token id（与 vLLM 核对用）")
    args = parser.parse_args(args = argv)

    def log(message):
        print(f"{time.strftime('%H:%M:%S')} {message}", flush = True)

    return run(args = args, log = log)


if __name__ == "__main__":
    raise SystemExit(main())
