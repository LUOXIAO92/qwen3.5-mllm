"""声学语音语言识别（Audio Spoken LID）：用本地缓存的 Whisper-large-v3 单步语言标记分布筛除错语种录音。

针对 YODAS2、Emilia、WorldSpeech、#75 野生视频及 Malaya-STT 等含早期低质 ASR 伪标签或元数据误标的数据集：
若仅依赖重转写后的文本做语言识别（GlotLID），单语种或强制目标语言的 ASR（如波斯语 nemotron-farsi、指定语言码的
omniASR / Qwen3-ASR）会把英语或其他外语录音按音译拼写成目标语言文字，从而绕过文本语言识别。

本模块直接对原始音频波形（支持虚拟切分 offset_s / duration_s）提取 log-mel 特征，只执行一次编码器前向与解码器首步
``<|startoftranscript|>`` 语言标记（100 种语言）概率分布计算，不做自回归文本解码（RTX 5090 bf16 下约 2,500–3,500 倍实时）：
1. 在主 ASR 运行前：把声学语言不符的样本在 ``length_check.jsonl`` 中标为 ``ok = false``（``reason = audio_lid:...``），
   既彻底杜绝外语音译污染，又省去后续主/交叉 ASR 的冗余推理；
2. ``--filter-manifest`` 模式：对已完成核对的目录事后复核 ``manifest.jsonl``，剔除声学语言不符的条目并重写 ``manifest.jsonl``。
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pipeline.asr.audio_io import load_audio, raise_nofile

DEFAULT_MODEL = "openai/whisper-large-v3"
SAMPLE_RATE = 16000
LOAD_WORKERS = 64

# 项目 18 种语言码 -> Whisper 语言码
PROJECT_TO_WHISPER = {
    "zh": "zh",
    "en": "en",
    "ja": "ja",
    "ko": "ko",
    "de": "de",
    "fr": "fr",
    "ru": "ru",
    "pt": "pt",
    "es": "es",
    "it": "it",
    "id": "id",
    "ms": "ms",
    "th": "th",
    "vi": "vi",
    "fil": "tl",
    "ar": "ar",
    "tr": "tr",
    "fa": "fa",
}


def judge_audio_lang(
    expected_lang: str,
    lang_probs: dict[str, float],
    min_prob: float = 0.50,
) -> tuple[bool, str, str, float, float]:
    """根据 Whisper 100 语种声学概率判定该段录音是否属于 expected_lang。

    返回 (是否通过, 拒绝原因或空字符串, 最高概率语种码, 最高概率, 目标语种概率)。
    """
    if not lang_probs:
        return False, "audio_lid_empty", "unk", 0.0, 0.0
    target_code = PROJECT_TO_WHISPER[expected_lang]
    pred_code, pred_prob = max(lang_probs.items(), key = lambda kv: kv[1])
    target_prob = float(lang_probs.get(target_code, 0.0))

    if expected_lang == "ms":
        p_ms = float(lang_probs.get("ms", 0.0))
        p_id = float(lang_probs.get("id", 0.0))
        if pred_code == "ms" and p_ms >= min_prob:
            return True, "", pred_code, pred_prob, p_ms
        # 马来语与印尼语声学接近：若声学明显偏向纯印尼语（p_id > 0.85 且 p_ms < 0.10）直接剔除；
        # 若两者合计占优且具有一定马来语概率，则放行交由重转写后的印尼语专属词表与 GlotLID 二次把关
        if pred_code in ("ms", "id") and (p_ms + p_id) >= 0.60 and p_ms >= 0.12 and not (p_id > 0.85 and p_ms < 0.10):
            return True, "", pred_code, pred_prob, p_ms
        return False, f"audio_lid:{pred_code}:{pred_prob:.2f}(ms={p_ms:.2f},id={p_id:.2f})", pred_code, pred_prob, p_ms

    if pred_code == target_code and target_prob >= min_prob:
        return True, "", pred_code, pred_prob, target_prob
    return False, f"audio_lid:{pred_code}:{pred_prob:.2f}(target={target_prob:.2f})", pred_code, pred_prob, target_prob


def _read_jsonl(path: Path) -> list[dict]:
    with open(file = path, mode = "r", encoding = "utf-8") as handle:
        return [json.loads(s = line) for line in handle if line.strip()]


def _write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(file = tmp, mode = "w", encoding = "utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(obj = row, ensure_ascii = False) + "\n")
    tmp.replace(path)


def run_audio_lid(
    out_dir: Path,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 128,
    min_prob: float = 0.50,
    filter_manifest: bool = False,
) -> dict:
    raise_nofile()
    out_resolved = out_dir.resolve()
    lid_cache_path = out_dir / "audio_lid.jsonl"
    cached: dict[str, dict] = {}
    if lid_cache_path.exists():
        for row in _read_jsonl(path = lid_cache_path):
            cached[row["sample_id"]] = row

    if filter_manifest:
        manifest_rows = _read_jsonl(path = out_dir / "manifest.jsonl")
        candidates = [
            {
                "sample_id": r["sample_id"],
                "lang": r["lang"],
                "audio_path": r["audio_path"],
                "offset_s": r.get("offset_s"),
                "duration_s": r.get("duration_s"),
            }
            for r in manifest_rows
        ]
    else:
        tasks = {r["sample_id"]: r for r in _read_jsonl(path = out_dir / "tasks.jsonl")}
        synth = {r["sample_id"]: r for r in _read_jsonl(path = out_dir / "synth_results.jsonl")}
        length_rows = _read_jsonl(path = out_dir / "length_check.jsonl")
        candidates = []
        for lrow in length_rows:
            if not lrow.get("ok"):
                continue
            sid = lrow["sample_id"]
            srec = synth[sid]
            candidates.append({
                "sample_id": sid,
                "lang": tasks[sid]["lang"],
                "audio_path": srec["audio_path"],
                "offset_s": srec.get("offset_s"),
                "duration_s": srec.get("duration_s"),
            })

    todo = [c for c in candidates if c["sample_id"] not in cached]
    t0 = time.time()

    if todo:
        from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration

        local_only = not Path(model_name).exists()
        try:
            feat_extractor = WhisperFeatureExtractor.from_pretrained(
                pretrained_model_name_or_path = model_name,
                local_files_only = local_only,
            )
            model = WhisperForConditionalGeneration.from_pretrained(
                pretrained_model_name_or_path = model_name,
                dtype = torch.bfloat16,
                device_map = "cuda",
                local_files_only = local_only,
            ).eval()
        except Exception:
            feat_extractor = WhisperFeatureExtractor.from_pretrained(pretrained_model_name_or_path = model_name)
            model = WhisperForConditionalGeneration.from_pretrained(
                pretrained_model_name_or_path = model_name,
                dtype = torch.bfloat16,
                device_map = "cuda",
            ).eval()
        gen_cfg = model.generation_config

        code_id_pairs = sorted(
            [(tok.strip("<|>"), int(tid)) for tok, tid in gen_cfg.lang_to_id.items()],
            key = lambda x: x[1],
        )
        codes = [c for c, _ in code_id_pairs]
        lang_ids_tensor = torch.tensor(data = [tid for _, tid in code_id_pairs], dtype = torch.long, device = model.device)
        sot_id = int(gen_cfg.decoder_start_token_id)

        def _load_item(item: dict) -> np.ndarray:
            ap = Path(item["audio_path"])
            full_path = ap if ap.is_absolute() else out_resolved / ap
            # 取前 15 秒足够 Whisper 编码器稳定判别口语语种，且减少一半解码与 STFT 开销
            dur = item.get("duration_s")
            cap_dur = min(float(dur), 15.0) if dur is not None else 15.0
            return load_audio(
                path = full_path,
                offset_s = item.get("offset_s"),
                duration_s = cap_dur,
                sample_rate = SAMPLE_RATE,
            )

        def _extract_chunk(chunk_waves: list[np.ndarray]) -> torch.Tensor:
            return feat_extractor(
                raw_speech = chunk_waves,
                sampling_rate = SAMPLE_RATE,
                return_tensors = "pt",
            ).input_features[:, :, :3000]

        lid_cache_path.parent.mkdir(parents = True, exist_ok = True)
        with open(file = lid_cache_path, mode = "a", encoding = "utf-8") as append_f, ThreadPoolExecutor(
            max_workers = LOAD_WORKERS
        ) as pool, ThreadPoolExecutor(max_workers = 16) as stft_pool:
            for window_start in range(0, len(todo), 4096):
                window = todo[window_start : window_start + 4096]
                futs = [pool.submit(_load_item, item) for item in window]
                waves = []
                load_errs = {}
                for idx, fut in enumerate(futs):
                    try:
                        waves.append(fut.result())
                    except Exception as err:
                        waves.append(np.zeros(shape = SAMPLE_RATE, dtype = np.float32))
                        load_errs[idx] = str(err)

                sub_batches = [waves[s : s + batch_size] for s in range(0, len(window), batch_size)]
                feat_batches = list(stft_pool.map(_extract_chunk, sub_batches))

                for b_idx, b_start in enumerate(range(0, len(window), batch_size)):
                    b_items = window[b_start : b_start + batch_size]
                    feats = feat_batches[b_idx].to(device = model.device, dtype = torch.bfloat16)
                    dec_ids = torch.full(
                        size = (len(b_items), 1),
                        fill_value = sot_id,
                        dtype = torch.long,
                        device = model.device,
                    )
                    with torch.inference_mode():
                        logits = model(
                            input_features = feats,
                            decoder_input_ids = dec_ids,
                            use_cache = False,
                        ).logits[:, -1]
                        probs = torch.softmax(input = logits.index_select(dim = -1, index = lang_ids_tensor).float(), dim = -1)
                    probs_np = probs.cpu().numpy()

                    for local_i, (item, p_vec) in enumerate(zip(b_items, probs_np)):
                        win_idx = b_start + local_i
                        sid = item["sample_id"]
                        if win_idx in load_errs:
                            rec = {
                                "sample_id": sid,
                                "expected_lang": item["lang"],
                                "pred_lang": "err",
                                "pred_prob": 0.0,
                                "target_prob": 0.0,
                                "ok": False,
                                "reason": f"audio_lid_load_error:{load_errs[win_idx][:80]}",
                            }
                        else:
                            prob_map = {c: float(v) for c, v in zip(codes, p_vec)}
                            ok, reason, pred_c, pred_p, tgt_p = judge_audio_lang(
                                expected_lang = item["lang"],
                                lang_probs = prob_map,
                                min_prob = min_prob,
                            )
                            rec = {
                                "sample_id": sid,
                                "expected_lang": item["lang"],
                                "pred_lang": pred_c,
                                "pred_prob": round(pred_p, 4),
                                "target_prob": round(tgt_p, 4),
                                "ok": ok,
                                "reason": reason,
                            }
                        cached[sid] = rec
                        append_f.write(json.dumps(obj = rec, ensure_ascii = False) + "\n")
                append_f.flush()

    passed = 0
    dropped_reasons: dict[str, int] = {}
    if filter_manifest:
        kept_manifest = []
        for r in manifest_rows:
            verdict = cached[r["sample_id"]]
            if verdict["ok"]:
                passed += 1
                kept_manifest.append(r)
            else:
                bucket = verdict["reason"].split("(")[0]
                dropped_reasons[bucket] = dropped_reasons.get(bucket, 0) + 1
        if len(kept_manifest) != len(manifest_rows):
            _write_jsonl_atomic(path = out_dir / "manifest.jsonl", rows = kept_manifest)
    else:
        updated_length = []
        for lrow in length_rows:
            sid = lrow["sample_id"]
            if lrow.get("ok") and sid in cached:
                verdict = cached[sid]
                if verdict["ok"]:
                    passed += 1
                else:
                    lrow = {**lrow, "ok": False, "reason": verdict["reason"]}
                    bucket = verdict["reason"].split("(")[0]
                    dropped_reasons[bucket] = dropped_reasons.get(bucket, 0) + 1
            updated_length.append(lrow)
        _write_jsonl_atomic(path = out_dir / "length_check.jsonl", rows = updated_length)

    top_drops = dict(sorted(dropped_reasons.items(), key = lambda kv: (-kv[1], kv[0]))[:20])
    stats = {
        "out_dir": str(out_dir),
        "checked": len(candidates),
        "newly_inferred": len(todo),
        "passed": passed,
        "dropped": len(candidates) - passed,
        "top_drop_reasons": top_drops,
        "wall_s": round(time.time() - t0, 1),
    }
    (out_dir / "audio_lid_stats.json").write_text(
        data = json.dumps(obj = stats, ensure_ascii = False, indent = 2),
        encoding = "utf-8",
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description = "Whisper-large-v3 声学语种识别过滤")
    parser.add_argument("--out-dir", required = True, type = Path)
    parser.add_argument("--model", default = DEFAULT_MODEL)
    parser.add_argument("--batch-size", type = int, default = 128)
    parser.add_argument("--min-prob", type = float, default = 0.50)
    parser.add_argument(
        "--filter-manifest",
        action = "store_true",
        help = "对已生成 manifest.jsonl 的目录事后复核并剔除错语种样本",
    )
    args = parser.parse_args()
    stats = run_audio_lid(
        out_dir = args.out_dir,
        model_name = args.model,
        batch_size = args.batch_size,
        min_prob = args.min_prob,
        filter_manifest = args.filter_manifest,
    )
    print(json.dumps(obj = stats, ensure_ascii = False), file = sys.stdout)


if __name__ == "__main__":
    main()
