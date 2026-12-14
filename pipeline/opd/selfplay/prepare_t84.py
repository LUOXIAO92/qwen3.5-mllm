"""任务 #84 数据准备：#75 180 题多语种 av 留出验证集 + 3,200 题零泄漏八小轮全模态训练清单。

分阶段可断点续跑子命令（已存在输出文件时默认跳过，传入 --overwrite 重跑）：
- prepare-raw：纯 CPU + 网络缓存裸图 Parquet 分片，确定性隔离 eval_av_180_raw.jsonl 并抽取 3,200 题训练原始素材池。
- build-manifests：GPU 锁保护下完成日语长视频 ASR 补标点、Qwen3-ForcedAligner 批量打轴、Qwen3.5-2B 非思考造题与
  eval_av_180 级联参照生成、OmniVoice 批量 TTS 合成、5A(B_word)/5B(A_clause) V2 提示构造，以及分层 8 小轮拆轮与
  前 80% / 后 20% 课程退火（rounds/round_01..08/manifest.jsonl）。
"""

from __future__ import annotations

import argparse
import fcntl
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from pipeline.asr import causal_timestamps
from pipeline.eval import makesense_ts, mm_local, mm_media, mm_vllm
from pipeline.eval.vllm_host import stop_ids_of
from pipeline.opd import selfplay
from pipeline.opd.selfplay import causal_qc, generate_questions, prepare_pools, sample_answers, stem_meta
from pipeline.opd.store import read_jsonl, write_jsonl

CJK_LANGS = ("zh", "ja", "ko")
ALIGNER_NON_CJK_LANGS = ("en", "ru", "es", "pt", "de", "fr", "it")
ALIGNER_OTHER_6 = ("ru", "es", "pt", "de", "fr", "it")
NON_ALIGNER_LANGS = ("ar", "th", "vi", "id", "tr", "ms", "fa", "fil")
POOL5B_AUDIO_LANGS = ("en", "ko", "ru", "zh", "ja", "es")

DEFAULT_WORK_DIR = Path("/home/luoxiao/workspace/qwen3.5-asr-work")
DEFAULT_T86_POOLS = DEFAULT_WORK_DIR / "data" / "T86" / "pools.jsonl"
DEFAULT_T86_400_POOLS = DEFAULT_WORK_DIR / "data" / "T86_400" / "pools_200.jsonl"
DEFAULT_T82_POOLS = DEFAULT_WORK_DIR / "data" / "T82" / "pools" / "pools_all.jsonl"
DEFAULT_OPENIMAGES_TAR = Path("/mnt/f/models/qwen3.5-asr/dataset/image/google/open-images-v7/validation.tar.gz")
DEFAULT_CROSSMODAL_TGZ = Path("/mnt/f/models/qwen3.5-asr/dataset/image/google/crossmodal-3600/images.tgz")

# OCR（112 张）与 STEM（112 张）零泄漏 HF Parquet 分片配置（跳过前 32 条避开 #82）
T84_HF_IMAGE_SPECS = (
    {
        "tag": "docmatix",
        "domain": "ocr",
        "repo": "HuggingFaceM4/Docmatix",
        "shards": ("data/train-00000-of-01106-8ce5201aa40b0141.parquet",),
        "count": 38,
        "skip": 32,
        "extract": "images_first",
    },
    {
        "tag": "pixmo_docs_charts",
        "domain": "ocr",
        "repo": "allenai/pixmo-docs",
        "shards": ("charts/train-00000-of-00050.parquet",),
        "count": 10,
        "skip": 32,
        "extract": "image",
    },
    {
        "tag": "pixmo_docs_tables",
        "domain": "ocr",
        "repo": "allenai/pixmo-docs",
        "shards": ("tables/train-00000-of-00014.parquet",),
        "count": 10,
        "skip": 32,
        "extract": "image",
    },
    {
        "tag": "pixmo_docs_diagrams",
        "domain": "ocr",
        "repo": "allenai/pixmo-docs",
        "shards": ("diagrams/train-00000-of-00006.parquet",),
        "count": 9,
        "skip": 32,
        "extract": "image",
    },
    {
        "tag": "pixmo_docs_other",
        "domain": "ocr",
        "repo": "allenai/pixmo-docs",
        "shards": ("other/train-00000-of-00040.parquet",),
        "count": 8,
        "skip": 32,
        "extract": "image",
    },
    {
        "tag": "synthdog_zh",
        "domain": "ocr",
        "repo": "naver-clova-ix/synthdog-zh",
        "shards": ("data/train-00000-of-00087-1f833e8d4a79cb62.parquet",),
        "count": 37,
        "skip": 32,
        "extract": "image",
    },
    {
        "tag": "arxivcap",
        "domain": "stem",
        "repo": "MMInstruction/ArxivCap",
        # 严格只取 <= 2022 分片，避开 MathVista PaperQA
        "shards": ("data/arXiv_src_2101_001.parquet", "data/arXiv_src_2201_001.parquet"),
        "count": 56,
        "skip": 32,
        "extract": "arxivcap",
    },
    {
        "tag": "cosyn_math",
        "domain": "stem",
        "repo": "allenai/CoSyn-400K",
        "shards": ("math/train-00000-of-00013.parquet",),
        "count": 16,
        "skip": 32,
        "extract": "image",
    },
    {
        "tag": "cosyn_circuit",
        "domain": "stem",
        "repo": "allenai/CoSyn-400K",
        "shards": ("circuit/train-00000-of-00001.parquet",),
        "count": 14,
        "skip": 32,
        "extract": "image",
    },
    {
        "tag": "cosyn_chemical",
        "domain": "stem",
        "repo": "allenai/CoSyn-400K",
        "shards": ("chemical/train-00000-of-00001.parquet",),
        "count": 14,
        "skip": 32,
        "extract": "image",
    },
    {
        "tag": "cosyn_diagram",
        "domain": "stem",
        "repo": "allenai/CoSyn-400K",
        "shards": ("diagram/train-00000-of-00014.parquet",),
        "count": 12,
        "skip": 32,
        "extract": "image",
    },
)

LANG_PROMPT_NAMES = {
    "zh": "中文（简体中文）",
    "en": "English",
    "ja": "日本語",
    "ko": "한국어",
    "de": "Deutsch",
    "fr": "Français",
    "ru": "Русский",
    "pt": "Português",
    "es": "Español",
    "it": "Italiano",
    "id": "Bahasa Indonesia",
    "ms": "Bahasa Melayu",
    "th": "ภาษาไทย",
    "vi": "Tiếng Việt",
    "fil": "Filipino / Tagalog",
    "ar": "العربية",
    "tr": "Türkçe",
    "fa": "فارسی",
}

_ARABIC_CHAR_RE = re.compile(pattern = r"[\u0600-\u06ff]")
_THAI_CHAR_RE = re.compile(pattern = r"[\u0e00-\u0e7f]")


def _run_with_gpu_lock(gpu_lock: Path | None, cmd: list[str], cwd: Path | None = None) -> None:
    """在 gpu.lock（与 flock 兼容）保护下串行执行 GPU 子命令。"""
    if gpu_lock is None:
        res = subprocess.run(args = cmd, cwd = cwd, check = False)
        if res.returncode != 0:
            raise RuntimeError(f"命令失败（退出码 {res.returncode}）：{' '.join(cmd)}")
        return
    gpu_lock.parent.mkdir(parents = True, exist_ok = True)
    with open(file = gpu_lock, mode = "a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            res = subprocess.run(args = cmd, cwd = cwd, check = False)
            if res.returncode != 0:
                raise RuntimeError(f"命令失败（退出码 {res.returncode}）：{' '.join(cmd)}")
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def video_key_of(row: dict) -> tuple[str, str] | None:
    """规范化提取视频唯一键 (source_or_dir, clip_id)。"""
    cid = row.get("clip_id")
    if not cid:
        return None
    src = row.get("source_dir") or row.get("source")
    if not src:
        return None
    return (str(src), str(cid))


def load_t84_exclusions(
    t72_path: Path = prepare_pools.DEFAULT_T72_MAKESENSE,
    t81_110_path: Path = prepare_pools.DEFAULT_T81_110,
    t81_55_path: Path = prepare_pools.DEFAULT_T81_55,
    t82_pools_path: Path = DEFAULT_T82_POOLS,
    t86_pools_path: Path = DEFAULT_T86_POOLS,
    t86_400_pools_path: Path = DEFAULT_T86_400_POOLS,
) -> dict:
    """合并 #72、#81、#82、#86 与 #86_400 全部已用样本 ID，确保零重叠。"""
    excl = causal_qc._load_t86_exclusions(
        t72_path = t72_path,
        t81_110_path = t81_110_path,
        t81_55_path = t81_55_path,
        t82_pools_path = t82_pools_path,
        t86_pools_path = t86_pools_path,
    )
    excl["replay_ids"] = set()
    excl["stem_keys"] = set()
    for extra_path in (t82_pools_path, t86_pools_path, t86_400_pools_path):
        if extra_path is None or not Path(extra_path).exists():
            continue
        for row in read_jsonl(path = extra_path):
            for key in ("v2b_sample_id", "utt_id", "source_id"):
                val = row.get(key)
                if val:
                    excl["v2b_ids"].add(str(val))
                    match = makesense_ts.SAMPLE_ID.search(string = f'"sample_id": "{val}"')
                    if match is not None:
                        excl["t72_uids"].add(match.group(2))
            if row.get("source_sample_id"):
                excl["replay_ids"].add(str(row["source_sample_id"]))
            if row.get("topic_id") and row.get("question_type") and row.get("difficulty"):
                excl["stem_keys"].add((
                    str(row.get("lang") or ""),
                    str(row["topic_id"]),
                    str(row["question_type"]),
                    str(row["difficulty"]),
                ))
            cid = row.get("clip_id")
            if cid:
                excl["clip_ids"].add(str(cid))
                for skey in ("source_dir", "source"):
                    if row.get(skey):
                        excl["video_keys"].add((str(row[skey]), str(cid)))
    return excl


def video_transcript_problem(
    text: str,
    lang: str,
    duration_s: float,
    is_5a: bool = False,
    min_chars: int = 30,
    min_punct: int = 1,
    check_density: bool = True,
) -> str | None:
    """视频转写质量过滤；对非 Aligner 语种放开阿拉伯文/泰文的 foreign_script_noise 拦截。"""
    s = str(text or "").strip()
    if lang in selfplay.ALIGNER_LANGS_10:
        return causal_qc.transcript_quality_problem(
            text = s,
            lang = lang,
            duration_s = duration_s,
            is_5a = is_5a,
            min_chars = min_chars,
            min_punct = min_punct,
            check_density = check_density,
        )
    if len(s) < min_chars or causal_qc._NON_SPEECH_RE.match(string = s) is not None:
        return "too_short_or_nonspeech"
    if causal_qc._HALLUCINATION_AND_ABUSE_RE.search(string = s) is not None:
        return "hallucination_or_abuse"
    if lang in ("ar", "fa"):
        if len(_ARABIC_CHAR_RE.findall(string = s)) < 10:
            return "insufficient_arabic_chars"
    elif lang == "th":
        if len(_THAI_CHAR_RE.findall(string = s)) < 10:
            return "insufficient_thai_chars"
    else:
        if causal_qc._ARABIC_RE.search(string = s) is not None or causal_qc._THAI_RE.search(string = s) is not None:
            return "foreign_script_noise"
    tokens = re.findall(pattern = r"[^\W\d_]+", string = s)
    if len(tokens) >= 6 and len({w.lower() for w in tokens}) < 4:
        return "repetitive_words"
    return None


def _collect_all_video_rows(video_base: Path) -> list[dict]:
    """扫描 #75 各来源视频清单（不预先过滤转写，供静音视频与有声视频共用）。"""
    rows: list[dict] = []
    for src_dir in prepare_pools.VIDEO_SOURCES:
        manifest = video_base / src_dir / "manifest.jsonl"
        if not manifest.exists():
            continue
        with open(file = manifest, mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(s = line)
                vrel = row.get("video_path")
                if not vrel:
                    continue
                arel = row.get("audio_path")
                cid = str(row.get("clip_id") or "")
                if not cid:
                    continue
                rows.append({
                    "source_dir": src_dir,
                    "source": str(row.get("source") or src_dir),
                    "clip_id": cid,
                    "lang": str(row.get("lang") or "unknown"),
                    "duration": float(row.get("duration") or 0.0),
                    "transcript": str(row.get("transcript") or "").strip(),
                    "video_path": video_base / src_dir / vrel,
                    "audio_path": (video_base / src_dir / arel) if arel else (video_base / src_dir / vrel),
                    "timecoded_segments": None,
                })
    return rows


def _attach_finevideo_timecodes(cand: dict, video_base: Path) -> dict:
    """为 FineVideo 长视频读取原生 clips/<id>.json 中的 timecoded_text_to_speech 片段。"""
    if cand["source_dir"] != "HuggingFaceFV__finevideo":
        return cand
    json_path = video_base / cand["source_dir"] / "clips" / f"{cand['clip_id']}.json"
    if not json_path.exists():
        return cand
    try:
        meta = json.loads(s = json_path.read_text(encoding = "utf-8"))
        tts_entries = meta.get("timecoded_text_to_speech") or []
        if tts_entries:
            punct_tx = " ".join(str(e.get("text") or "").strip() for e in tts_entries if str(e.get("text") or "").strip())
            if punct_tx:
                return {**cand, "transcript": punct_tx, "timecoded_segments": tts_entries}
    except Exception:
        pass
    return cand


def _is_video_used(cand: dict, used_video_keys: set[tuple[str, str]], used_clip_ids: set[str]) -> bool:
    cid = str(cand["clip_id"])
    if cid in used_clip_ids:
        return True
    if (str(cand["source_dir"]), cid) in used_video_keys:
        return True
    if (str(cand["source"]), cid) in used_video_keys:
        return True
    return False


def _mark_video_used(cand: dict, used_video_keys: set[tuple[str, str]], used_clip_ids: set[str]) -> None:
    cid = str(cand["clip_id"])
    used_clip_ids.add(cid)
    used_video_keys.add((str(cand["source_dir"]), cid))
    used_video_keys.add((str(cand["source"]), cid))


def bucket_key_of(item: dict) -> int | str:
    """返回任务细分桶键：Pool 1-4 返回 int(pool)，Pool 5 返回 '5A' 或 '5B'。"""
    pool_id = int(item["pool"])
    if pool_id == 5:
        tg = str(item.get("task_group") or "").strip()
        if tg not in ("5A", "5B"):
            raise ValueError(f"Pool 5 样本缺少有效 task_group：{item.get('sample_id')} ({tg!r})")
        return tg
    return pool_id


def eval_bucket_key_of(item: dict) -> tuple[str, int | str]:
    """返回 eval_av_180 分片细分桶键：(eval_slice, 4|'5A'|'5B')。"""
    return (str(item.get("eval_slice") or ""), bucket_key_of(item = item))


def _load_cached_av_meta(
    out_stem: Path,
    cand: dict,
) -> dict | None:
    """仅当 .source.json 匹配当前 (source_dir, clip_id) 且完整媒体文件均存在时复用预处理缓存。"""
    source_sidecar = out_stem.with_name(name = out_stem.name + ".source.json")
    meta_json = out_stem.with_name(name = out_stem.name + ".json")
    flac_path = out_stem.with_name(name = out_stem.name + ".flac")
    if not (source_sidecar.is_file() and meta_json.is_file() and flac_path.is_file()):
        return None
    try:
        sig = json.loads(s = source_sidecar.read_text(encoding = "utf-8"))
        if sig.get("source_dir") != str(cand["source_dir"]) or sig.get("clip_id") != str(cand["clip_id"]):
            return None
        meta = json.loads(s = meta_json.read_text(encoding = "utf-8"))
        frames_p = Path(meta.get("frames") or "")
        audio_p = Path(meta.get("audio") or "")
        if not (frames_p.is_file() and audio_p.is_file()):
            return None
        meta["audio_flac"] = str(flac_path)
        return meta
    except Exception:
        return None


def _materialize_av_record(
    cand: dict,
    sid: str,
    pool: int,
    task_group: str | None,
    thinking: bool,
    out_dir: Path,
    model_dir: Path,
    tmp_dir: Path,
    extra: dict | None = None,
) -> dict | None:
    """预处理单条音视频片段（mm_media.prepare_av + 16 kHz FLAC），保留原视频时长。"""
    out_stem = out_dir / sid
    meta = _load_cached_av_meta(out_stem = out_stem, cand = cand)
    if meta is None:
        meta = prepare_pools._prepare_av_clip(
            video_path = cand["video_path"],
            audio_path = cand["audio_path"],
            out_stem = out_stem,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
        )
        if meta is None:
            return None
        source_sidecar = out_stem.with_name(name = out_stem.name + ".source.json")
        mm_media.write_json(
            path = source_sidecar,
            data = {
                "source_dir": str(cand["source_dir"]),
                "clip_id": str(cand["clip_id"]),
            },
        )
    dur_s = round(number = float(meta["duration"] or cand["duration"]), ndigits = 3)
    vmeta = {
        "total_num_frames": meta["total_num_frames"],
        "fps": meta["fps"],
        "duration": meta["duration"],
        "source_height": meta["source_height"],
        "source_width": meta["source_width"],
        "height": meta["height"],
        "width": meta["width"],
        "frames_indices": meta["frames_indices"],
        "video_timestamps": meta["video_timestamps"],
        "audio_start_seconds": meta["audio_start_seconds"],
        "audio_samples": meta["audio_samples"],
        "av_tokens": meta.get("av_tokens"),
    }
    rec = {
        "sample_id": sid,
        "pool": pool,
        "media_type": "av",
        "modality": "av",
        "lang": cand["lang"],
        "thinking": bool(thinking),
        "source": cand["source"],
        "source_dir": cand["source_dir"],
        "clip_id": cand["clip_id"],
        "duration_s": dur_s,
        "num_samples": int(meta["audio_samples"]),
        "origin_shift_s": round(number = float(meta["audio_start_seconds"]), ndigits = 3),
        "av_source_path": str(cand["video_path"]),
        "audio_path": meta["audio_flac"],
        "video_frames": meta["frames"],
        "video_meta": vmeta,
        "av_prep": {
            "frames": meta["frames"],
            "audio": meta["audio"],
            "meta": str(out_stem.with_name(name = out_stem.name + ".json")),
        },
        "av_tokens": meta.get("av_tokens"),
        "source_transcript": cand["transcript"],
        "transcript": cand["transcript"],
        "timecoded_segments": cand.get("timecoded_segments"),
    }
    if task_group is not None:
        rec["task_group"] = task_group
    if extra:
        rec.update(extra)
    return rec


def _extract_5b_audio_record(
    cand: dict,
    sid: str,
    out_dir: Path,
) -> dict | None:
    """从 90–480s 长视频提取 16 kHz FLAC 纯音频，保持原始时长分布不裁剪。"""
    import soundfile as sf

    out_dir.mkdir(parents = True, exist_ok = True)
    flac_path = out_dir / f"{sid}.flac"
    try:
        dur = mm_media.convert_audio(source = cand["audio_path"], out_path = flac_path)
        wave, sr = sf.read(file = str(flac_path), dtype = "float32", always_2d = False)
        if sr != causal_timestamps.SAMPLE_RATE or getattr(wave, "size", 0) == 0:
            flac_path.unlink(missing_ok = True)
            return None
        rms = float(np.sqrt(np.mean(np.square(wave))))
        if rms <= 1e-4:
            flac_path.unlink(missing_ok = True)
            return None
        num_samples = int(wave.shape[0])
    except Exception:
        flac_path.unlink(missing_ok = True)
        return None
    return {
        "sample_id": sid,
        "pool": 5,
        "task_group": "5B",
        "media_type": "audio",
        "modality": "audio",
        "lang": cand["lang"],
        "thinking": True,
        "source": cand["source"],
        "source_dir": cand["source_dir"],
        "clip_id": cand["clip_id"],
        "duration_s": round(number = float(dur), ndigits = 3),
        "num_samples": num_samples,
        "origin_shift_s": 0.0,
        "audio_path": str(flac_path),
        "source_transcript": cand["transcript"],
        "transcript": cand["transcript"],
        "timecoded_segments": cand.get("timecoded_segments"),
    }


def _needs_asr_punct(lang: str, transcript: str, task_group: str | None) -> bool:
    """日语长视频（5B）等若缺少足够句末标点，标记由阶段 B Qwen3-ASR-1.7B 补全带标点转写。"""
    if task_group == "5B" and lang == "ja":
        sent_end = sum(1 for ch in str(transcript or "") if ch in causal_timestamps.SENTENCE_END_CHARS)
        return sent_end < 6
    return False


def _pick_videos_for_spec(
    candidates_by_lang: dict[str, list[dict]],
    quotas: list[tuple[str, int]],
    used_video_keys: set[tuple[str, str]],
    used_clip_ids: set[str],
    rng: random.Random,
    materialize_fn,
    workers: int = 4,
    shuffle: bool = True,
    allow_shortfall: bool = False,
) -> list[dict]:
    """按 (lang, count) 配额并发提取并校验合格视频，失败项自动从同语言剩余候选补齐。"""
    picked_all: list[dict] = []
    for lang, need in quotas:
        if need <= 0:
            continue
        pool = list(candidates_by_lang.get(lang, []))
        if shuffle:
            rng.shuffle(pool)
        got: list[dict] = []
        idx = 0
        while len(got) < need and idx < len(pool):
            batch_cands = []
            while len(batch_cands) < max(need - len(got), 1) and idx < len(pool):
                cand = pool[idx]
                idx += 1
                if _is_video_used(cand = cand, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids):
                    continue
                _mark_video_used(cand = cand, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids)
                batch_cands.append(cand)
            if not batch_cands:
                break
            with ThreadPoolExecutor(max_workers = max(1, int(workers))) as executor:
                results = list(executor.map(materialize_fn, batch_cands))
            for item in results:
                if item is not None and len(got) < need:
                    got.append(item)
        if len(got) < need and not allow_shortfall:
            raise RuntimeError(f"语言 {lang} 合格视频不足：{len(got)} < {need}")
        picked_all.extend(got)
    return picked_all


EVAL_RESERVE_TARGETS = {
    ("in_domain_cjk", "4"): 6,
    ("in_domain_cjk", "5A"): 6,
    ("in_domain_cjk", "5B"): 4,
    ("ood_en", "4"): 4,
    ("ood_en", "5A"): 3,
    ("ood_en", "5B"): 3,
    ("ood_other", "4"): 8,
    ("ood_other", "5A"): 6,
    ("ood_other", "5B"): 3,
}


def _trailing_int_of_sid(sid: str) -> int:
    m = re.search(pattern = r"(\d+)$", string = str(sid))
    return int(m.group(1)) if m is not None else 0


def _eval_reserve_complete(reserve_rows: list[dict]) -> bool:
    """检查 eval_av_180 备用池是否已覆盖 4 / 5A / 5B 三个组与三个切片的最低配额。"""
    counts = Counter((str(r.get("eval_slice") or ""), str(r.get("task_group") or "")) for r in reserve_rows)
    return all(counts.get(k, 0) >= v for k, v in EVAL_RESERVE_TARGETS.items())


def _collect_eval_video_buckets(
    video_rows: list[dict],
    video_base: Path,
    used_video_keys: set[tuple[str, str]],
    used_clip_ids: set[str],
) -> tuple[dict[str, list[dict]], dict[str, list[dict]], dict[str, list[dict]]]:
    """收集尚未使用的 eval_av_180 Pool 4 / 5A / 5B 候选视频按语种分桶。"""
    p4_by_lang: dict[str, list[dict]] = defaultdict(list)
    p5a_by_lang: dict[str, list[dict]] = defaultdict(list)
    p5b_by_lang: dict[str, list[dict]] = defaultdict(list)

    for row in video_rows:
        if _is_video_used(cand = row, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids):
            continue
        lang = row["lang"]
        dur = row["duration"]
        tx = row["transcript"]
        if not tx:
            continue
        if 15.0 <= dur < 90.0:
            if video_transcript_problem(text = tx, lang = lang, duration_s = dur, is_5a = False, min_chars = 30, min_punct = 0) is None:
                p4_by_lang[lang].append(row)
        if lang in selfplay.ALIGNER_LANGS_10 and 10.0 <= dur <= 45.0:
            if video_transcript_problem(text = tx, lang = lang, duration_s = dur, is_5a = True, min_chars = 28, min_punct = 0) is None:
                p5a_by_lang[lang].append(row)
        if lang in selfplay.ALIGNER_LANGS_10 and 90.0 <= dur <= 300.0:
            cand = _attach_finevideo_timecodes(cand = row, video_base = video_base)
            tx2 = cand["transcript"]
            sent_end = sum(1 for ch in tx2 if ch in causal_timestamps.SENTENCE_END_CHARS)
            min_p = 0 if lang == "ja" else 6
            if (lang == "ja" or sent_end >= 6) and video_transcript_problem(
                text = tx2,
                lang = lang,
                duration_s = dur,
                is_5a = False,
                min_chars = 80 if lang == "ja" else 120,
                min_punct = min_p,
            ) is None:
                p5b_by_lang[lang].append(cand)
    return p4_by_lang, p5a_by_lang, p5b_by_lang


def _top_up_eval_reserve(
    existing_reserve: list[dict],
    video_rows: list[dict],
    video_base: Path,
    media_dir: Path,
    model_dir: Path,
    tmp_dir: Path,
    rng: random.Random,
    used_video_keys: set[tuple[str, str]],
    used_clip_ids: set[str],
    workers: int,
    p4_by_lang: dict[str, list[dict]] | None = None,
    p5a_by_lang: dict[str, list[dict]] | None = None,
    p5b_by_lang: dict[str, list[dict]] | None = None,
    start_seq: int = 200,
) -> list[dict]:
    """补齐 eval_av_180 备用池，覆盖 4 / 5A / 5B 三个组与 in_domain_cjk / ood_en / ood_other 三个切片。"""
    eval_dir = media_dir / "eval_av_180"
    eval_dir.mkdir(parents = True, exist_ok = True)
    if p4_by_lang is None or p5a_by_lang is None or p5b_by_lang is None:
        p4_by_lang, p5a_by_lang, p5b_by_lang = _collect_eval_video_buckets(
            video_rows = video_rows,
            video_base = video_base,
            used_video_keys = used_video_keys,
            used_clip_ids = used_clip_ids,
        )

    reserve_rows = list(existing_reserve)
    max_existing_num = max([_trailing_int_of_sid(sid = r.get("sample_id", "")) for r in reserve_rows] + [start_seq])
    seq = {"n": max_existing_num}

    def next_sid(prefix: str) -> str:
        seq["n"] += 1
        return f"{prefix}-{seq['n']:03d}"

    counts = Counter((str(r.get("eval_slice") or ""), str(r.get("task_group") or "")) for r in reserve_rows)
    slice_langs = {
        ("in_domain_cjk", "4"): ("zh", "ja", "ko"),
        ("in_domain_cjk", "5A"): ("zh", "ja", "ko"),
        ("in_domain_cjk", "5B"): ("zh", "ko"),
        ("ood_en", "4"): ("en",),
        ("ood_en", "5A"): ("en",),
        ("ood_en", "5B"): ("en",),
        ("ood_other", "4"): ("ru", "es", "ar", "de", "fr", "pt", "it", "vi", "tr"),
        ("ood_other", "5A"): ALIGNER_OTHER_6,
        ("ood_other", "5B"): ("ru", "es", "de", "fr", "pt", "it"),
    }
    bucket_map = {
        "4": (4, p4_by_lang),
        "5A": (5, p5a_by_lang),
        "5B": (5, p5b_by_lang),
    }

    for (eval_slice, task_group), target in EVAL_RESERVE_TARGETS.items():
        cur_have = counts.get((eval_slice, task_group), 0)
        deficit = target - cur_have
        if deficit <= 0:
            continue
        pool_id, cand_map = bucket_map[task_group]
        langs = slice_langs[(eval_slice, task_group)]
        added_here: list[dict] = []
        idx_l = 0
        while len(added_here) < deficit and idx_l < len(langs) * deficit:
            lang = langs[idx_l % len(langs)]
            idx_l += 1
            extra = {
                "eval_slice": eval_slice,
                "is_reserve": True,
            }
            if task_group == "5A":
                extra["split_mode"] = "pause_clause" if (len(added_here) % 2 == 0) else "arbitrary_word"
                extra["question_style"] = "short_makesense" if (len(added_here) % 5 == 4) else "verbatim_explicit"
            got = _pick_videos_for_spec(
                candidates_by_lang = cand_map,
                quotas = [(lang, 1)],
                used_video_keys = used_video_keys,
                used_clip_ids = used_clip_ids,
                rng = rng,
                materialize_fn = lambda c, tg=task_group, pid=pool_id, ex=extra: _materialize_av_record(
                    cand = c,
                    sid = next_sid(prefix = f"eval-res-{tg.lower()}-{c['lang']}"),
                    pool = pid,
                    task_group = tg,
                    thinking = True,
                    out_dir = eval_dir,
                    model_dir = model_dir,
                    tmp_dir = tmp_dir,
                    extra = {
                        **ex,
                        **(
                            {"needs_asr_punct": _needs_asr_punct(lang = c["lang"], transcript = c["transcript"], task_group = "5B")}
                            if tg == "5B"
                            else {}
                        ),
                    },
                ),
                workers = workers,
                allow_shortfall = True,
            )
            added_here.extend(got)
        reserve_rows.extend(added_here)
    return reserve_rows


def _prepare_eval_av_180(
    video_rows: list[dict],
    video_base: Path,
    media_dir: Path,
    model_dir: Path,
    tmp_dir: Path,
    rng: random.Random,
    used_video_keys: set[tuple[str, str]],
    used_clip_ids: set[str],
    workers: int,
) -> tuple[list[dict], list[dict]]:
    """最先从 #75 隔离 180 题多语种 av 验证集（域内 CJK 60 + 域外 en 30 + 域外其他 90）。"""
    eval_dir = media_dir / "eval_av_180"
    eval_dir.mkdir(parents = True, exist_ok = True)

    p4_by_lang, p5a_by_lang, p5b_by_lang = _collect_eval_video_buckets(
        video_rows = video_rows,
        video_base = video_base,
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
    )

    seq = {"n": 0}

    def next_sid(prefix: str) -> str:
        seq["n"] += 1
        return f"{prefix}-{seq['n']:03d}"

    eval_rows: list[dict] = []

    # 1. CJK 60（zh, ja, ko 各 20 = 12 P4 + 5 5A + 3 5B）
    for lang in CJK_LANGS:
        rows_p4 = _pick_videos_for_spec(
            candidates_by_lang = p4_by_lang,
            quotas = [(lang, 12)],
            used_video_keys = used_video_keys,
            used_clip_ids = used_clip_ids,
            rng = rng,
            materialize_fn = lambda c, l=lang: _materialize_av_record(
                cand = c,
                sid = next_sid(prefix = f"eval-p4-{l}"),
                pool = 4,
                task_group = "4",
                thinking = True,
                out_dir = eval_dir,
                model_dir = model_dir,
                tmp_dir = tmp_dir,
                extra = {"eval_slice": "in_domain_cjk"},
            ),
            workers = workers,
        )
        eval_rows.extend(rows_p4)

        rows_5a = _pick_videos_for_spec(
            candidates_by_lang = p5a_by_lang,
            quotas = [(lang, 5)],
            used_video_keys = used_video_keys,
            used_clip_ids = used_clip_ids,
            rng = rng,
            materialize_fn = lambda c, l=lang: _materialize_av_record(
                cand = c,
                sid = next_sid(prefix = f"eval-5a-{l}"),
                pool = 5,
                task_group = "5A",
                thinking = True,
                out_dir = eval_dir,
                model_dir = model_dir,
                tmp_dir = tmp_dir,
                extra = {"eval_slice": "in_domain_cjk"},
            ),
            workers = workers,
        )
        for idx, item in enumerate(rows_5a):
            item["split_mode"] = "pause_clause" if idx % 2 == 0 else "arbitrary_word"
            item["question_style"] = "short_makesense" if idx == 4 else "verbatim_explicit"
        eval_rows.extend(rows_5a)

        rows_5b = _pick_videos_for_spec(
            candidates_by_lang = p5b_by_lang,
            quotas = [(lang, 3)],
            used_video_keys = used_video_keys,
            used_clip_ids = used_clip_ids,
            rng = rng,
            materialize_fn = lambda c, l=lang: _materialize_av_record(
                cand = c,
                sid = next_sid(prefix = f"eval-5b-{l}"),
                pool = 5,
                task_group = "5B",
                thinking = True,
                out_dir = eval_dir,
                model_dir = model_dir,
                tmp_dir = tmp_dir,
                extra = {
                    "eval_slice": "in_domain_cjk",
                    "needs_asr_punct": _needs_asr_punct(lang = c["lang"], transcript = c["transcript"], task_group = "5B"),
                },
            ),
            workers = workers,
        )
        eval_rows.extend(rows_5b)

    # 2. 域外英语 en 30（18 P4 + 6 5A + 6 5B）
    eval_rows.extend(_pick_videos_for_spec(
        candidates_by_lang = p4_by_lang,
        quotas = [("en", 18)],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = lambda c: _materialize_av_record(
            cand = c,
            sid = next_sid(prefix = "eval-p4-en"),
            pool = 4,
            task_group = "4",
            thinking = True,
            out_dir = eval_dir,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
            extra = {"eval_slice": "ood_en"},
        ),
        workers = workers,
    ))
    en_5a = _pick_videos_for_spec(
        candidates_by_lang = p5a_by_lang,
        quotas = [("en", 6)],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = lambda c: _materialize_av_record(
            cand = c,
            sid = next_sid(prefix = "eval-5a-en"),
            pool = 5,
            task_group = "5A",
            thinking = True,
            out_dir = eval_dir,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
            extra = {"eval_slice": "ood_en"},
        ),
        workers = workers,
    )
    for idx, item in enumerate(en_5a):
        item["split_mode"] = "pause_clause" if idx % 2 == 0 else "arbitrary_word"
        item["question_style"] = "short_makesense" if idx == 5 else "verbatim_explicit"
    eval_rows.extend(en_5a)
    eval_rows.extend(_pick_videos_for_spec(
        candidates_by_lang = p5b_by_lang,
        quotas = [("en", 6)],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = lambda c: _materialize_av_record(
            cand = c,
            sid = next_sid(prefix = "eval-5b-en"),
            pool = 5,
            task_group = "5B",
            thinking = True,
            out_dir = eval_dir,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
            extra = {"eval_slice": "ood_en", "needs_asr_punct": False},
        ),
        workers = workers,
    ))

    # 3. 域外其他语种 90（24 5A + 12 5B + 54 P4）
    other_5a = _pick_videos_for_spec(
        candidates_by_lang = p5a_by_lang,
        quotas = [(lang, 4) for lang in ALIGNER_OTHER_6],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = lambda c: _materialize_av_record(
            cand = c,
            sid = next_sid(prefix = f"eval-5a-{c['lang']}"),
            pool = 5,
            task_group = "5A",
            thinking = True,
            out_dir = eval_dir,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
            extra = {"eval_slice": "ood_other"},
        ),
        workers = workers,
    )
    for idx, item in enumerate(other_5a):
        item["split_mode"] = "pause_clause" if idx % 2 == 0 else "arbitrary_word"
        item["question_style"] = "short_makesense" if idx % 5 == 4 else "verbatim_explicit"
    eval_rows.extend(other_5a)

    # 5B av（12 题）：从 ru, es, de, fr, pt, it 中按可用数量均衡抽取（es 最多取 3 条给训练 5B 留出余量）
    es_5b_avail = min(3, len(p5b_by_lang.get("es", [])))
    de_5b_avail = min(1, len(p5b_by_lang.get("de", [])))
    ru_5b_need = 12 - es_5b_avail - de_5b_avail
    quotas_5b_other = [("ru", ru_5b_need)]
    if es_5b_avail > 0:
        quotas_5b_other.append(("es", es_5b_avail))
    if de_5b_avail > 0:
        quotas_5b_other.append(("de", de_5b_avail))
    eval_rows.extend(_pick_videos_for_spec(
        candidates_by_lang = p5b_by_lang,
        quotas = quotas_5b_other,
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = lambda c: _materialize_av_record(
            cand = c,
            sid = next_sid(prefix = f"eval-5b-{c['lang']}"),
            pool = 5,
            task_group = "5B",
            thinking = True,
            out_dir = eval_dir,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
            extra = {"eval_slice": "ood_other", "needs_asr_punct": False},
        ),
        workers = workers,
    ))

    # Pool 4 音画问答 54 题：均衡覆盖 Aligner_6 + ar/vi/tr/id/th/ms 等非 CJK 非 en 语种
    other_p4_langs = ("ru", "es", "pt", "de", "fr", "it", "ar", "vi", "tr", "ms", "id", "th", "fa", "fil")
    p4_other_buckets = {
        lang: [c for c in p4_by_lang.get(lang, []) if not _is_video_used(cand = c, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids)]
        for lang in other_p4_langs
        if p4_by_lang.get(lang)
    }
    p4_other_picked: list[dict] = []
    # 先按语言轮转抽样候选，再并发预处理并失败替补
    active_langs = [lang for lang in other_p4_langs if p4_other_buckets.get(lang)]
    for lang in active_langs:
        rng.shuffle(p4_other_buckets[lang])
    cursors = {lang: 0 for lang in active_langs}
    while len(p4_other_picked) < 54:
        progressed = False
        for lang in active_langs:
            if len(p4_other_picked) >= 54:
                break
            bucket = p4_other_buckets[lang]
            while cursors[lang] < len(bucket):
                cand = bucket[cursors[lang]]
                cursors[lang] += 1
                if _is_video_used(cand = cand, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids):
                    continue
                _mark_video_used(cand = cand, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids)
                rec = _materialize_av_record(
                    cand = cand,
                    sid = next_sid(prefix = f"eval-p4-{lang}"),
                    pool = 4,
                    task_group = "4",
                    thinking = True,
                    out_dir = eval_dir,
                    model_dir = model_dir,
                    tmp_dir = tmp_dir,
                    extra = {"eval_slice": "ood_other"},
                )
                if rec is None:
                    continue
                p4_other_picked.append(rec)
                progressed = True
                break
        if not progressed:
            break
    if len(p4_other_picked) < 54:
        raise RuntimeError(f"eval_av_180 域外其他语种 Pool 4 不足：{len(p4_other_picked)} < 54")
    eval_rows.extend(p4_other_picked)

    if len(eval_rows) != 180:
        raise RuntimeError(f"eval_av_180 题数错误：{len(eval_rows)} != 180")

    reserve_rows = _top_up_eval_reserve(
        existing_reserve = [],
        video_rows = video_rows,
        video_base = video_base,
        media_dir = media_dir,
        model_dir = model_dir,
        tmp_dir = tmp_dir,
        rng = rng,
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        workers = workers,
        p4_by_lang = p4_by_lang,
        p5a_by_lang = p5a_by_lang,
        p5b_by_lang = p5b_by_lang,
        start_seq = seq["n"],
    )
    return eval_rows, reserve_rows


def _sample_stem_excluding(
    count: int,
    seed: int,
    langs: tuple[str, ...],
    question_types: tuple[str, ...],
    used_stem_keys: set[tuple[str, str, str, str]],
) -> list[dict]:
    """抽取 STEM 元指令并排除已用 (lang, topic_id, question_type, difficulty) 组合。"""
    oversample = stem_meta.sample_stem_specs(
        count = int(count * 2) + 64,
        seed = seed,
        langs = langs,
        question_types = question_types,
    )
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for spec in oversample:
        k = (spec["lang"], spec["topic_id"], spec["question_type"], spec["difficulty"])
        if k in used_stem_keys:
            continue
        used_stem_keys.add(k)
        by_lang[spec["lang"]].append(spec)
    return prepare_pools.stratified_pick(
        by_lang = by_lang,
        langs = langs,
        total = count,
        rng = random.Random(x = seed + 17),
        id_fn = lambda r: (r["lang"], r["topic_id"], r["question_type"], r["difficulty"]),
    )


def _assign_balanced_thinking(rows: list[dict], group_key = None) -> None:
    """按组（或语言）均匀分配严格 1:1 的 thinking = True / False。"""
    buckets: dict = defaultdict(list)
    for row in rows:
        k = group_key(row) if group_key is not None else row.get("lang")
        buckets[k].append(row)
    global_idx = 0
    for k in sorted(buckets.keys(), key = str):
        for row in buckets[k]:
            row["thinking"] = (global_idx % 2 == 0)
            global_idx += 1


def _prepare_train_pool_1(
    replay_dir: Path,
    rng: random.Random,
    used_replay_ids: set[str],
    used_stem_keys: set[tuple[str, str, str, str]],
) -> tuple[list[dict], list[dict]]:
    """Pool 1（640 题）：320 stem_meta + 320 #70 回放提示（含 free_sys_chat*），18 语种均衡，thinking 1:1。"""
    langs18 = selfplay.TARGET_LANGS_18
    lang_set = set(langs18)

    sys_by_lang: dict[str, list[dict]] = defaultdict(list)
    for sub in ("free_sys_chat", "free_sys_chat_think"):
        path = replay_dir / sub / "train" / "samples.jsonl"
        if not path.exists():
            continue
        scanned = prepare_pools._scan_replay_rows(path = path, langs = lang_set, require_system = True)
        for lang, items in scanned.items():
            sys_by_lang[lang].extend(items)

    chat_by_lang: dict[str, list[dict]] = defaultdict(list)
    for sub in ("free_chat", "free_chat_think"):
        path = replay_dir / sub / "train" / "samples.jsonl"
        if not path.exists():
            continue
        scanned = prepare_pools._scan_replay_rows(path = path, langs = lang_set, require_system = False)
        for lang, items in scanned.items():
            chat_by_lang[lang].extend(items)

    picked_sys = prepare_pools.stratified_pick(
        by_lang = sys_by_lang,
        langs = langs18,
        total = 160,
        rng = rng,
        used_ids = used_replay_ids,
        id_fn = lambda r: r["source_sample_id"],
    )
    picked_chat = prepare_pools.stratified_pick(
        by_lang = chat_by_lang,
        langs = langs18,
        total = 160,
        rng = rng,
        used_ids = used_replay_ids,
        id_fn = lambda r: r["source_sample_id"],
    )
    replay_rows: list[dict] = []
    for idx, item in enumerate(picked_sys + picked_chat):
        replay_rows.append({
            "sample_id": f"t84-p1-replay-{idx:03d}",
            "pool": 1,
            "source_kind": "replay",
            "lang": item["lang"],
            "source_sample_id": item["source_sample_id"],
            "system_text": item["system_text"],
            "user_text": item["user_text"],
        })
    _assign_balanced_thinking(rows = replay_rows, group_key = lambda r: (r["system_text"] is not None, r["lang"]))

    stem_specs = _sample_stem_excluding(
        count = 320,
        seed = 8401,
        langs = langs18,
        question_types = stem_meta.QUESTION_TYPES[:6],
        used_stem_keys = used_stem_keys,
    )
    stem_rows: list[dict] = []
    for idx, spec in enumerate(stem_specs):
        stem_rows.append({
            "sample_id": f"t84-p1-stem-{idx:03d}",
            "pool": 1,
            "source_kind": "stem_meta",
            **spec,
        })
    _assign_balanced_thinking(rows = stem_rows, group_key = lambda r: r["lang"])

    reserve_specs = _sample_stem_excluding(
        count = 54,
        seed = 8402,
        langs = langs18,
        question_types = stem_meta.QUESTION_TYPES[:6],
        used_stem_keys = used_stem_keys,
    )
    reserve_rows = [
        {
            "sample_id": f"t84-p1-res-{idx:03d}",
            "pool": 1,
            "source_kind": "stem_meta",
            "thinking": (idx % 2 == 0),
            "is_reserve": True,
            **spec,
        }
        for idx, spec in enumerate(reserve_specs)
    ]
    return replay_rows + stem_rows, reserve_rows


def _prepare_train_pool_2(
    replay_dir: Path,
    v2b_18: dict[str, list[dict]],
    shard_dir: Path,
    media_dir: Path,
    rng: random.Random,
    used_replay_ids: set[str],
    used_v2b_ids: set[str],
    used_stem_keys: set[tuple[str, str, str, str]],
) -> tuple[list[dict], list[dict]]:
    """Pool 2（640 题）：320 v2b 真人语音 + 160 #70 short_spoken + 160 stem_meta oral_conceptual。"""
    langs18 = selfplay.TARGET_LANGS_18
    spoken_by_lang: dict[str, list[dict]] = defaultdict(list)
    for sub in ("free_chat", "free_chat_think"):
        path = replay_dir / sub / "train" / "samples.jsonl"
        if not path.exists():
            continue
        scanned = prepare_pools._scan_replay_rows(
            path = path,
            langs = set(langs18),
            require_system = False,
            short_spoken = True,
        )
        for lang, items in scanned.items():
            spoken_by_lang[lang].extend(items)

    picked_spoken = prepare_pools.stratified_pick(
        by_lang = spoken_by_lang,
        langs = langs18,
        total = 160,
        rng = rng,
        used_ids = used_replay_ids,
        id_fn = lambda r: r["source_sample_id"],
    )
    tts_chat_rows = [
        {
            "sample_id": f"t84-p2-ttschat-{idx:03d}",
            "pool": 2,
            "source_kind": "tts_free_chat",
            "lang": item["lang"],
            "source_sample_id": item["source_sample_id"],
            "user_text": item["user_text"],
        }
        for idx, item in enumerate(picked_spoken)
    ]
    _assign_balanced_thinking(rows = tts_chat_rows, group_key = lambda r: r["lang"])

    oral_specs = _sample_stem_excluding(
        count = 160,
        seed = 8403,
        langs = langs18,
        question_types = ("oral_conceptual",),
        used_stem_keys = used_stem_keys,
    )
    tts_stem_rows = [
        {
            "sample_id": f"t84-p2-ttsstem-{idx:03d}",
            "pool": 2,
            "source_kind": "tts_stem_oral",
            **spec,
        }
        for idx, spec in enumerate(oral_specs)
    ]
    _assign_balanced_thinking(rows = tts_stem_rows, group_key = lambda r: r["lang"])

    real_rows = prepare_pools._select_and_extract_v2b(
        buckets = v2b_18,
        langs = langs18,
        count = 320,
        out_dir = media_dir / "pool2_v2b",
        prefix = "t84-p2-v2b",
        shard_dir = shard_dir,
        rng = rng,
        used_v2b_ids = used_v2b_ids,
        min_dur = 1.5,
        max_dur = 30.0,
    )
    v2b_rows = [
        {
            **item,
            "pool": 2,
            "source_kind": "v2b_real",
        }
        for item in real_rows
    ]
    _assign_balanced_thinking(rows = v2b_rows, group_key = lambda r: r["lang"])

    reserve_v2b = prepare_pools._select_and_extract_v2b(
        buckets = v2b_18,
        langs = langs18,
        count = 28,
        out_dir = media_dir / "pool2_v2b",
        prefix = "t84-p2-resv2b",
        shard_dir = shard_dir,
        rng = rng,
        used_v2b_ids = used_v2b_ids,
        min_dur = 1.5,
        max_dur = 30.0,
    )
    reserve_oral = _sample_stem_excluding(
        count = 28,
        seed = 8404,
        langs = langs18,
        question_types = ("oral_conceptual",),
        used_stem_keys = used_stem_keys,
    )
    reserve_rows = [
        {**item, "pool": 2, "source_kind": "v2b_real", "thinking": (idx % 2 == 0), "is_reserve": True}
        for idx, item in enumerate(reserve_v2b)
    ] + [
        {
            "sample_id": f"t84-p2-resstem-{idx:03d}",
            "pool": 2,
            "source_kind": "tts_stem_oral",
            "thinking": (idx % 2 == 0),
            "is_reserve": True,
            **spec,
        }
        for idx, spec in enumerate(reserve_oral)
    ]
    return v2b_rows + tts_chat_rows + tts_stem_rows, reserve_rows


def _extract_tar_images(
    archive_path: Path,
    tag: str,
    count: int,
    out_dir: Path,
    start_index: int,
    skip: int = 0,
    sid_prefix: str = "t84-p3-img",
) -> list[dict]:
    """流式遍历本地 tar.gz / tgz 压缩包抽取前 count 张合规自然场景图片，不解包整个归档。"""
    from PIL import Image

    if not archive_path.exists():
        raise FileNotFoundError(f"本地自然图归档不存在：{archive_path}")
    results: list[dict] = []
    matched = 0
    with tarfile.open(name = str(archive_path), mode = "r:gz") as tf:
        for member in tf:
            if len(results) >= count:
                break
            if not member.isfile():
                continue
            low = member.name.lower()
            if not low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                continue
            fobj = tf.extractfile(member = member)
            if fobj is None:
                continue
            raw = fobj.read()
            try:
                img = Image.open(fp = io.BytesIO(initial_bytes = raw))
                img.load()
            except Exception:
                continue
            if min(img.width, img.height) < 128:
                continue
            matched += 1
            if matched <= skip:
                continue
            rgb = img.convert(mode = "RGB") if img.mode != "RGB" else img
            sid = f"{sid_prefix}-{start_index + len(results):03d}"
            meta = mm_media.prepare_image(image = rgb, out_path = out_dir / f"{sid}.png")
            results.append({
                "sample_id": sid,
                "pool": 3,
                "media_type": "image",
                "modality": "image",
                "image_domain": "natural",
                "image_source_repo": f"local/{tag}",
                "image_source_tag": tag,
                "image_path": meta["path"],
                "height": meta["height"],
                "width": meta["width"],
                "tokens": meta["tokens"],
            })
    if len(results) < count:
        raise RuntimeError(f"本地自然图 {archive_path} 不足：{len(results)} < {count}")
    return results


def _stream_cached_hf_images(
    spec: dict,
    out_dir: Path,
    parquet_cache_dir: Path,
    start_index: int,
) -> list[dict]:
    """下载 1–2 个 Parquet 分片缓存到本地后只读图像列提取图片（完全丢弃文本/QA列）。"""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    parquet_cache_dir.mkdir(parents = True, exist_ok = True)
    local_files = []
    for shard in spec["shards"]:
        cached = hf_hub_download(
            repo_id = spec["repo"],
            repo_type = "dataset",
            filename = shard,
            local_dir = str(parquet_cache_dir / spec["repo"].replace("/", "__")),
        )
        local_files.append(cached)

    dataset = load_dataset(path = "parquet", data_files = local_files, split = "train", streaming = True)
    results: list[dict] = []
    seen = 0
    skip_n = int(spec.get("skip", 0))
    extract = spec["extract"]
    for row in dataset:
        if len(results) >= spec["count"]:
            break
        candidates = []
        if extract == "image":
            candidates.append(row.get("image"))
        elif extract == "images_first":
            imgs = row.get("images") or []
            if imgs:
                candidates.append(imgs[0])
        elif extract == "arxivcap":
            for cap_item in row.get("caption_images") or []:
                for cil in cap_item.get("cil_pairs") or []:
                    if cil.get("image") is not None:
                        candidates.append(cil["image"])
                        break
                if candidates:
                    break
        for cand in candidates:
            if len(results) >= spec["count"]:
                break
            pil = prepare_pools._to_pil_image(obj = cand)
            if pil is None:
                continue
            seen += 1
            if seen <= skip_n:
                continue
            sid = f"t84-p3-img-{start_index + len(results):03d}"
            meta = mm_media.prepare_image(image = pil, out_path = out_dir / f"{sid}.png")
            results.append({
                "sample_id": sid,
                "pool": 3,
                "media_type": "image",
                "modality": "image",
                "image_domain": spec["domain"],
                "image_source_repo": spec["repo"],
                "image_source_tag": spec["tag"],
                "image_path": meta["path"],
                "height": meta["height"],
                "width": meta["width"],
                "tokens": meta["tokens"],
            })
    if len(results) < spec["count"]:
        raise RuntimeError(f"{spec['tag']} 图像抽样不足：{len(results)} < {spec['count']}")
    return results


def _prepare_train_pool_3(
    video_rows: list[dict],
    media_dir: Path,
    parquet_cache_dir: Path,
    openimages_tar: Path,
    crossmodal_tgz: Path,
    rng: random.Random,
    used_video_keys: set[tuple[str, str]],
    used_clip_ids: set[str],
    skip_hf_images: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Pool 3（480 题）：336 裸图（112 自然 + 112 OCR + 112 STEM）+ 144 无声纯视觉视频，18 语种提问均衡。"""
    img_dir = media_dir / "pool3_images"
    img_dir.mkdir(parents = True, exist_ok = True)
    img_rows: list[dict] = []

    img_rows.extend(_extract_tar_images(
        archive_path = openimages_tar,
        tag = "open_images_val",
        count = 56,
        out_dir = img_dir,
        start_index = len(img_rows),
    ))
    img_rows.extend(_extract_tar_images(
        archive_path = crossmodal_tgz,
        tag = "crossmodal_3600",
        count = 56,
        out_dir = img_dir,
        start_index = len(img_rows),
    ))
    if not skip_hf_images:
        for spec in T84_HF_IMAGE_SPECS:
            batch = _stream_cached_hf_images(
                spec = spec,
                out_dir = img_dir,
                parquet_cache_dir = parquet_cache_dir,
                start_index = len(img_rows),
            )
            img_rows.extend(batch)
    else:
        # 仅当显式测试模式跳过网络分片时用本地自然图补足 224 占位（正式运行绝不跳过）
        img_rows.extend(_extract_tar_images(
            archive_path = openimages_tar,
            tag = "open_images_extra",
            count = 224,
            out_dir = img_dir,
            start_index = len(img_rows),
            skip = 56,
        ))

    # 32 张自然场景备用裸图（16 open_images + 16 crossmodal，跳过主样本区间）
    reserve_images: list[dict] = []
    openimages_res_skip = (56 + 224) if skip_hf_images else 56
    reserve_images.extend(_extract_tar_images(
        archive_path = openimages_tar,
        tag = "open_images_val",
        count = 16,
        out_dir = img_dir,
        start_index = len(reserve_images),
        skip = openimages_res_skip,
        sid_prefix = "t84-p3-resimg",
    ))
    reserve_images.extend(_extract_tar_images(
        archive_path = crossmodal_tgz,
        tag = "crossmodal_3600",
        count = 16,
        out_dir = img_dir,
        start_index = len(reserve_images),
        skip = 56,
        sid_prefix = "t84-p3-resimg",
    ))

    # 144 段 15–60s 纯视觉消音视频 + 20 条备用视频
    silent_cands = [
        r for r in video_rows
        if 15.0 <= r["duration"] <= 60.0
        and r["source_dir"] != "ProgramComputer__avspeech-visual-audio"
        and not _is_video_used(cand = r, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids)
    ]
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in silent_cands:
        by_src[r["source_dir"]].append(r)
    src_keys = tuple(sorted(by_src.keys()))
    for k in src_keys:
        rng.shuffle(by_src[k])

    vid_dir = media_dir / "pool3_video_silent"
    vid_dir.mkdir(parents = True, exist_ok = True)
    picked_videos: list[dict] = []
    cursors = {k: 0 for k in src_keys}
    target_vid_total = 144 + 20  # 含 20 条备用（合计 Pool 3 备用 52 >= 48）
    while len(picked_videos) < target_vid_total:
        progressed = False
        for src in src_keys:
            if len(picked_videos) >= target_vid_total:
                break
            bucket = by_src[src]
            while cursors[src] < len(bucket):
                cand = bucket[cursors[src]]
                cursors[src] += 1
                if _is_video_used(cand = cand, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids):
                    continue
                if not cand["video_path"].exists():
                    continue
                sid = f"t84-p3-vid-{len(picked_videos):03d}"
                out_stem = vid_dir / sid
                try:
                    meta = mm_media.prepare_video(video_path = cand["video_path"], out_stem = out_stem)
                except Exception:
                    continue
                _mark_video_used(cand = cand, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids)
                picked_videos.append({
                    "sample_id": sid,
                    "pool": 3,
                    "media_type": "video",
                    "modality": "video",
                    "source": cand["source"],
                    "source_dir": cand["source_dir"],
                    "clip_id": cand["clip_id"],
                    "duration_s": round(number = float(meta["duration"]), ndigits = 3),
                    "video_frames": str(out_stem.with_suffix(".npy")),
                    "video_meta": meta,
                })
                progressed = True
                break
        if not progressed:
            break
    if len(picked_videos) < 144:
        raise RuntimeError(f"Pool 3 纯视觉视频不足：{len(picked_videos)} < 144")

    main_videos = picked_videos[:144]
    reserve_videos = [{**v, "is_reserve": True} for v in picked_videos[144:]]

    langs18 = selfplay.TARGET_LANGS_18
    # 为图像按 domain、为视频分别均衡指定 18 语种提问语言与 1:1 thinking
    by_domain: dict[str, list[dict]] = defaultdict(list)
    for r in img_rows:
        by_domain[r["image_domain"]].append(r)
    for dom in ("natural", "ocr", "stem"):
        for idx, r in enumerate(by_domain[dom]):
            r["lang"] = langs18[idx % len(langs18)]
            r["thinking"] = (idx % 2 == 0)
    for idx, r in enumerate(main_videos):
        r["lang"] = langs18[idx % len(langs18)]
        r["thinking"] = (idx % 2 == 0)
    for idx, r in enumerate(reserve_images):
        r["lang"] = langs18[idx % len(langs18)]
        r["thinking"] = (idx % 2 == 0)
        r["is_reserve"] = True
    for idx, r in enumerate(reserve_videos):
        r["lang"] = langs18[idx % len(langs18)]
        r["thinking"] = (idx % 2 == 0)

    return img_rows + main_videos, reserve_images + reserve_videos


def _prepare_train_pool_4(
    video_rows: list[dict],
    media_dir: Path,
    model_dir: Path,
    tmp_dir: Path,
    rng: random.Random,
    used_video_keys: set[tuple[str, str]],
    used_clip_ids: set[str],
    workers: int,
) -> tuple[list[dict], list[dict]]:
    """Pool 4（640 题）：严格只用 zh/ja/ko 15 <= duration < 90s av 视频（214/213/213），thinking 1:1。"""
    p4_by_lang: dict[str, list[dict]] = defaultdict(list)
    for row in video_rows:
        if row["lang"] not in CJK_LANGS or not (15.0 <= row["duration"] < 90.0):
            continue
        if _is_video_used(cand = row, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids):
            continue
        tx = row["transcript"]
        if video_transcript_problem(text = tx, lang = row["lang"], duration_s = row["duration"], is_5a = False, min_chars = 30, min_punct = 0) is None:
            p4_by_lang[row["lang"]].append(row)

    out_dir = media_dir / "pool4_av"
    out_dir.mkdir(parents = True, exist_ok = True)
    seq = {"n": 0}

    def next_sid(prefix: str) -> str:
        seq["n"] += 1
        return f"{prefix}-{seq['n']:03d}"

    picked = _pick_videos_for_spec(
        candidates_by_lang = p4_by_lang,
        quotas = [("zh", 214), ("ja", 213), ("ko", 213)],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = lambda c: _materialize_av_record(
            cand = c,
            sid = next_sid(prefix = f"t84-p4-{c['lang']}"),
            pool = 4,
            task_group = "4",
            thinking = True,
            out_dir = out_dir,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
        ),
        workers = workers,
    )
    _assign_balanced_thinking(rows = picked, group_key = lambda r: r["lang"])

    reserve = _pick_videos_for_spec(
        candidates_by_lang = p4_by_lang,
        quotas = [("zh", 22), ("ja", 22), ("ko", 22)],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = lambda c: _materialize_av_record(
            cand = c,
            sid = next_sid(prefix = f"t84-p4-res-{c['lang']}"),
            pool = 4,
            task_group = "4",
            thinking = True,
            out_dir = out_dir,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
            extra = {"is_reserve": True},
        ),
        workers = workers,
        allow_shortfall = True,
    )
    if len(reserve) < 64:
        for fallback_lang in ("zh", "ko", "ja"):
            if len(reserve) >= 66:
                break
            reserve.extend(_pick_videos_for_spec(
                candidates_by_lang = p4_by_lang,
                quotas = [(fallback_lang, 66 - len(reserve))],
                used_video_keys = used_video_keys,
                used_clip_ids = used_clip_ids,
                rng = rng,
                materialize_fn = lambda c: _materialize_av_record(
                    cand = c,
                    sid = next_sid(prefix = f"t84-p4-res-{c['lang']}"),
                    pool = 4,
                    task_group = "4",
                    thinking = True,
                    out_dir = out_dir,
                    model_dir = model_dir,
                    tmp_dir = tmp_dir,
                    extra = {"is_reserve": True},
                ),
                workers = workers,
                allow_shortfall = True,
            ))
    _assign_balanced_thinking(rows = reserve, group_key = lambda r: r["lang"])
    return picked, reserve


def select_5b_av_adaptive(
    cands_5b: dict[str, list[dict]],
    used_video_keys: set[tuple[str, str]],
    used_clip_ids: set[str],
    rng: random.Random,
    materialize_fn,
    workers: int = 4,
    target_total: int = 160,
) -> list[dict]:
    """为 5B av 严格从 zh/ja/ko 抽取 target_total 条：ja 按可用量 85% 动态封顶 52，缺口平分给 zh 与 ko。"""
    ja_avail = sum(
        1 for c in cands_5b.get("ja", [])
        if not _is_video_used(cand = c, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids)
    )
    ja_quota = min(52, max(0, int(ja_avail * 0.85)))
    got_ja = _pick_videos_for_spec(
        candidates_by_lang = cands_5b,
        quotas = [("ja", ja_quota)],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = materialize_fn,
        workers = workers,
        shuffle = False,
        allow_shortfall = True,
    )

    remaining = target_total - len(got_ja)
    zh_need = (remaining // 2) + (remaining % 2)
    ko_need = remaining // 2

    got_zh = _pick_videos_for_spec(
        candidates_by_lang = cands_5b,
        quotas = [("zh", zh_need)],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = materialize_fn,
        workers = workers,
        allow_shortfall = True,
    )
    ko_target = ko_need + max(0, zh_need - len(got_zh))
    got_ko = _pick_videos_for_spec(
        candidates_by_lang = cands_5b,
        quotas = [("ko", ko_target)],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = materialize_fn,
        workers = workers,
        allow_shortfall = True,
    )

    rows = got_zh + got_ko + got_ja
    if len(rows) < target_total:
        for fallback_lang in ("zh", "ko", "ja"):
            if len(rows) >= target_total:
                break
            rows.extend(_pick_videos_for_spec(
                candidates_by_lang = cands_5b,
                quotas = [(fallback_lang, target_total - len(rows))],
                used_video_keys = used_video_keys,
                used_clip_ids = used_clip_ids,
                rng = rng,
                materialize_fn = materialize_fn,
                workers = workers,
                shuffle = (fallback_lang != "ja"),
                allow_shortfall = True,
            ))

    if len(rows) < target_total:
        raise RuntimeError(f"Pool 5B av 严格 CJK 合格视频不足：{len(rows)} < {target_total}")
    rows = rows[:target_total]
    for item in rows:
        if item.get("lang") not in CJK_LANGS:
            raise AssertionError(f"5B av 混入非 CJK 语种：{item.get('lang')}")
    return rows


def _prepare_train_pool_5(
    v2b_10: dict[str, list[dict]],
    video_rows: list[dict],
    video_base: Path,
    shard_dir: Path,
    media_dir: Path,
    model_dir: Path,
    tmp_dir: Path,
    rng: random.Random,
    used_v2b_ids: set[str],
    used_video_keys: set[tuple[str, str]],
    used_clip_ids: set[str],
    workers: int,
) -> tuple[list[dict], list[dict]]:
    """Pool 5（800 题，全部 thinking = True）：480 5A（240 audio + 240 CJK av）+ 320 5B（160 audio + 160 CJK av）。"""
    langs10 = selfplay.ALIGNER_LANGS_10
    p5_dir = media_dir / "pool5"
    p5a_aud_dir = p5_dir / "5a_audio"
    p5a_av_dir = p5_dir / "5a_av"
    p5b_aud_dir = p5_dir / "5b_audio"
    p5b_av_dir = p5_dir / "5b_av"
    for d in (p5a_aud_dir, p5a_av_dir, p5b_aud_dir, p5b_av_dir):
        d.mkdir(parents = True, exist_ok = True)

    # 1. 5A 纯音频 240 题（v2b 6-30s，10 语种各 24 题）
    v2b_5a_clean: dict[str, list[dict]] = {}
    for lang in langs10:
        good = [
            r for r in v2b_10.get(lang, [])
            if 6.0 <= float(r["duration_s"]) <= 30.0
            and video_transcript_problem(
                text = r.get("original") or "",
                lang = lang,
                duration_s = float(r.get("duration_s") or 10.0),
                is_5a = False,
                min_chars = 16,
                min_punct = 0,
            ) is None
        ]
        v2b_5a_clean[lang] = good
    raw_5a_aud = prepare_pools._select_and_extract_v2b(
        buckets = v2b_5a_clean,
        langs = langs10,
        count = 240,
        out_dir = p5a_aud_dir,
        prefix = "t84-5a-aud",
        shard_dir = shard_dir,
        rng = rng,
        used_v2b_ids = used_v2b_ids,
        min_dur = 6.0,
        max_dur = 30.0,
    )
    rows_5a_aud: list[dict] = []
    by_lang_5a_aud: dict[str, list[dict]] = defaultdict(list)
    for item in raw_5a_aud:
        by_lang_5a_aud[item["lang"]].append(item)
    for li, lang in enumerate(langs10):
        for j, item in enumerate(by_lang_5a_aud[lang]):
            split_mode = "pause_clause" if ((li + j) % 2 == 0) else "arbitrary_word"
            qstyle = "short_makesense" if (j % 5 == 4) else "verbatim_explicit"
            rows_5a_aud.append({
                **item,
                "pool": 5,
                "task_group": "5A",
                "media_type": "audio",
                "modality": "audio",
                "thinking": True,
                "origin_shift_s": 0.0,
                "split_mode": split_mode,
                "question_style": qstyle,
                "source_transcript": item["transcript"],
            })

    # 2. 5A av 240 题（严格只用 zh, ja, ko 各 80 题，10-45s）
    cjk_5a_cands: dict[str, list[dict]] = defaultdict(list)
    for row in video_rows:
        if row["lang"] not in CJK_LANGS or not (10.0 <= row["duration"] <= 45.0):
            continue
        if _is_video_used(cand = row, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids):
            continue
        if video_transcript_problem(text = row["transcript"], lang = row["lang"], duration_s = row["duration"], is_5a = True, min_chars = 28, min_punct = 0) is None:
            cjk_5a_cands[row["lang"]].append(row)
    seq_5a = {"n": 0}

    def next_5a_sid(lang: str, prefix: str = "t84-5a-av") -> str:
        seq_5a["n"] += 1
        return f"{prefix}-{lang}-{seq_5a['n']:03d}"

    rows_5a_av = _pick_videos_for_spec(
        candidates_by_lang = cjk_5a_cands,
        quotas = [("zh", 80), ("ja", 80), ("ko", 80)],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = lambda c: _materialize_av_record(
            cand = c,
            sid = next_5a_sid(lang = c["lang"]),
            pool = 5,
            task_group = "5A",
            thinking = True,
            out_dir = p5a_av_dir,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
        ),
        workers = workers,
    )
    by_lang_5a_av: dict[str, list[dict]] = defaultdict(list)
    for item in rows_5a_av:
        by_lang_5a_av[item["lang"]].append(item)
    for li, lang in enumerate(CJK_LANGS):
        for j, item in enumerate(by_lang_5a_av[lang]):
            item["split_mode"] = "arbitrary_word" if ((li + j) % 2 == 0) else "pause_clause"
            item["question_style"] = "short_makesense" if (j % 5 == 4) else "verbatim_explicit"

    # 3. 5B 候选收集（90-480s；先挑严格 CJK 5B av 160 条：ja 动态上限 + 缺口平分给 zh/ko，再从剩余长视频挑 5B audio 160 条）
    cands_5b: dict[str, list[dict]] = defaultdict(list)
    allowed_5b = set(POOL5B_AUDIO_LANGS) | set(CJK_LANGS)
    for row in video_rows:
        if row["lang"] not in allowed_5b or not (90.0 <= row["duration"] <= 480.0):
            continue
        if _is_video_used(cand = row, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids):
            continue
        cand = _attach_finevideo_timecodes(cand = row, video_base = video_base)
        tx = cand["transcript"]
        sent_end = sum(1 for ch in tx if ch in causal_timestamps.SENTENCE_END_CHARS)
        min_p = 0 if row["lang"] == "ja" else 6
        if (row["lang"] == "ja" or sent_end >= 6) and video_transcript_problem(
            text = tx,
            lang = row["lang"],
            duration_s = row["duration"],
            is_5a = False,
            min_chars = 80 if row["lang"] == "ja" else 120,
            min_punct = min_p,
        ) is None:
            cands_5b[row["lang"]].append(cand)

    seq_5b_av = {"n": 0}

    def next_5b_av_sid(lang: str, prefix: str = "t84-5b-av") -> str:
        seq_5b_av["n"] += 1
        return f"{prefix}-{lang}-{seq_5b_av['n']:03d}"

    # 对日语长视频优先排入原带标点、不够再用缺标点且标 needs_asr_punct = True
    ja_with_punct = [c for c in cands_5b.get("ja", []) if not _needs_asr_punct(lang = "ja", transcript = c["transcript"], task_group = "5B")]
    ja_no_punct = [c for c in cands_5b.get("ja", []) if _needs_asr_punct(lang = "ja", transcript = c["transcript"], task_group = "5B")]
    rng.shuffle(ja_with_punct)
    rng.shuffle(ja_no_punct)
    cands_5b["ja"] = ja_with_punct + ja_no_punct

    rows_5b_av = select_5b_av_adaptive(
        cands_5b = cands_5b,
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = lambda c: _materialize_av_record(
            cand = c,
            sid = next_5b_av_sid(lang = c["lang"]),
            pool = 5,
            task_group = "5B",
            thinking = True,
            out_dir = p5b_av_dir,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
            extra = {
                "needs_asr_punct": _needs_asr_punct(lang = c["lang"], transcript = c["transcript"], task_group = "5B"),
            },
        ),
        workers = workers,
        target_total = 160,
    )

    # 4. 5B 纯音频 160 题（en, ko, ru, zh, ja, es 均衡分层抽取，绝不复用 video_key）
    rem_5b: dict[str, list[dict]] = {}
    for lang in POOL5B_AUDIO_LANGS:
        rem = [c for c in cands_5b.get(lang, []) if not _is_video_used(cand = c, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids)]
        rng.shuffle(rem)
        rem_5b[lang] = rem

    rows_5b_aud: list[dict] = []
    cursors = {lang: 0 for lang in POOL5B_AUDIO_LANGS}
    while len(rows_5b_aud) < 160:
        progressed = False
        for lang in POOL5B_AUDIO_LANGS:
            if len(rows_5b_aud) >= 160:
                break
            bucket = rem_5b[lang]
            while cursors[lang] < len(bucket):
                cand = bucket[cursors[lang]]
                cursors[lang] += 1
                if _is_video_used(cand = cand, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids):
                    continue
                _mark_video_used(cand = cand, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids)
                sid = f"t84-5b-aud-{lang}-{len(rows_5b_aud):03d}"
                item = _extract_5b_audio_record(cand = cand, sid = sid, out_dir = p5b_aud_dir)
                if item is None:
                    continue
                item["needs_asr_punct"] = _needs_asr_punct(lang = cand["lang"], transcript = cand["transcript"], task_group = "5B")
                rows_5b_aud.append(item)
                progressed = True
                break
        if not progressed:
            break
    if len(rows_5b_aud) < 160:
        raise RuntimeError(f"Pool 5B 纯音频长视频不足：{len(rows_5b_aud)} < 160")

    # 5. Pool 5 备用候选：5A (>=32: 20 audio + 18 CJK av) 与 5B (>=32: 16 audio + 16 zh/ko av)
    reserve_rows: list[dict] = []

    res_5a_aud_raw = prepare_pools._select_and_extract_v2b(
        buckets = v2b_5a_clean,
        langs = langs10,
        count = 20,
        out_dir = p5a_aud_dir,
        prefix = "t84-5a-resaud",
        shard_dir = shard_dir,
        rng = rng,
        used_v2b_ids = used_v2b_ids,
        min_dur = 6.0,
        max_dur = 30.0,
    )
    for j, item in enumerate(res_5a_aud_raw):
        reserve_rows.append({
            **item,
            "pool": 5,
            "task_group": "5A",
            "media_type": "audio",
            "modality": "audio",
            "thinking": True,
            "origin_shift_s": 0.0,
            "split_mode": "pause_clause" if j % 2 == 0 else "arbitrary_word",
            "question_style": "short_makesense" if j % 5 == 4 else "verbatim_explicit",
            "source_transcript": item["transcript"],
            "is_reserve": True,
        })

    reserve_5a_av = _pick_videos_for_spec(
        candidates_by_lang = cjk_5a_cands,
        quotas = [("zh", 6), ("ja", 6), ("ko", 6)],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = lambda c: _materialize_av_record(
            cand = c,
            sid = next_5a_sid(lang = c["lang"], prefix = "t84-5a-resav"),
            pool = 5,
            task_group = "5A",
            thinking = True,
            out_dir = p5a_av_dir,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
            extra = {"is_reserve": True},
        ),
        workers = workers,
        allow_shortfall = True,
    )
    for j, item in enumerate(reserve_5a_av):
        item["split_mode"] = "arbitrary_word" if j % 2 == 0 else "pause_clause"
        item["question_style"] = "short_makesense" if j % 5 == 4 else "verbatim_explicit"
    reserve_rows.extend(reserve_5a_av)

    # 5B av 备用（16 条，严格 zh/ko）
    reserve_5b_av = _pick_videos_for_spec(
        candidates_by_lang = cands_5b,
        quotas = [("zh", 8), ("ko", 8)],
        used_video_keys = used_video_keys,
        used_clip_ids = used_clip_ids,
        rng = rng,
        materialize_fn = lambda c: _materialize_av_record(
            cand = c,
            sid = next_5b_av_sid(lang = c["lang"], prefix = "t84-5b-resav"),
            pool = 5,
            task_group = "5B",
            thinking = True,
            out_dir = p5b_av_dir,
            model_dir = model_dir,
            tmp_dir = tmp_dir,
            extra = {"is_reserve": True, "needs_asr_punct": False},
        ),
        workers = workers,
        allow_shortfall = True,
    )
    if len(reserve_5b_av) < 16:
        for fallback_lang in ("zh", "ko"):
            if len(reserve_5b_av) >= 16:
                break
            reserve_5b_av.extend(_pick_videos_for_spec(
                candidates_by_lang = cands_5b,
                quotas = [(fallback_lang, 16 - len(reserve_5b_av))],
                used_video_keys = used_video_keys,
                used_clip_ids = used_clip_ids,
                rng = rng,
                materialize_fn = lambda c: _materialize_av_record(
                    cand = c,
                    sid = next_5b_av_sid(lang = c["lang"], prefix = "t84-5b-resav"),
                    pool = 5,
                    task_group = "5B",
                    thinking = True,
                    out_dir = p5b_av_dir,
                    model_dir = model_dir,
                    tmp_dir = tmp_dir,
                    extra = {"is_reserve": True, "needs_asr_punct": False},
                ),
                workers = workers,
                allow_shortfall = True,
            ))
    reserve_rows.extend(reserve_5b_av)

    # 5B 纯音频备用（16 条，优先从剩余长视频按 POOL5B_AUDIO_LANGS 轮转抽取，跳过已耗尽语种）
    res_5b_aud: list[dict] = []
    while len(res_5b_aud) < 16:
        progressed = False
        for lang in POOL5B_AUDIO_LANGS:
            if len(res_5b_aud) >= 16:
                break
            bucket = rem_5b[lang]
            while cursors[lang] < len(bucket):
                cand = bucket[cursors[lang]]
                cursors[lang] += 1
                if _is_video_used(cand = cand, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids):
                    continue
                _mark_video_used(cand = cand, used_video_keys = used_video_keys, used_clip_ids = used_clip_ids)
                sid = f"t84-5b-resaud-{lang}-{len(res_5b_aud):03d}"
                item = _extract_5b_audio_record(cand = cand, sid = sid, out_dir = p5b_aud_dir)
                if item is None:
                    continue
                item["is_reserve"] = True
                item["needs_asr_punct"] = _needs_asr_punct(lang = cand["lang"], transcript = cand["transcript"], task_group = "5B")
                res_5b_aud.append(item)
                progressed = True
                break
        if not progressed:
            break
    reserve_rows.extend(res_5b_aud)

    return rows_5a_aud + rows_5a_av + rows_5b_aud + rows_5b_av, reserve_rows


def verify_t84_raw_invariants(
    eval_rows: list[dict],
    train_rows: list[dict],
    exclusions: dict | None = None,
) -> dict:
    """校验 180 验证集、3,200 训练池的零重合与语种/类别配比不变量。"""
    if len(eval_rows) != 180:
        raise AssertionError(f"eval_av_180 应为 180 条，实际 {len(eval_rows)}")
    if len(train_rows) != 3200:
        raise AssertionError(f"train_rows 应为 3200 条，实际 {len(train_rows)}")

    eval_vkeys = {video_key_of(row = r) for r in eval_rows if video_key_of(row = r) is not None}
    train_vkeys = {video_key_of(row = r) for r in train_rows if video_key_of(row = r) is not None}
    overlap_vkeys = eval_vkeys & train_vkeys
    if overlap_vkeys:
        raise AssertionError(f"eval_av_180 与训练池存在 video_key 重合：{sorted(overlap_vkeys)[:5]}")

    eval_cids = {str(r["clip_id"]) for r in eval_rows if r.get("clip_id")}
    train_cids = {str(r["clip_id"]) for r in train_rows if r.get("clip_id")}
    overlap_cids = eval_cids & train_cids
    if overlap_cids:
        raise AssertionError(f"eval_av_180 与训练池存在 clip_id 重合：{sorted(overlap_cids)[:5]}")

    if exclusions is not None:
        for r in eval_rows + train_rows:
            cid = r.get("clip_id")
            if cid and str(cid) in exclusions.get("clip_ids", set()):
                raise AssertionError(f"命中历史排除 clip_id：{cid}")
            v2b = r.get("v2b_sample_id")
            if v2b and str(v2b) in exclusions.get("v2b_ids", set()):
                raise AssertionError(f"命中历史排除 v2b_sample_id：{v2b}")

    # Pool 4 与 Pool 5 av 100% 仅含 zh, ja, ko
    for r in train_rows:
        pool = int(r["pool"])
        if pool == 4 and r.get("lang") not in CJK_LANGS:
            raise AssertionError(f"Pool 4 混入非 CJK 语种：{r['sample_id']} ({r.get('lang')})")
        if pool == 5 and r.get("media_type") == "av" and r.get("lang") not in CJK_LANGS:
            raise AssertionError(f"Pool 5 av 混入非 CJK 语种：{r['sample_id']} ({r.get('lang')})")

    return {
        "eval_total": len(eval_rows),
        "train_total": len(train_rows),
        "eval_vkeys": len(eval_vkeys),
        "train_vkeys": len(train_vkeys),
        "overlap": 0,
    }


def _register_used_rows(
    rows: list[dict],
    used_replay_ids: set[str],
    used_v2b_ids: set[str],
    used_video_keys: set[tuple[str, str]],
    used_clip_ids: set[str],
    used_stem_keys: set[tuple[str, str, str, str]],
) -> None:
    """将已缓存池中的样本标识登记到全局去重集合，保证后续分池绝对零重合。"""
    for row in rows:
        if row.get("source_sample_id"):
            used_replay_ids.add(str(row["source_sample_id"]))
        for key in ("v2b_sample_id", "utt_id"):
            if row.get(key):
                used_v2b_ids.add(str(row[key]))
        if row.get("topic_id") and row.get("question_type") and row.get("difficulty"):
            used_stem_keys.add((
                str(row.get("lang") or ""),
                str(row["topic_id"]),
                str(row["question_type"]),
                str(row["difficulty"]),
            ))
        if row.get("clip_id"):
            _mark_video_used(
                cand = {
                    "clip_id": row["clip_id"],
                    "source_dir": row.get("source_dir") or row.get("source") or "",
                    "source": row.get("source") or row.get("source_dir") or "",
                },
                used_video_keys = used_video_keys,
                used_clip_ids = used_clip_ids,
            )


def _cmd_prepare_raw(args: argparse.Namespace) -> dict:
    """阶段 A：纯 CPU + HF Parquet 缓存，生成 eval_av_180_raw.jsonl 与 pools_3200_raw.jsonl（支持分池断点缓存）。"""
    out_root = Path(args.out_root)
    raw_dir = out_root / "raw"
    media_dir = out_root / "media"
    tmp_dir = out_root / "tmp"
    parquet_cache = out_root / "parquet_cache"
    raw_dir.mkdir(parents = True, exist_ok = True)
    media_dir.mkdir(parents = True, exist_ok = True)

    eval_raw_path = raw_dir / "eval_av_180_raw.jsonl"
    eval_res_path = raw_dir / "eval_av_180_reserve.jsonl"
    train_raw_path = raw_dir / "pools_3200_raw.jsonl"
    train_res_path = raw_dir / "pools_3200_reserve.jsonl"
    summary_path = raw_dir / "raw_summary.json"
    if (
        not args.overwrite
        and eval_raw_path.exists()
        and eval_res_path.exists()
        and train_raw_path.exists()
        and train_res_path.exists()
        and summary_path.exists()
        and _eval_reserve_complete(reserve_rows = read_jsonl(path = eval_res_path))
    ):
        print(f"跳过 prepare-raw（已存在 {eval_raw_path} 与 {train_raw_path}）。", flush = True)
        return json.loads(s = summary_path.read_text(encoding = "utf-8"))

    exclusions = load_t84_exclusions(
        t72_path = args.t72_makesense,
        t81_110_path = args.t81_110,
        t81_55_path = args.t81_55,
        t82_pools_path = args.t82_pools,
        t86_pools_path = args.t86_pools,
        t86_400_pools_path = args.t86_400_pools,
    )
    used_replay_ids: set[str] = set(exclusions["replay_ids"])
    used_v2b_ids: set[str] = set(exclusions["v2b_ids"])
    used_video_keys: set[tuple[str, str]] = set(exclusions["video_keys"])
    used_clip_ids: set[str] = set(exclusions["clip_ids"])
    used_stem_keys: set[tuple[str, str, str, str]] = set(exclusions["stem_keys"])

    video_rows_cache: list[dict] | None = None
    v2b_18_cache: dict[str, list[dict]] | None = None

    def get_video_rows() -> list[dict]:
        nonlocal video_rows_cache
        if video_rows_cache is None:
            print("扫描 #75 视频清单...", flush = True)
            video_rows_cache = _collect_all_video_rows(video_base = args.video_base)
        return video_rows_cache

    def get_v2b_18() -> dict[str, list[dict]]:
        nonlocal v2b_18_cache
        if v2b_18_cache is None:
            print("扫描 v2b 真人语音清单...", flush = True)
            v2b_18_cache = prepare_pools._collect_v2b_buckets(
                manifest_path = args.v2b_manifest,
                langs = set(selfplay.TARGET_LANGS_18),
                min_dur = 1.5,
                max_dur = 30.0,
                exclusions = exclusions,
            )
        return v2b_18_cache

    def register(rows: list[dict]) -> None:
        _register_used_rows(
            rows = rows,
            used_replay_ids = used_replay_ids,
            used_v2b_ids = used_v2b_ids,
            used_video_keys = used_video_keys,
            used_clip_ids = used_clip_ids,
            used_stem_keys = used_stem_keys,
        )

    # [0/5] eval_av_180（支持复用已有 180 题主验证集并自动增补缺少的 5A/5B 备用）
    if not args.overwrite and eval_raw_path.exists():
        eval_rows = read_jsonl(path = eval_raw_path)
        if len(eval_rows) == 180:
            eval_reserve = read_jsonl(path = eval_res_path) if eval_res_path.exists() else []
            register(rows = eval_rows + eval_reserve)
            if not _eval_reserve_complete(reserve_rows = eval_reserve):
                print("[0/5] 复用已抽好的 eval_av_180_raw.jsonl，并增补缺少的 4/5A/5B 备用池...", flush = True)
                eval_reserve = _top_up_eval_reserve(
                    existing_reserve = eval_reserve,
                    video_rows = get_video_rows(),
                    video_base = args.video_base,
                    media_dir = media_dir,
                    model_dir = args.model_dir,
                    tmp_dir = tmp_dir,
                    rng = random.Random(x = args.seed + 50),
                    used_video_keys = used_video_keys,
                    used_clip_ids = used_clip_ids,
                    workers = args.workers,
                )
                write_jsonl(path = eval_res_path, rows = eval_reserve)
            else:
                print(f"[0/5] 复用缓存：{eval_raw_path}（{len(eval_rows)} 主 + {len(eval_reserve)} 备用）", flush = True)
        else:
            eval_rows = []
            eval_reserve = []
    else:
        eval_rows = []
        eval_reserve = []

    if len(eval_rows) != 180:
        print("[0/5] 扫描 #75 视频池并最先隔离 180 题多语种 av 验证集...", flush = True)
        eval_rows, eval_reserve = _prepare_eval_av_180(
            video_rows = get_video_rows(),
            video_base = args.video_base,
            media_dir = media_dir,
            model_dir = args.model_dir,
            tmp_dir = tmp_dir,
            rng = random.Random(x = args.seed),
            used_video_keys = used_video_keys,
            used_clip_ids = used_clip_ids,
            workers = args.workers,
        )
        write_jsonl(path = eval_raw_path, rows = eval_rows)
        write_jsonl(path = eval_res_path, rows = eval_reserve)

    # [1/5]..[5/5] 分池缓存读取或执行
    pool_results: dict[int, tuple[list[dict], list[dict]]] = {}
    pool_labels = {
        1: "Pool 1（640 题文本与 STEM）",
        2: "Pool 2（640 题纯语音）",
        3: "Pool 3（480 题：336 裸图 + 144 消音视频）",
        4: "Pool 4（640 题：严格 CJK 音画联合问答）",
        5: "Pool 5（800 题：480 5A + 320 5B）",
    }
    for pool_id in (1, 2, 3, 4, 5):
        p_raw_path = raw_dir / f"pool_{pool_id}_raw.jsonl"
        p_res_path = raw_dir / f"pool_{pool_id}_reserve.jsonl"
        if not args.overwrite and p_raw_path.exists() and p_res_path.exists():
            p_rows = read_jsonl(path = p_raw_path)
            p_res = read_jsonl(path = p_res_path)
            register(rows = p_rows + p_res)
            pool_results[pool_id] = (p_rows, p_res)
            print(f"[{pool_id}/5] 复用缓存：{p_raw_path}（{len(p_rows)} 主 + {len(p_res)} 备用）", flush = True)
            continue

        print(f"[{pool_id}/5] 准备 {pool_labels[pool_id]}...", flush = True)
        pool_rng = random.Random(x = args.seed + pool_id * 100)
        if pool_id == 1:
            p_rows, p_res = _prepare_train_pool_1(
                replay_dir = args.replay_dir,
                rng = pool_rng,
                used_replay_ids = used_replay_ids,
                used_stem_keys = used_stem_keys,
            )
        elif pool_id == 2:
            p_rows, p_res = _prepare_train_pool_2(
                replay_dir = args.replay_dir,
                v2b_18 = get_v2b_18(),
                shard_dir = args.v2b_shard_dir,
                media_dir = media_dir,
                rng = pool_rng,
                used_replay_ids = used_replay_ids,
                used_v2b_ids = used_v2b_ids,
                used_stem_keys = used_stem_keys,
            )
        elif pool_id == 3:
            p_rows, p_res = _prepare_train_pool_3(
                video_rows = get_video_rows(),
                media_dir = media_dir,
                parquet_cache_dir = parquet_cache,
                openimages_tar = args.openimages_tar,
                crossmodal_tgz = args.crossmodal_tgz,
                rng = pool_rng,
                used_video_keys = used_video_keys,
                used_clip_ids = used_clip_ids,
                skip_hf_images = bool(args.skip_hf_images),
            )
        elif pool_id == 4:
            p_rows, p_res = _prepare_train_pool_4(
                video_rows = get_video_rows(),
                media_dir = media_dir,
                model_dir = args.model_dir,
                tmp_dir = tmp_dir,
                rng = pool_rng,
                used_video_keys = used_video_keys,
                used_clip_ids = used_clip_ids,
                workers = args.workers,
            )
        else:
            v2b_18 = get_v2b_18()
            v2b_10 = {
                lang: [r for r in v2b_18.get(lang, []) if 6.0 <= float(r["duration_s"]) <= 30.0]
                for lang in selfplay.ALIGNER_LANGS_10
            }
            p_rows, p_res = _prepare_train_pool_5(
                v2b_10 = v2b_10,
                video_rows = get_video_rows(),
                video_base = args.video_base,
                shard_dir = args.v2b_shard_dir,
                media_dir = media_dir,
                model_dir = args.model_dir,
                tmp_dir = tmp_dir,
                rng = pool_rng,
                used_v2b_ids = used_v2b_ids,
                used_video_keys = used_video_keys,
                used_clip_ids = used_clip_ids,
                workers = args.workers,
            )
        write_jsonl(path = p_raw_path, rows = p_rows)
        write_jsonl(path = p_res_path, rows = p_res)
        pool_results[pool_id] = (p_rows, p_res)

    p1_rows, p1_res = pool_results[1]
    p2_rows, p2_res = pool_results[2]
    p3_rows, p3_res = pool_results[3]
    p4_rows, p4_res = pool_results[4]
    p5_rows, p5_res = pool_results[5]

    train_rows = p1_rows + p2_rows + p3_rows + p4_rows + p5_rows
    train_reserve = p1_res + p2_res + p3_res + p4_res + p5_res
    inv = verify_t84_raw_invariants(
        eval_rows = eval_rows,
        train_rows = train_rows,
        exclusions = exclusions,
    )
    write_jsonl(path = train_raw_path, rows = train_rows)
    write_jsonl(path = train_res_path, rows = train_reserve)

    summary = {
        "seed": args.seed,
        "invariants": inv,
        "eval_by_slice": dict(Counter(r["eval_slice"] for r in eval_rows)),
        "eval_by_group": dict(Counter(r["task_group"] for r in eval_rows)),
        "eval_reserve_by_slice_group": {
            f"{k[0]}|{k[1]}": v
            for k, v in sorted(Counter((r["eval_slice"], str(r["task_group"])) for r in eval_reserve).items())
        },
        "train_by_pool": dict(Counter(r["pool"] for r in train_rows)),
        "train_reserve_by_bucket": {
            str(k): v
            for k, v in sorted(Counter(bucket_key_of(item = r) for r in train_reserve).items(), key = lambda kv: str(kv[0]))
        },
        "train_p4_langs": dict(Counter(r["lang"] for r in p4_rows)),
        "train_p5_groups": {
            f"{k[0]}|{k[1]}": v
            for k, v in sorted(Counter((r["task_group"], r["media_type"]) for r in p5_rows).items())
        },
        "needs_asr_punct": sum(1 for r in eval_rows + train_rows if r.get("needs_asr_punct")),
    }
    mm_media.write_json(path = summary_path, data = summary)
    print(json.dumps(obj = summary, ensure_ascii = False, indent = 2), flush = True)
    return summary


# ---------------------------------------------------------------- 阶段 B：build-manifests


def _chunk_long_audio_for_asr(row: dict, max_chunk_s: float = 180.0) -> list[dict]:
    """将 >240s 长音频拆成不超过 max_chunk_s 的子窗供 Qwen3-ASR-1.7B 安全转写。"""
    dur = float(row.get("duration_s") or 0.0)
    if dur <= 240.0:
        return [{
            "sample_id": row["sample_id"],
            "parent_sample_id": row["sample_id"],
            "sub_index": 0,
            "lang": row["lang"],
            "audio_path": row["audio_path"],
            "duration_s": dur,
        }]
    chunks: list[dict] = []
    offset = 0.0
    sub_idx = 0
    while offset < dur - 0.5:
        seg_dur = min(max_chunk_s, dur - offset)
        chunks.append({
            "sample_id": f"{row['sample_id']}__asr{sub_idx:02d}",
            "parent_sample_id": row["sample_id"],
            "sub_index": sub_idx,
            "lang": row["lang"],
            "audio_path": row["audio_path"],
            "offset_s": round(number = offset, ndigits = 3),
            "duration_s": round(number = seg_dur, ndigits = 3),
        })
        offset += seg_dur
        sub_idx += 1
    return chunks


def _build_t84_align_jobs(rows: list[dict], out_dir: Path) -> list[dict]:
    """为 Pool 4（Aligner 10 语种）与全部 Pool 5 构造打轴任务；>300s 无分段元数据长音频在静音点二分。"""
    from pipeline.asr import audio_io, qwen3_aligner

    jobs: list[dict] = []
    for row in rows:
        pool = int(row["pool"])
        lang = str(row["lang"])
        if pool == 4 and lang not in selfplay.ALIGNER_LANGS_10:
            continue
        if pool not in (4, 5):
            continue
        tx = str(row.get("source_transcript") or row.get("transcript") or "").strip()
        if not tx:
            continue
        dur = float(row.get("duration_s") or 0.0)
        tc = row.get("timecoded_segments")
        if tc and (dur > 290.0 or (len(tc) > 0 and dur > 180.0)):
            chunks = causal_timestamps.chunk_timecoded_segments(
                entries = tc,
                total_duration_s = dur,
                max_chunk_s = 160.0,
                max_est_tokens = 6800,
            )
            for ch in chunks:
                jobs.append({
                    "sample_id": f"{row['sample_id']}__sub{ch['sub_index']:02d}",
                    "parent_sample_id": row["sample_id"],
                    "sub_index": ch["sub_index"],
                    "lang": lang,
                    "audio_path": row["audio_path"],
                    "offset_s": ch["offset_s"],
                    "duration_s": ch["duration_s"],
                    "add_offset": True,
                    "text": ch["text"],
                })
        elif dur > 290.0:
            # 无 timecoded_segments 的 >290s 音频：在句末标点与静音处预拆 <=240s 子窗
            wav = audio_io.load_audio(path = Path(row["audio_path"]))
            pending_segs = [(0, len(wav), 0.0, tx)]
            final_segs: list[tuple[float, float, str]] = []
            while pending_segs:
                s_idx, e_idx, base_s, sub_tx = pending_segs.pop(0)
                sub_dur = (e_idx - s_idx) / float(audio_io.SAMPLE_RATE)
                split = qwen3_aligner.split_text_at_sentence_midpoint(text = sub_tx) if sub_dur > 240.0 else None
                if sub_dur <= 240.0 or split is None:
                    final_segs.append((round(number = base_s, ndigits = 3), round(number = sub_dur, ndigits = 3), sub_tx))
                    continue
                left_tx, right_tx = split
                frac = len(left_tx) / max(len(left_tx) + len(right_tx), 1)
                cut_rel = qwen3_aligner.find_quiet_split_sample(wav = wav[s_idx:e_idx], approx_frac = frac)
                cut_abs = s_idx + cut_rel
                pending_segs.insert(0, (cut_abs, e_idx, base_s + cut_rel / float(audio_io.SAMPLE_RATE), right_tx))
                pending_segs.insert(0, (s_idx, cut_abs, base_s, left_tx))
            for sub_i, (off_s, sub_dur_s, sub_tx) in enumerate(final_segs):
                jobs.append({
                    "sample_id": f"{row['sample_id']}__sub{sub_i:02d}",
                    "parent_sample_id": row["sample_id"],
                    "sub_index": sub_i,
                    "lang": lang,
                    "audio_path": row["audio_path"],
                    "offset_s": off_s,
                    "duration_s": sub_dur_s,
                    "add_offset": True,
                    "text": sub_tx,
                })
        else:
            jobs.append({
                "sample_id": row["sample_id"],
                "parent_sample_id": row["sample_id"],
                "sub_index": 0,
                "lang": lang,
                "audio_path": row["audio_path"],
                "duration_s": dur,
                "text": tx,
            })
    out_dir.mkdir(parents = True, exist_ok = True)
    return jobs


def _build_t84_question_jobs(
    rows: list[dict],
    aligned_by_id: dict[str, dict],
) -> tuple[list[dict], list[dict]]:
    """构造 Pool 1–4 的直接样本与待造题请求；Pool 3 显式指定目标语言、Pool 4 附词级时间戳。"""
    direct_items: list[dict] = []
    gen_jobs: list[dict] = []
    for row in rows:
        pool_id = int(row["pool"])
        sid = row["sample_id"]
        lang = str(row.get("lang") or "en")
        lang_desc = LANG_PROMPT_NAMES.get(lang, lang)
        if pool_id == 1:
            if row["source_kind"] == "replay":
                q = row["user_text"]
                direct_items.append({
                    **row,
                    "question": q,
                    "modality": "text",
                    "student_content": [{"type": "text", "text": q}],
                    "teacher_content": [{"type": "text", "text": q}],
                    "system": row.get("system_text"),
                    "teacher_system": row.get("system_text"),
                })
            else:
                gen_jobs.append({
                    "row": row,
                    "mode": "text",
                    "content": [{"type": "text", "text": row["meta_prompt"]}],
                })
        elif pool_id == 2:
            if row["source_kind"] == "tts_free_chat":
                direct_items.append({**row, "question": row["user_text"], "needs_tts": True})
            elif row["source_kind"] == "tts_stem_oral":
                gen_jobs.append({
                    "row": row,
                    "mode": "text",
                    "content": [{"type": "text", "text": row["meta_prompt"]}],
                    "needs_tts": True,
                })
            else:
                prompt = generate_questions.AUDIO_TRANSCRIPT_META_PROMPT.format(
                    lang = lang_desc,
                    transcript = row["transcript"],
                )
                gen_jobs.append({
                    "row": row,
                    "mode": "text",
                    "content": [{"type": "text", "text": prompt}],
                })
        elif pool_id == 3:
            lang_hint = f"\n请务必使用 {lang_desc}（语言代码 {lang}）直接写出这个问题。"
            if row["media_type"] == "image":
                meta_prompt = generate_questions.IMAGE_META_PROMPTS[row["image_domain"]] + lang_hint
                img_part = {"type": "image", "path": row["image_path"], "tokens": int(row.get("tokens") or 1024)}
                gen_jobs.append({
                    "row": row,
                    "mode": "mm",
                    "content": [img_part, {"type": "text", "text": meta_prompt}],
                })
            else:
                meta_prompt = generate_questions.VIDEO_SILENT_META_PROMPT + lang_hint
                gen_jobs.append({
                    "row": row,
                    "mode": "mm",
                    "content": [
                        {"type": "video", "frames": row["video_frames"], "meta": row["video_meta"]},
                        {"type": "text", "text": meta_prompt},
                    ],
                })
        elif pool_id == 4:
            align = aligned_by_id.get(sid)
            if align and align.get("tokens"):
                tokens = align["tokens"]
            else:
                tx = str(row.get("source_transcript") or row.get("transcript") or "").strip()
                tokens = [{"word": tx, "start": 0.0, "end": float(row.get("duration_s") or 1.0)}]
            ts_json = makesense_ts.timestamps_json(tokens = tokens)
            prompt = (
                generate_questions.AV_JOINT_META_PROMPT.format(timestamps_json = ts_json)
                + f"\n请用 {lang_desc}（语言代码 {lang}）直接提出问题。"
            )
            gen_jobs.append({
                "row": {**row, "tokens": tokens, "timestamps_json": ts_json},
                "mode": "mm",
                "content": [
                    {"type": "video", "frames": row["video_frames"], "meta": row["video_meta"]},
                    {"type": "text", "text": prompt},
                ],
            })
    return direct_items, gen_jobs


def _run_question_generation_jobs(
    gen_jobs: list[dict],
    model_dir: Path,
    export_dir: Path,
    job_dir: Path,
    docker_home: Path,
    max_resamples: int = 4,
) -> tuple[dict[str, dict], list[dict]]:
    """使用原始 Qwen3.5-2B 非思考模型卡参数批量造题与过滤去重。"""
    if not gen_jobs:
        return {}, []
    prompter = mm_local.Prompter(model_dir = model_dir)
    stop_ids = stop_ids_of(tokenizer = prompter.tokenizer)
    prepared_export = mm_vllm.prepare_export(
        model_dir = model_dir,
        export_dir = export_dir,
        language_model = None,
        projector = None,
        log = print,
    )
    accepted_by_sid: dict[str, dict] = {}
    rejected_rows: list[dict] = []
    seen_by_topic: dict[str, list[str]] = {}
    try:
        for mode in ("text", "mm"):
            mode_jobs = [job for job in gen_jobs if job["mode"] == mode]
            if not mode_jobs:
                continue
            pending = list(mode_jobs)
            mounts = generate_questions._collect_mounts(jobs = mode_jobs)
            for attempt in range(max_resamples + 1):
                if not pending:
                    break
                requests = []
                max_prompt = 0
                for idx, job in enumerate(pending):
                    prompt_text = prompter.render(content = job["content"], thinking = False)
                    ids = prompter.ids(text = prompt_text)
                    expanded_len = prompter.expected_len(ids = ids, content = job["content"])
                    max_prompt = max(max_prompt, expanded_len + 64)
                    requests.append({
                        "index": idx,
                        "sample_id": job["row"]["sample_id"],
                        "seed": mm_local.request_seed(rid = f"{job['row']['sample_id']}@q@{attempt}"),
                        "prompt_token_ids": ids,
                        **(
                            {"images": [part["path"] for part in job["content"] if part["type"] == "image"]}
                            if any(part["type"] == "image" for part in job["content"])
                            else {}
                        ),
                        **(
                            next(
                                {"video": {"frames": part["frames"], "meta": mm_media.vllm_video_metadata(meta = part["meta"])}}
                                for part in job["content"]
                                if part["type"] == "video"
                            )
                            if any(part["type"] == "video" for part in job["content"])
                            else {}
                        ),
                    })
                settings = generate_questions.build_vllm_settings(mode = mode, stop_ids = stop_ids, max_prompt = max_prompt)
                results, _ = mm_vllm.run_mm_job(
                    model_path = prepared_export,
                    requests = requests,
                    settings = settings,
                    job_dir = job_dir / f"qgen-{mode}-{attempt}",
                    home = docker_home,
                    mounts = mounts,
                    kind = f"t84-qgen-{mode}-{attempt}",
                    label = "ref",
                    log = print,
                )
                next_pending = []
                for idx, job in enumerate(pending):
                    row = job["row"]
                    sid = row["sample_id"]
                    raw_text = prompter.tokenizer.decode(
                        token_ids = results[idx].get("token_ids") or [],
                        skip_special_tokens = True,
                    ).strip()
                    reason = generate_questions.validate_generated_question(pool_id = int(row["pool"]), row = row, text = raw_text)
                    if reason is None:
                        topic_key = str(row.get("topic_id") or f"pool_{row['pool']}_{row.get('lang')}")
                        for prev in seen_by_topic.get(topic_key, []):
                            if stem_meta.char_ngram_jaccard(text_a = raw_text, text_b = prev, n = 5) > 0.7:
                                reason = "near_duplicate_5gram"
                                break
                    if reason is None:
                        topic_key = str(row.get("topic_id") or f"pool_{row['pool']}_{row.get('lang')}")
                        seen_by_topic.setdefault(topic_key, []).append(raw_text)
                        item = generate_questions._finalize_generated_item(job = job, text = raw_text)
                        # 为 Pool 4 av 补齐顶层 tokens 方便 rollout.expected_prompt_len 估算
                        if int(row["pool"]) == 4 and row.get("av_tokens") is not None:
                            item["student_content"][0]["tokens"] = int(row["av_tokens"])
                        accepted_by_sid[sid] = item
                    else:
                        rejected_rows.append({"sample_id": sid, "pool": row["pool"], "attempt": attempt, "reason": reason, "text": raw_text})
                        if attempt < max_resamples:
                            next_pending.append(job)
                pending = next_pending
    finally:
        if Path(prepared_export).exists():
            mm_vllm.remove_export(export_dir = prepared_export, log = print)
    return accepted_by_sid, rejected_rows


def _generate_cascade_references(
    eval_p4_items: list[dict],
    model_dir: Path,
    export_dir: Path,
    job_dir: Path,
    docker_home: Path,
) -> dict[str, dict[str, str]]:
    """使用原始 Qwen3.5-2B 读「视频帧 + 转写」为 eval_av_180 第 4 类生成双模式级联参照回答。"""
    if not eval_p4_items:
        return {}
    prompter = mm_local.Prompter(model_dir = model_dir)
    stop_ids = stop_ids_of(tokenizer = prompter.tokenizer)
    prepared_export = mm_vllm.prepare_export(
        model_dir = model_dir,
        export_dir = export_dir,
        language_model = None,
        projector = None,
        log = print,
    )
    refs_by_sid: dict[str, dict[str, str]] = defaultdict(dict)
    try:
        for mode in ("nothink", "think"):
            thinking = mode == "think"
            preset = selfplay.ANSWER_SAMPLING["mm_think" if thinking else "mm_nothink"]
            requests = []
            max_prompt = 0
            for idx, item in enumerate(eval_p4_items):
                content = item["teacher_content"]
                prompt_text = prompter.render(content = content, thinking = thinking, system = item.get("teacher_system"))
                ids = prompter.ids(text = prompt_text)
                max_prompt = max(max_prompt, prompter.expected_len(ids = ids, content = content) + 64)
                video = next(part for part in content if part["type"] == "video")
                requests.append({
                    "index": idx,
                    "sample_id": item["sample_id"],
                    "seed": mm_local.request_seed(rid = f"{item['sample_id']}@cascade@{mode}"),
                    "prompt_token_ids": ids,
                    "video": {"frames": video["frames"], "meta": mm_media.vllm_video_metadata(meta = video["meta"])},
                })
            settings = {
                "max_tokens": preset["max_tokens"],
                "stop_token_ids": stop_ids,
                "gpu_memory_utilization": 0.8,
                "max_model_len": min(262144, max_prompt + preset["max_tokens"] + 32),
                "max_num_seqs": 128,
                "max_num_batched_tokens": 16384,
                "inflight_factor": 1.25,
                "max_inflight": 16,
                "seed": selfplay.SEED,
                "log_every": 30.0,
                "limit_mm_per_prompt": {"image": 0, "video": 1, "audio": 0, "av": 0},
                "mm_processor_kwargs": {"cap_pixels_per_frame": True},
                "skip_mm_profiling": False,
                "return_prompt_ids": False,
                "loop_check_every": selfplay.LOOP_CHECK_EVERY,
                "loop_near_wait": selfplay.LOOP_NEAR_WAIT,
                "temperature": preset["temperature"],
                "top_p": preset["top_p"],
                "top_k": preset["top_k"],
                "min_p": preset["min_p"],
                "presence_penalty": preset["presence_penalty"],
                "repetition_penalty": preset["repetition_penalty"],
            }
            mounts = sorted({Path(item["video_frames"]).resolve().parent for item in eval_p4_items})
            results, _ = mm_vllm.run_mm_job(
                model_path = prepared_export,
                requests = requests,
                settings = settings,
                job_dir = job_dir / f"cascade-{mode}",
                home = docker_home,
                mounts = mounts,
                kind = f"t84-cascade-{mode}",
                label = "ref",
                log = print,
            )
            for idx, item in enumerate(eval_p4_items):
                raw_text = prompter.tokenizer.decode(
                    token_ids = results[idx].get("token_ids") or [],
                    skip_special_tokens = True,
                ).strip()
                if thinking and "</think>" in raw_text:
                    answer_text = raw_text.split("</think>")[-1].strip()
                else:
                    answer_text = raw_text
                refs_by_sid[item["sample_id"]][mode] = answer_text
    finally:
        if Path(prepared_export).exists():
            mm_vllm.remove_export(export_dir = prepared_export, log = print)
    return dict(refs_by_sid)


def build_pool5_item(
    row: dict,
    aligned: dict,
    seed: int = 1234,
) -> dict:
    """为单条 Pool 5 样本构造 5A（B_word）或 5B（A_clause）的 V2 教师提示与学生内容。"""
    sid = row["sample_id"]
    lang = str(row["lang"])
    tokens = aligned["tokens"]
    if not tokens:
        raise ValueError(f"{sid} 的对齐词列表为空")
    num_samples = int(row.get("num_samples") or causal_qc._audio_num_samples(row = row))
    origin_shift_s = float(row.get("origin_shift_s") or causal_timestamps.extract_origin_shift_s(video_meta = row.get("video_meta")))
    total_dur = float(row["duration_s"])
    raw_text = str(row.get("source_transcript") or aligned.get("text") or "")

    if row["task_group"] == "5A":
        split_mode = str(row.get("split_mode") or "pause_clause")
        info = causal_timestamps.build_5a_clauses_and_window(
            tokens = tokens,
            total_dur = total_dur,
            lang = lang,
            num_samples = num_samples,
            origin_shift_s = origin_shift_s,
            raw_text = raw_text,
            key = f"{seed}-{sid}",
            split_mode = split_mode,
        )
        qstyle = row.get("question_style", "verbatim_explicit")
        tmpl = (
            causal_qc.EXPLICIT_5A_TEMPLATES.get(lang, causal_qc.EXPLICIT_5A_TEMPLATES["en"])
            if qstyle == "verbatim_explicit"
            else causal_qc.SHORT_5A_TEMPLATES.get(lang, causal_qc.SHORT_5A_TEMPLATES["en"])
        )
        question = tmpl.format(tx = info["tx"], ty = info["ty"])
        # 5A 特权教师使用 B_word（0.1s 最小因果字/词单元时间轴）+ V2「你听到的内容：」
        teacher_sys, teacher_user = causal_qc.build_teacher_prompt_texts(
            row = {**row, "question": question},
            info = {**info, "table_text": info["minimal_table_text"]},
            teacher_prompt_style = "what_you_heard",
        )
        extra_fields = {
            "granularity": "B_word",
            "split_mode_used": info.get("split_mode_used", split_mode),
            "tx": info["tx"],
            "ty": info["ty"],
            "window_text": info["window_text"],
            "raw_window_text": info["raw_window_text"],
            "q": info["q"],
            "causal_table_text": info["minimal_table_text"],
        }
    else:
        info = causal_timestamps.build_5b_sentences_and_query(
            tokens = tokens,
            total_dur = total_dur,
            lang = lang,
            num_samples = num_samples,
            origin_shift_s = origin_shift_s,
            raw_text = raw_text,
            key = f"{seed}-{sid}",
        )
        span_desc = causal_qc._format_5b_span_desc(lang = lang, q_start = info["query_start"], q_end = info["query_end"])
        question = causal_qc.SUMMARY_5B_TEMPLATES.get(lang, causal_qc.SUMMARY_5B_TEMPLATES["en"]).format(span_desc = span_desc)
        # 5B 特权教师使用 A_clause（句末标点整句时间轴）+ V2「你听到的内容：」
        teacher_sys, teacher_user = causal_qc.build_teacher_prompt_texts(
            row = {**row, "question": question},
            info = info,
            teacher_prompt_style = "what_you_heard",
        )
        extra_fields = {
            "granularity": "A_clause",
            "query_start": info["query_start"],
            "query_end": info["query_end"],
            "t_a": info["t_a"],
            "t_b": info["t_b"],
            "left_cross_s": info["left_cross_s"],
            "right_cross_s": info["right_cross_s"],
            "envelope_text": info["envelope_text"],
            "causal_table_text": info["table_text"],
        }

    if row["media_type"] == "audio":
        student_content = [
            {"type": "audio", "path": row["audio_path"], "duration": total_dur},
            {"type": "text", "text": question},
        ]
        teacher_content = [{"type": "text", "text": teacher_user}]
        modality = "audio"
    else:
        av_part = {"type": "av", "path": row["av_source_path"], "prep": row["av_prep"]}
        if row.get("av_tokens") is not None:
            av_part["tokens"] = int(row["av_tokens"])
        student_content = [
            av_part,
            {"type": "text", "text": question},
        ]
        if row.get("video_frames") and row.get("video_meta"):
            teacher_content = [
                {"type": "video", "frames": row["video_frames"], "meta": row["video_meta"]},
                {"type": "text", "text": teacher_user},
            ]
        else:
            teacher_content = [{"type": "text", "text": teacher_user}]
        modality = "av"

    causal_qc._check_teacher_content_no_audio(content = teacher_content)
    return {
        **row,
        "pool": 5,
        "modality": modality,
        "thinking": True,
        "question": question,
        "system": None,
        "teacher_system": teacher_sys,
        "student_content": student_content,
        "teacher_content": teacher_content,
        "teacher_prompt_style": "what_you_heard",
        **extra_fields,
    }


def split_into_8_rounds(items_3200: list[dict], seed: int = 1234) -> list[list[dict]]:
    """将 3,200 题按完全相同的类别与语种比例分层拆入 8 小轮（每轮 400 题），并设置前 80% / 后 20% 课程退火。"""
    if len(items_3200) != 3200:
        raise ValueError(f"期望 3,200 题，实际 {len(items_3200)}")
    rng = random.Random(x = seed)

    p1 = [r for r in items_3200 if int(r["pool"]) == 1]
    p2 = [r for r in items_3200 if int(r["pool"]) == 2]
    p3 = [r for r in items_3200 if int(r["pool"]) == 3]
    p4 = [r for r in items_3200 if int(r["pool"]) == 4]
    p5a = [r for r in items_3200 if int(r["pool"]) == 5 and r.get("task_group") == "5A"]
    p5b = [r for r in items_3200 if int(r["pool"]) == 5 and r.get("task_group") == "5B"]

    expected = {1: 640, 2: 640, 3: 480, 4: 640, "5A": 480, "5B": 320}
    actual = {1: len(p1), 2: len(p2), 3: len(p3), 4: len(p4), "5A": len(p5a), "5B": len(p5b)}
    if actual != expected:
        raise ValueError(f"类别数量与目标不符：期望 {expected}，实际 {actual}")

    def distribute_stratified(rows: list[dict], key_fn) -> list[list[dict]]:
        sorted_rows = sorted(rows, key = lambda r: (str(key_fn(r)), str(r["sample_id"])))
        # 在各分组内轻度随机打乱后按 8 轮轮转分配，确保每轮各类/语种/thinking 比例一致
        groups: dict = defaultdict(list)
        for row in sorted_rows:
            groups[key_fn(row)].append(row)
        ordered: list[dict] = []
        for k in sorted(groups.keys(), key = str):
            grp = list(groups[k])
            rng.shuffle(grp)
            ordered.extend(grp)
        buckets: list[list[dict]] = [[] for _ in range(8)]
        for idx, row in enumerate(ordered):
            buckets[idx % 8].append(dict(row))
        return buckets

    b_p1 = distribute_stratified(rows = p1, key_fn = lambda r: (r.get("source_kind"), bool(r.get("thinking")), r.get("lang")))
    b_p2 = distribute_stratified(rows = p2, key_fn = lambda r: (r.get("source_kind"), bool(r.get("thinking")), r.get("lang")))
    b_p3 = distribute_stratified(rows = p3, key_fn = lambda r: (r.get("media_type"), r.get("image_domain"), bool(r.get("thinking")), r.get("lang")))
    b_p4 = distribute_stratified(rows = p4, key_fn = lambda r: (bool(r.get("thinking")), r.get("lang")))
    b_5a = distribute_stratified(rows = p5a, key_fn = lambda r: (r.get("media_type"), r.get("split_mode"), r.get("lang")))
    b_5b = distribute_stratified(rows = p5b, key_fn = lambda r: (r.get("media_type"), r.get("lang")))

    rounds: list[list[dict]] = []
    for r_idx in range(8):
        r14 = b_p1[r_idx] + b_p2[r_idx] + b_p3[r_idx] + b_p4[r_idx]
        for row in r14:
            row["seed_think_prefix"] = False

        r5a = b_5a[r_idx]
        r5b = b_5b[r_idx]
        if r_idx < 6:
            for row in r5a + r5b:
                row["seed_think_prefix"] = True
            r5 = r5a + r5b
        elif r_idx == 6:
            # round_07：前 40 道第 5 类（24 5A + 16 5B 分层）为 True，后 60 道（36 5A + 24 5B）为 False
            r5a_sorted = sorted(r5a, key = lambda r: (r.get("media_type"), r.get("split_mode"), r.get("lang"), r["sample_id"]))
            r5b_sorted = sorted(r5b, key = lambda r: (r.get("media_type"), r.get("lang"), r["sample_id"]))
            # 等步长分层抽 24 条 5A 与 16 条 5B
            idx_5a_true = {int(round(i * len(r5a_sorted) / 24.0)) for i in range(24)}
            while len(idx_5a_true) < 24:
                for cand in range(len(r5a_sorted)):
                    if cand not in idx_5a_true:
                        idx_5a_true.add(cand)
                        break
            idx_5b_true = {int(round(i * len(r5b_sorted) / 16.0)) for i in range(16)}
            while len(idx_5b_true) < 16:
                for cand in range(len(r5b_sorted)):
                    if cand not in idx_5b_true:
                        idx_5b_true.add(cand)
                        break
            seeded_part = []
            bare_part = []
            for i, row in enumerate(r5a_sorted):
                row["seed_think_prefix"] = i in idx_5a_true
                (seeded_part if row["seed_think_prefix"] else bare_part).append(row)
            for i, row in enumerate(r5b_sorted):
                row["seed_think_prefix"] = i in idx_5b_true
                (seeded_part if row["seed_think_prefix"] else bare_part).append(row)
            r5 = seeded_part + bare_part
        else:
            for row in r5a + r5b:
                row["seed_think_prefix"] = False
            r5 = r5a + r5b

        round_items = r14 + r5
        for row in round_items:
            row["round_index"] = r_idx + 1
        rounds.append(round_items)
    return rounds


EVAL_EXPECTED_BUCKETS = {
    ("in_domain_cjk", 4): 36,
    ("in_domain_cjk", "5A"): 15,
    ("in_domain_cjk", "5B"): 9,
    ("ood_en", 4): 18,
    ("ood_en", "5A"): 6,
    ("ood_en", "5B"): 6,
    ("ood_other", 4): 54,
    ("ood_other", "5A"): 24,
    ("ood_other", "5B"): 12,
}

TRAIN_EXPECTED_BUCKETS = {
    1: 640,
    2: 640,
    3: 480,
    4: 640,
    "5A": 480,
    "5B": 320,
}


def _pick_best_reserve(
    cands: list[dict],
    ref: dict | None,
    cur: list[dict],
) -> dict:
    """从同桶备选列表中挑选最匹配失败样本特征（media_type / thinking / lang / source_kind）的替补项并移除。"""
    if ref is not None:
        best_idx = max(
            range(len(cands)),
            key = lambda idx: (
                1 if cands[idx].get("media_type") == ref.get("media_type") else 0,
                1 if bool(cands[idx].get("thinking")) == bool(ref.get("thinking")) else 0,
                1 if cands[idx].get("source_kind") == ref.get("source_kind") else 0,
                1 if cands[idx].get("lang") == ref.get("lang") else 0,
                1 if cands[idx].get("split_mode") == ref.get("split_mode") else 0,
                -idx,
            ),
        )
        return cands.pop(best_idx)
    think_true = sum(1 for item in cur if item.get("thinking"))
    want_think = think_true <= (len(cur) - think_true)
    best_idx = max(
        range(len(cands)),
        key = lambda idx: (1 if bool(cands[idx].get("thinking")) == want_think else 0, -idx),
    )
    return cands.pop(best_idx)


def _substitute_failed_items(
    built_items: list[dict],
    expected_counts: dict,
    reserve_built: list[dict],
    raw_items: list[dict] | None = None,
) -> list[dict]:
    """按细分任务桶（1, 2, 3, 4, '5A', '5B' 或 eval 切片桶）精确替补失败样本，确保 5A/5B 绝不串桶。"""
    sample_key = next(iter(expected_counts.keys()), None)
    key_fn = eval_bucket_key_of if isinstance(sample_key, tuple) else bucket_key_of

    by_bucket: dict = defaultdict(list)
    for item in built_items:
        by_bucket[key_fn(item = item)].append(item)
    res_by_bucket: dict = defaultdict(list)
    for item in reserve_built:
        res_by_bucket[key_fn(item = item)].append(item)

    failed_by_bucket: dict = defaultdict(list)
    if raw_items is not None:
        built_sids = {item["sample_id"] for item in built_items}
        for row in raw_items:
            if row["sample_id"] not in built_sids:
                failed_by_bucket[key_fn(item = row)].append(row)

    out: list[dict] = []
    for bucket_key, target in sorted(expected_counts.items(), key = lambda kv: str(kv[0])):
        cur = list(by_bucket.get(bucket_key, []))
        if len(cur) > target:
            cur = cur[:target]
        elif len(cur) < target:
            need = target - len(cur)
            cands = list(res_by_bucket.get(bucket_key, []))
            if len(cands) < need:
                raise RuntimeError(f"任务桶 {bucket_key} 有效样本不足且备用不足：{len(cur)} + {len(cands)} < {target}")
            failed_refs = list(failed_by_bucket.get(bucket_key, []))
            for idx in range(need):
                ref = failed_refs[idx] if idx < len(failed_refs) else None
                rep = _pick_best_reserve(cands = cands, ref = ref, cur = cur)
                rep_copy = dict(rep)
                rep_copy.pop("is_reserve", None)
                cur.append(rep_copy)
        out.extend(cur)
    return out


def _cmd_build_manifests(args: argparse.Namespace) -> dict:
    """阶段 B：GPU 锁下离线 ASR 补标点、打轴、造题、TTS 与分层 8 小轮清单生成。"""
    out_root = Path(args.out_root)
    raw_dir = out_root / "raw"
    build_dir = out_root / "build"
    rounds_dir = out_root / "rounds"
    tmp_dir = out_root / "tmp"
    build_dir.mkdir(parents = True, exist_ok = True)
    rounds_dir.mkdir(parents = True, exist_ok = True)
    tmp_dir.mkdir(parents = True, exist_ok = True)

    eval_out_path = out_root / "eval_av_180.jsonl"
    summary_path = out_root / "manifests_summary.json"
    if not args.overwrite and eval_out_path.exists() and summary_path.exists() and all((rounds_dir / f"round_{r:02d}" / "manifest.jsonl").exists() for r in range(1, 9)):
        print(f"跳过 build-manifests（已存在 {eval_out_path} 与 8 个小轮清单）。", flush = True)
        return json.loads(s = summary_path.read_text(encoding = "utf-8"))

    eval_raw = read_jsonl(path = raw_dir / "eval_av_180_raw.jsonl")
    train_raw = read_jsonl(path = raw_dir / "pools_3200_raw.jsonl")
    eval_res_path = raw_dir / "eval_av_180_reserve.jsonl"
    train_res_path = raw_dir / "pools_3200_reserve.jsonl"
    eval_reserve = read_jsonl(path = eval_res_path) if eval_res_path.exists() else []
    train_reserve = read_jsonl(path = train_res_path) if train_res_path.exists() else []
    all_raw = eval_raw + train_raw + eval_reserve + train_reserve

    if args.dry_run:
        asr_need = [r for r in all_raw if r.get("needs_asr_punct")]
        align_jobs = _build_t84_align_jobs(rows = all_raw, out_dir = build_dir)
        p14_all_dry = [r for r in all_raw if int(r["pool"]) in (1, 2, 3, 4)]
        _, qgen_jobs = _build_t84_question_jobs(rows = p14_all_dry, aligned_by_id = {})
        tts_count = sum(
            1 for r in all_raw
            if int(r["pool"]) == 2 and r.get("source_kind") in ("tts_free_chat", "tts_stem_oral")
        )
        dry_summary = {
            "dry_run": True,
            "eval_raw": len(eval_raw),
            "eval_reserve": len(eval_reserve),
            "train_raw": len(train_raw),
            "train_reserve": len(train_reserve),
            "asr_punct_jobs": len(asr_need),
            "align_jobs": len(align_jobs),
            "qgen_jobs": len(qgen_jobs),
            "tts_jobs": tts_count,
        }
        print(json.dumps(obj = dry_summary, ensure_ascii = False, indent = 2), flush = True)
        return dry_summary

    # 1. ASR 补标点（needs_asr_punct）
    asr_out_path = build_dir / "asr_punct_done.jsonl"
    asr_rows_by_id: dict[str, str] = {}
    asr_targets = [r for r in all_raw if r.get("needs_asr_punct")]
    if asr_targets:
        if args.overwrite or not asr_out_path.exists():
            asr_jobs = []
            for r in asr_targets:
                asr_jobs.extend(_chunk_long_audio_for_asr(row = r))
            asr_in_path = build_dir / "asr_punct_jobs.jsonl"
            asr_raw_out = build_dir / "asr_punct_raw.jsonl"
            write_jsonl(path = asr_in_path, rows = asr_jobs)
            _run_with_gpu_lock(
                gpu_lock = args.gpu_lock,
                cmd = [
                    str(args.py_asr), "-m", "pipeline.asr.qwen3_asr",
                    "--input", str(asr_in_path),
                    "--output", str(asr_raw_out),
                    "--batch-size", "2",
                    "--max-batch-seconds", "360",
                    "--max-new-tokens", "2048",
                ],
                cwd = Path.cwd(),
            )
            grouped_hyps: dict[str, list[tuple[int, str]]] = defaultdict(list)
            job_meta = {j["sample_id"]: j for j in asr_jobs}
            for row in read_jsonl(path = asr_raw_out):
                jm = job_meta[row["sample_id"]]
                hyp = str(row.get("hypothesis") or "").strip()
                if hyp:
                    grouped_hyps[jm["parent_sample_id"]].append((int(jm["sub_index"]), hyp))
            done_rows = []
            for pid, parts in grouped_hyps.items():
                parts.sort(key = lambda x: x[0])
                joined = "".join(t for _, t in parts)
                done_rows.append({"sample_id": pid, "hypothesis": joined})
            write_jsonl(path = asr_out_path, rows = done_rows)
        for row in read_jsonl(path = asr_out_path):
            if str(row.get("hypothesis") or "").strip():
                asr_rows_by_id[row["sample_id"]] = str(row["hypothesis"]).strip()
        for r in all_raw:
            if r["sample_id"] in asr_rows_by_id:
                r["source_transcript"] = asr_rows_by_id[r["sample_id"]]
                r["transcript"] = asr_rows_by_id[r["sample_id"]]

    # 2. Qwen3-ForcedAligner-0.6B 批量打轴（Pool 4 Aligner 语种 + 全部 Pool 5）
    aligned_merged_path = build_dir / "aligned_merged.json"
    if args.overwrite or not aligned_merged_path.exists():
        align_jobs = _build_t84_align_jobs(rows = all_raw, out_dir = build_dir)
        align_jobs_path = build_dir / "align_jobs.jsonl"
        aligned_raw_path = build_dir / "aligned_raw.jsonl"
        write_jsonl(path = align_jobs_path, rows = align_jobs)
        if align_jobs:
            _run_with_gpu_lock(
                gpu_lock = args.gpu_lock,
                cmd = [
                    str(args.py_asr), "-m", "pipeline.asr.qwen3_aligner",
                    "--input", str(align_jobs_path),
                    "--output", str(aligned_raw_path),
                    "--batch-size", "4",
                    "--max-batch-seconds", "240",
                    "--shift-offset",
                    "--stats-json", str(build_dir / "align_stats.json"),
                ],
                cwd = Path.cwd(),
            )
            aligned_raw_rows = read_jsonl(path = aligned_raw_path)
            failed_parents = {
                str(r.get("parent_sample_id") or r["sample_id"].split("__sub")[0])
                for r in aligned_raw_rows
                if r.get("error") or not r.get("tokens")
            }
            valid_aligned_rows = [
                r for r in aligned_raw_rows
                if str(r.get("parent_sample_id") or r["sample_id"].split("__sub")[0]) not in failed_parents
            ]
            aligned_by_id = causal_qc.merge_aligned_by_parent(aligned_rows = valid_aligned_rows)
        else:
            aligned_by_id = {}
        mm_media.write_json(path = aligned_merged_path, data = aligned_by_id)
    else:
        aligned_by_id = json.loads(s = aligned_merged_path.read_text(encoding = "utf-8"))

    # 3. 原始 Qwen3.5-2B 非思考造题（Pool 1-4 + eval_av_180 Pool 4 + 备用）
    qgen_done_path = build_dir / "qgen_items.jsonl"
    if args.overwrite or not qgen_done_path.exists():
        p14_all = [r for r in all_raw if int(r["pool"]) in (1, 2, 3, 4)]
        direct_items, gen_jobs = _build_t84_question_jobs(rows = p14_all, aligned_by_id = aligned_by_id)
        Path(args.gpu_lock).parent.mkdir(parents = True, exist_ok = True)
        with open(file = args.gpu_lock, mode = "a") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                accepted, rejected = _run_question_generation_jobs(
                    gen_jobs = gen_jobs,
                    model_dir = args.model_dir,
                    export_dir = tmp_dir / "export_qgen",
                    job_dir = tmp_dir / "job_qgen",
                    docker_home = args.docker_home,
                    max_resamples = 4,
                )
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        qgen_items = direct_items + list(accepted.values())
        write_jsonl(path = qgen_done_path, rows = qgen_items)
        write_jsonl(path = build_dir / "qgen_rejected.jsonl", rows = rejected)
    else:
        qgen_items = read_jsonl(path = qgen_done_path)

    # 4. Pool 2 口语提问 OmniVoice 批量 TTS 合成与挂载
    tts_results_path = build_dir / "tts" / "results.jsonl"
    tts_jobs = [
        {
            "sample_id": item["sample_id"],
            "lang": item["lang"],
            "text": item["question"],
            "seed": mm_local.request_seed(rid = item["sample_id"]),
        }
        for item in qgen_items
        if item.get("needs_tts")
    ]
    if tts_jobs:
        if args.overwrite or not tts_results_path.exists():
            tts_in_path = build_dir / "tts" / "tts_jobs.jsonl"
            tts_out_dir = build_dir / "tts"
            tts_out_dir.mkdir(parents = True, exist_ok = True)
            write_jsonl(path = tts_in_path, rows = tts_jobs)
            _run_with_gpu_lock(
                gpu_lock = args.gpu_lock,
                cmd = [
                    str(args.py_tts), "-m", "pipeline.tts.omnivoice",
                    "--input", str(tts_in_path),
                    "--output-dir", str(tts_out_dir),
                    "--batch-size", "1",
                    "--seed", str(args.seed),
                ],
                cwd = Path.cwd(),
            )
        qgen_items = generate_questions.attach_tts_audio(items = qgen_items, tts_results_path = tts_results_path)

    qgen_by_id = {r["sample_id"]: r for r in qgen_items}

    # 5. 构建 Pool 5（5A B_word + 5B A_clause）与 eval_av_180 级联参照回答
    def build_group(raw_list: list[dict]) -> list[dict]:
        built: list[dict] = []
        for row in raw_list:
            sid = row["sample_id"]
            if int(row["pool"]) in (1, 2, 3, 4):
                if sid in qgen_by_id:
                    built.append(qgen_by_id[sid])
            else:
                aligned = aligned_by_id.get(sid)
                if aligned and aligned.get("tokens"):
                    try:
                        built.append(build_pool5_item(row = row, aligned = aligned, seed = args.seed))
                    except Exception:
                        continue
        return built

    eval_built_main = build_group(raw_list = eval_raw)
    eval_built_res = build_group(raw_list = eval_reserve)
    eval_final = _substitute_failed_items(
        built_items = eval_built_main,
        expected_counts = EVAL_EXPECTED_BUCKETS,
        reserve_built = eval_built_res,
        raw_items = eval_raw,
    )

    cascade_done_path = build_dir / "eval_cascade_refs.json"
    eval_p4 = [r for r in eval_final if int(r["pool"]) == 4]
    if args.overwrite or not cascade_done_path.exists():
        Path(args.gpu_lock).parent.mkdir(parents = True, exist_ok = True)
        with open(file = args.gpu_lock, mode = "a") as lock_handle:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            try:
                cascade_refs = _generate_cascade_references(
                    eval_p4_items = eval_p4,
                    model_dir = args.model_dir,
                    export_dir = tmp_dir / "export_cascade",
                    job_dir = tmp_dir / "job_cascade",
                    docker_home = args.docker_home,
                )
            finally:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        mm_media.write_json(path = cascade_done_path, data = cascade_refs)
    else:
        cascade_refs = json.loads(s = cascade_done_path.read_text(encoding = "utf-8"))

    for item in eval_final:
        if int(item["pool"]) == 4:
            refs = cascade_refs.get(item["sample_id"], {})
            item["cascade_ref"] = refs
            item["cascade_ref_answer"] = refs.get("think") or refs.get("nothink") or ""

    write_jsonl(path = eval_out_path, rows = eval_final)

    train_built_main = build_group(raw_list = train_raw)
    train_built_res = build_group(raw_list = train_reserve)
    train_final = _substitute_failed_items(
        built_items = train_built_main,
        expected_counts = TRAIN_EXPECTED_BUCKETS,
        reserve_built = train_built_res,
        raw_items = train_raw,
    )
    verify_t84_raw_invariants(eval_rows = eval_final, train_rows = train_final)
    write_jsonl(path = build_dir / "pools_3200_built.jsonl", rows = train_final)

    rounds = split_into_8_rounds(items_3200 = train_final, seed = args.seed)
    round_summaries = []
    for r_idx, round_rows in enumerate(rounds, start = 1):
        r_path = rounds_dir / f"round_{r_idx:02d}" / "manifest.jsonl"
        write_jsonl(path = r_path, rows = round_rows)
        round_summaries.append({
            "round": r_idx,
            "total": len(round_rows),
            "by_pool": dict(Counter(int(r["pool"]) for r in round_rows)),
            "pool5_seeded": sum(1 for r in round_rows if int(r["pool"]) == 5 and r.get("seed_think_prefix")),
            "pool5_unseeded": sum(1 for r in round_rows if int(r["pool"]) == 5 and not r.get("seed_think_prefix")),
        })

    summary = {
        "eval_av_180": len(eval_final),
        "train_3200": len(train_final),
        "rounds": round_summaries,
    }
    mm_media.write_json(path = summary_path, data = summary)
    print(json.dumps(obj = summary, ensure_ascii = False, indent = 2), flush = True)
    return summary


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest = "cmd", required = True)

    p_raw = sub.add_parser(name = "prepare-raw", help = "阶段 A：纯 CPU 隔离 eval_av_180 与抽取 3,200 训练原始池")
    p_raw.add_argument("--out-root", required = True, type = Path)
    p_raw.add_argument("--replay-dir", default = prepare_pools.DEFAULT_REPLAY_DIR, type = Path)
    p_raw.add_argument("--v2b-manifest", default = prepare_pools.DEFAULT_V2B_MANIFEST, type = Path)
    p_raw.add_argument("--v2b-shard-dir", default = prepare_pools.DEFAULT_V2B_SHARD_DIR, type = Path)
    p_raw.add_argument("--video-base", default = prepare_pools.DEFAULT_VIDEO_BASE, type = Path)
    p_raw.add_argument("--openimages-tar", default = DEFAULT_OPENIMAGES_TAR, type = Path)
    p_raw.add_argument("--crossmodal-tgz", default = DEFAULT_CROSSMODAL_TGZ, type = Path)
    p_raw.add_argument("--t72-makesense", default = prepare_pools.DEFAULT_T72_MAKESENSE, type = Path)
    p_raw.add_argument("--t81-110", default = prepare_pools.DEFAULT_T81_110, type = Path)
    p_raw.add_argument("--t81-55", default = prepare_pools.DEFAULT_T81_55, type = Path)
    p_raw.add_argument("--t82-pools", default = DEFAULT_T82_POOLS, type = Path)
    p_raw.add_argument("--t86-pools", default = DEFAULT_T86_POOLS, type = Path)
    p_raw.add_argument("--t86-400-pools", default = DEFAULT_T86_400_POOLS, type = Path)
    p_raw.add_argument("--model-dir", default = prepare_pools.DEFAULT_MODEL_DIR, type = Path)
    p_raw.add_argument("--workers", default = 8, type = int)
    p_raw.add_argument("--seed", default = selfplay.SEED, type = int)
    p_raw.add_argument("--skip-hf-images", action = "store_true")
    p_raw.add_argument("--overwrite", action = "store_true")

    p_build = sub.add_parser(name = "build-manifests", help = "阶段 B：ASR/打轴/造题/TTS 与 8 小轮清单拆分")
    p_build.add_argument("--out-root", required = True, type = Path)
    p_build.add_argument("--model-dir", default = prepare_pools.DEFAULT_MODEL_DIR, type = Path)
    p_build.add_argument("--docker-home", default = DEFAULT_WORK_DIR / "tmp" / "T84" / "docker_home", type = Path)
    p_build.add_argument("--gpu-lock", default = DEFAULT_WORK_DIR / "gpu.lock", type = Path)
    p_build.add_argument("--py-asr", default = DEFAULT_WORK_DIR / "envs" / "asr-qwen3" / "bin" / "python", type = Path)
    p_build.add_argument("--py-tts", default = DEFAULT_WORK_DIR / "envs" / "tts-omnivoice" / "bin" / "python", type = Path)
    p_build.add_argument("--seed", default = selfplay.SEED, type = int)
    p_build.add_argument("--dry-run", action = "store_true")
    p_build.add_argument("--overwrite", action = "store_true")
    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    if args.cmd == "prepare-raw":
        _cmd_prepare_raw(args = args)
    elif args.cmd == "build-manifests":
        _cmd_build_manifests(args = args)
    else:
        raise ValueError(f"未知子命令：{args.cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
