"""任务 #82：纯 CPU 五类各 50 条（共 250 条）零泄漏原始素材池准备脚本。

严格原则：
1. 纯 CPU 运行（不占用 GPU）；
2. 严禁使用任何外部数据集自带的问答或标题标注（零外部 SFT）；
3. 严禁触碰评测目录，并与 #72 MakeSense 304 条、#81 110/55 条及五类内部各池保持零重合；
4. 第 5 类严格限定在 Qwen3-ForcedAligner-0.6B 原生支持的 10 种项目语言（zh, en, ja, ko, de, fr, ru, pt, es, it）。
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pipeline.eval import mm_media
from pipeline.opd import selfplay
from pipeline.opd.selfplay import stem_meta
from pipeline.opd.store import read_jsonl, write_jsonl
from pipeline.replay.meta_prompts import user_problem

SAMPLING_RATE = mm_media.SAMPLING_RATE
_ZERO_WIDTH_RE = re.compile(pattern = r"[\u200b\u200c]")
_CJK_HAN_RE = re.compile(pattern = r"[\u4e00-\u9fff\u3400-\u4dbf]")
_ARABIC_SCRIPT_RE = re.compile(pattern = r"[\u0600-\u06ff]")
_FORBIDDEN_REPLAY_TAGS = ("<think>", "</think>", "<|im_")


def load_audio(path: Path, start_s: float | None = None, stop_s: float | None = None, data: bytes | None = None) -> np.ndarray:
    """使用 torchcodec 读取音频或字节流并转为 16 kHz 单声道 float32 波形。"""
    from torchcodec.decoders import AudioDecoder

    decoder = AudioDecoder(
        source = str(path) if data is None else data,
        sample_rate = SAMPLING_RATE,
        num_channels = 1,
    )
    if start_s is None and stop_s is None:
        samples = decoder.get_all_samples()
    else:
        samples = decoder.get_samples_played_in_range(
            start_seconds = start_s or 0.0,
            stop_seconds = stop_s,
        )
    return samples.data.squeeze(dim = 0).numpy()

# ---------------------------------------------------------------- 默认路径与常量

DEFAULT_REPLAY_DIR = Path("/mnt/virtualDisk/dataset/text/qwen3.5-asr/replay-noloop")
DEFAULT_V2B_MANIFEST = Path("/mnt/virtualDisk/dataset/audio/qwen3.5-asr/v2/train/manifest-v2b.jsonl")
DEFAULT_V2B_SHARD_DIR = Path("/mnt/f/models/qwen3.5-asr/shards/v2b-e0")
DEFAULT_VIDEO_BASE = Path("/mnt/f/models/qwen3.5-asr/dataset/video")
DEFAULT_T72_MAKESENSE = Path("/mnt/virtualDisk/tmp/T72/prep/makesense_ts/items.jsonl")
DEFAULT_T81_110 = Path("/home/luoxiao/workspace/qwen3.5-asr-work/data/T81/samples_110.jsonl")
DEFAULT_T81_55 = Path("/home/luoxiao/workspace/qwen3.5-asr-work/data/T81/samples_55_videos.jsonl")
DEFAULT_ENVS_DIR = Path("/home/luoxiao/workspace/qwen3.5-asr-work/envs")
DEFAULT_MODEL_DIR = Path("/home/luoxiao/workspace/qwen3.5-asr/qwen3.5-2b-mllm")

VIDEO_SOURCES = (
    "Mutonix__Vript_Multilingual",
    "hltcoe__MultiVENT2.0",
    "HuggingFaceFV__finevideo",
    "youtube",
    "BAAI__Chinese-LiPS",
    "ProgramComputer__avspeech-visual-audio",
)

# 仓库 pipeline/tts/ 各脚本声明支持的语言代码
TTS_SCRIPT_LANGS = {
    "omnivoice": ("zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it", "id", "ms", "th", "vi", "fil", "ar", "tr", "fa"),
    "voxcpm2": ("zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it", "id", "ms", "th", "vi", "fil", "ar", "tr"),
    "qwen3_tts": ("zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"),
    "supertonic3": ("en", "ko", "ja", "ar", "de", "es", "fr", "id", "it", "pt", "ru", "tr", "vi"),
    "indextts25": ("zh", "en", "ja", "es", "ar"),
    "vieneu": ("vi",),
}

TTS_ENV_DIRS = {
    "omnivoice": "tts-omnivoice",
    "voxcpm2": "tts-voxcpm2",
    "qwen3_tts": "tts-qwen3",
    "supertonic3": "tts-supertonic3",
    "indextts25": "tts-indextts25",
    "vieneu": "tts-vieneu",
}

# 零泄漏开源裸图分片规划（共 35 张：自然场景 10 + OCR 12 + STEM 13）
IMAGE_PLAN = (
    {
        "tag": "docci",
        "domain": "natural",
        "repo": "AKCIT/docci",
        "shards": ("data/train-00000-of-00010.parquet", "data/train-00001-of-00010.parquet"),
        "count": 10,
        "extract": "image",
    },
    {
        "tag": "docmatix",
        "domain": "ocr",
        "repo": "HuggingFaceM4/Docmatix",
        "shards": ("data/train-00000-of-01106-8ce5201aa40b0141.parquet",),
        "count": 4,
        "extract": "images_first",
    },
    {
        "tag": "pixmo_docs_charts",
        "domain": "ocr",
        "repo": "allenai/pixmo-docs",
        "shards": ("charts/train-00000-of-00050.parquet",),
        "count": 1,
        "extract": "image",
    },
    {
        "tag": "pixmo_docs_tables",
        "domain": "ocr",
        "repo": "allenai/pixmo-docs",
        "shards": ("tables/train-00000-of-00014.parquet",),
        "count": 1,
        "extract": "image",
    },
    {
        "tag": "pixmo_docs_diagrams",
        "domain": "ocr",
        "repo": "allenai/pixmo-docs",
        "shards": ("diagrams/train-00000-of-00006.parquet",),
        "count": 1,
        "extract": "image",
    },
    {
        "tag": "pixmo_docs_other",
        "domain": "ocr",
        "repo": "allenai/pixmo-docs",
        "shards": ("other/train-00000-of-00040.parquet",),
        "count": 1,
        "extract": "image",
    },
    {
        "tag": "synthdog_zh",
        "domain": "ocr",
        "repo": "naver-clova-ix/synthdog-zh",
        "shards": ("data/train-00000-of-00087-1f833e8d4a79cb62.parquet",),
        "count": 4,
        "extract": "image",
    },
    {
        "tag": "arxivcap",
        "domain": "stem",
        "repo": "MMInstruction/ArxivCap",
        # 严格只取 <=2022 分片，彻底避开 MathVista PaperQA（2023-08）
        "shards": ("data/arXiv_src_2101_001.parquet", "data/arXiv_src_2201_001.parquet"),
        "count": 6,
        "extract": "arxivcap",
    },
    {
        "tag": "cosyn_math",
        "domain": "stem",
        "repo": "allenai/CoSyn-400K",
        "shards": ("math/train-00000-of-00013.parquet",),
        "count": 2,
        "extract": "image",
    },
    {
        "tag": "cosyn_circuit",
        "domain": "stem",
        "repo": "allenai/CoSyn-400K",
        "shards": ("circuit/train-00000-of-00001.parquet",),
        "count": 2,
        "extract": "image",
    },
    {
        "tag": "cosyn_chemical",
        "domain": "stem",
        "repo": "allenai/CoSyn-400K",
        "shards": ("chemical/train-00000-of-00001.parquet",),
        "count": 2,
        "extract": "image",
    },
    {
        "tag": "cosyn_diagram",
        "domain": "stem",
        "repo": "allenai/CoSyn-400K",
        "shards": ("diagram/train-00000-of-00014.parquet",),
        "count": 1,
        "extract": "image",
    },
)


def safe_id(text: str) -> str:
    """把样本标识转成安全文件名。"""
    return re.sub(pattern = r"[^A-Za-z0-9_.-]", repl = "_", string = str(text))


def detect_tts_coverage(envs_dir: Path = DEFAULT_ENVS_DIR) -> dict:
    """检查本机可用 TTS 环境及合并覆盖的项目目标语言。"""
    available_backends = {}
    union_langs: set[str] = set()
    for name, env_sub in TTS_ENV_DIRS.items():
        py_bin = Path(envs_dir) / env_sub / "bin" / "python"
        if py_bin.exists():
            langs = TTS_SCRIPT_LANGS[name]
            available_backends[name] = list(langs)
            union_langs.update(langs)
    ordered_langs = tuple(lang for lang in selfplay.TARGET_LANGS_18 if lang in union_langs)
    return {
        "backends": available_backends,
        "supported_langs": list(ordered_langs),
    }


def load_exclusions(
    t72_path: Path = DEFAULT_T72_MAKESENSE,
    t81_110_path: Path = DEFAULT_T81_110,
    t81_55_path: Path = DEFAULT_T81_55,
) -> dict:
    """加载 #72 MakeSense 304 条及 #81 110/55 条的排除集合，保证零重合。"""
    t72_uids: set[str] = set()
    if t72_path.exists():
        for row in read_jsonl(path = t72_path):
            uid = str(row["q"]["uid"])
            t72_uids.add(uid)
            t72_uids.add(safe_id(text = uid))

    excluded_v2b_ids: set[str] = set()
    excluded_video_keys: set[tuple[str, str]] = set()
    for path in (t81_110_path, t81_55_path):
        if not path.exists():
            continue
        for row in read_jsonl(path = path):
            sid = str(row.get("sample_id") or "")
            if sid:
                excluded_v2b_ids.add(sid)
            src_dir = row.get("source_dir")
            clip_id = row.get("clip_id")
            if src_dir and clip_id:
                excluded_video_keys.add((str(src_dir), str(clip_id)))
    return {
        "t72_uids": t72_uids,
        "v2b_ids": excluded_v2b_ids,
        "video_keys": excluded_video_keys,
    }


def is_excluded_v2b(row: dict, exclusions: dict) -> bool:
    """判断一条 v2b 清单记录是否与 #72 或 #81 重合。"""
    sid = str(row.get("sample_id") or "")
    eid = str(row.get("entry_id") or "")
    if sid in exclusions["v2b_ids"]:
        return True
    t72_uids = exclusions["t72_uids"]
    for text in (sid, eid):
        if "makesense_emilia" in text and text.startswith("real-makesense_emilia-"):
            rest = text[len("real-makesense_emilia-") :]
            if "-" in rest and rest.split(sep = "-", maxsplit = 1)[1] in t72_uids:
                return True
    return False


def stratified_pick(
    by_lang: dict[str, list],
    langs: tuple[str, ...],
    total: int,
    rng: random.Random,
    used_ids: set | None = None,
    id_fn = None,
) -> list:
    """按语言轮转均衡抽样 total 条（先打乱各语言候选桶，避免偏倚）。"""
    buckets = {}
    for lang in langs:
        items = list(by_lang.get(lang, []))
        rng.shuffle(items)
        buckets[lang] = items
    picked = []
    cursors = {lang: 0 for lang in langs}
    while len(picked) < total:
        progressed = False
        lang_order = list(langs)
        rng.shuffle(lang_order)
        for lang in lang_order:
            if len(picked) >= total:
                break
            bucket = buckets[lang]
            while cursors[lang] < len(bucket):
                item = bucket[cursors[lang]]
                cursors[lang] += 1
                key = id_fn(item) if id_fn is not None else item.get("sample_id")
                if used_ids is not None and key in used_ids:
                    continue
                if used_ids is not None:
                    used_ids.add(key)
                picked.append(item)
                progressed = True
                break
        if not progressed:
            break
    if len(picked) < total:
        raise RuntimeError(f"分层抽样数量不足：{len(picked)} < {total}")
    return picked


def _scan_replay_rows(path: Path, langs: set[str], require_system: bool, short_spoken: bool = False) -> dict[str, list[dict]]:
    """流式扫描 #70 回放 samples.jsonl，只保留通过语种与碎片校验的系统/用户提示，彻底丢弃旧回答。"""
    by_lang: dict[str, list[dict]] = defaultdict(list)
    with open(file = path, mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(s = line)
            if not row.get("keep"):
                continue
            lang = row.get("lang")
            if lang not in langs:
                continue
            if row.get("user_lang") != lang:
                continue
            if require_system and row.get("system_lang") != lang:
                continue
            user_raw = str(row.get("user_text") or "")
            user_text = _ZERO_WIDTH_RE.sub(repl = "", string = user_raw).strip() if short_spoken else user_raw.strip()
            if len(user_text) < 20 or any(tag in user_text for tag in _FORBIDDEN_REPLAY_TAGS):
                continue
            system_text = str(row.get("system_text") or "").strip() if require_system else None
            if require_system and (not system_text or any(tag in system_text for tag in _FORBIDDEN_REPLAY_TAGS)):
                continue
            if user_problem(system = system_text or "", user = user_text) is not None:
                continue
            if short_spoken:
                if (
                    len(user_text) > 160
                    or any(tok in user_text for tok in ("\n", "```", "http", "\\", "$"))
                ):
                    continue
                if lang not in ("zh", "ja", "ko") and _CJK_HAN_RE.search(string = user_text) is not None:
                    continue
                if lang not in ("ar", "fa") and _ARABIC_SCRIPT_RE.search(string = user_text) is not None:
                    continue
            by_lang[lang].append({
                "source_sample_id": row["sample_id"],
                "lang": lang,
                "user_text": user_text,
                "system_text": system_text,
            })
    return by_lang


def prepare_pool_1(replay_dir: Path, rng: random.Random, used_replay_ids: set[str]) -> list[dict]:
    """第 1 类（50 条）：25 条 #70 回放提示（free_sys_chat 13 + free_chat 12）+ 25 条 STEM 元指令。"""
    langs18 = set(selfplay.TARGET_LANGS_18)
    sys_by_lang = _scan_replay_rows(
        path = replay_dir / "free_sys_chat" / "train" / "samples.jsonl",
        langs = langs18,
        require_system = True,
    )
    chat_by_lang = _scan_replay_rows(
        path = replay_dir / "free_chat" / "train" / "samples.jsonl",
        langs = langs18,
        require_system = False,
    )
    picked_sys = stratified_pick(
        by_lang = sys_by_lang,
        langs = selfplay.TARGET_LANGS_18,
        total = 13,
        rng = rng,
        used_ids = used_replay_ids,
        id_fn = lambda r: r["source_sample_id"],
    )
    picked_chat = stratified_pick(
        by_lang = chat_by_lang,
        langs = selfplay.TARGET_LANGS_18,
        total = 12,
        rng = rng,
        used_ids = used_replay_ids,
        id_fn = lambda r: r["source_sample_id"],
    )
    rows = []
    for idx, item in enumerate(picked_sys + picked_chat):
        rows.append({
            "sample_id": f"p1-replay-{idx:02d}",
            "pool": 1,
            "source_kind": "replay",
            "lang": item["lang"],
            "source_sample_id": item["source_sample_id"],
            "system_text": item["system_text"],
            "user_text": item["user_text"],
        })
    stem_specs = stem_meta.sample_stem_specs(
        count = 25,
        seed = selfplay.SEED + 1,
        langs = selfplay.TARGET_LANGS_18,
        question_types = stem_meta.QUESTION_TYPES[:6],
    )
    for idx, spec in enumerate(stem_specs):
        rows.append({
            "sample_id": f"p1-stem-{idx:02d}",
            "pool": 1,
            "source_kind": "stem_meta",
            **spec,
        })
    return rows


def _collect_v2b_buckets(
    manifest_path: Path,
    langs: set[str],
    min_dur: float,
    max_dur: float,
    exclusions: dict,
) -> dict[str, list[dict]]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    with open(file = manifest_path, mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(s = line)
            if row.get("mode") != "real":
                continue
            lang = row.get("lang")
            if lang not in langs:
                continue
            orig = str(row.get("original") or "").strip()
            if not orig:
                continue
            dur = float(row.get("duration_s") or 0.0)
            if dur < min_dur or dur > max_dur:
                continue
            if is_excluded_v2b(row = row, exclusions = exclusions):
                continue
            buckets[lang].append(row)
    return buckets


def _lookup_shard_entries(needed_paths: set[str], shard_dir: Path) -> dict[str, tuple[int, int, int]]:
    found: dict[str, tuple[int, int, int]] = {}
    with gzip.open(filename = shard_dir / "index.tsv.gz", mode = "rt", encoding = "utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            key = parts[0]
            if key in needed_paths:
                found[key] = (int(parts[1]), int(parts[2]), int(parts[3]))
                if len(found) == len(needed_paths):
                    break
    return found


def _load_shard_names(shard_dir: Path) -> list[str]:
    with open(file = shard_dir / "index.json", mode = "r", encoding = "utf-8") as handle:
        return [item["name"] for item in json.load(fp = handle)["shards"]]


def _unpack_v2b_to_flac(
    row: dict,
    out_path: Path,
    shard_entries: dict[str, tuple[int, int, int]],
    shard_names: list[str],
    shard_dir: Path,
) -> float | None:
    """从散装路径或 v2b-e0 分片解出音频（含虚拟切分），转成 16 kHz 单声道 FLAC 并检查非静音。"""
    raw_path = Path(row["audio_path"])
    payload = None
    if not raw_path.exists():
        loc = shard_entries.get(row["audio_path"])
        if loc is None:
            return None
        shard_idx, offset, size = loc
        tar_path = shard_dir / shard_names[shard_idx]
        if not tar_path.exists():
            return None
        with open(file = tar_path, mode = "rb") as tf:
            tf.seek(offset)
            payload = tf.read(size)

    offset_s = row.get("offset_s")
    dur_s = float(row["duration_s"])
    start_s = float(offset_s) if offset_s is not None else None
    stop_s = (float(offset_s) + dur_s) if offset_s is not None else None
    try:
        wave = load_audio(
            path = raw_path,
            start_s = start_s,
            stop_s = stop_s,
            data = payload,
        )
    except Exception:
        return None
    if len(wave) < SAMPLING_RATE:
        return None
    rms = float(np.sqrt(np.mean(wave.astype(np.float64) ** 2)))
    if rms <= 1e-4:
        return None
    actual_dur = mm_media.write_waveform(wave = wave, sample_rate = SAMPLING_RATE, out_path = out_path)
    return round(number = actual_dur, ndigits = 3)


def _select_and_extract_v2b(
    buckets: dict[str, list[dict]],
    langs: tuple[str, ...],
    count: int,
    out_dir: Path,
    prefix: str,
    shard_dir: Path,
    rng: random.Random,
    used_v2b_ids: set[str],
    min_dur: float,
    max_dur: float,
) -> list[dict]:
    """每语言先取 4 倍过采样候选，批量扫描一次 index.tsv.gz 后解出 count 条可用 16 kHz FLAC。"""
    per_lang_oversample = max(4, (count // len(langs) + 1) * 4)
    candidates_by_lang: dict[str, list[dict]] = {}
    needed_paths: set[str] = set()
    for lang in langs:
        pool = [r for r in buckets.get(lang, []) if r["sample_id"] not in used_v2b_ids]
        rng.shuffle(pool)
        subset = pool[:per_lang_oversample]
        candidates_by_lang[lang] = subset
        for r in subset:
            if not Path(r["audio_path"]).exists():
                needed_paths.add(r["audio_path"])

    shard_entries = _lookup_shard_entries(needed_paths = needed_paths, shard_dir = shard_dir) if needed_paths else {}
    shard_names = _load_shard_names(shard_dir = shard_dir)

    ordered_candidates = stratified_pick(
        by_lang = candidates_by_lang,
        langs = langs,
        total = min(sum(len(v) for v in candidates_by_lang.values()), count * 3),
        rng = rng,
        used_ids = set(used_v2b_ids),
        id_fn = lambda r: r["sample_id"],
    )

    # 先按语言轮转挑选并验证解包，保证每种目标语言均分
    by_lang_cands: dict[str, list[dict]] = defaultdict(list)
    for row in ordered_candidates:
        by_lang_cands[row["lang"]].append(row)

    picked = []
    cursors = {lang: 0 for lang in langs}
    while len(picked) < count:
        progressed = False
        for lang in langs:
            if len(picked) >= count:
                break
            cands = by_lang_cands[lang]
            while cursors[lang] < len(cands):
                row = cands[cursors[lang]]
                cursors[lang] += 1
                if row["sample_id"] in used_v2b_ids:
                    continue
                sid = f"{prefix}-{len(picked):02d}"
                out_flac = out_dir / f"{sid}.flac"
                actual_dur = _unpack_v2b_to_flac(
                    row = row,
                    out_path = out_flac,
                    shard_entries = shard_entries,
                    shard_names = shard_names,
                    shard_dir = shard_dir,
                )
                if actual_dur is None or actual_dur < min_dur - 0.2 or actual_dur > max_dur + 0.5:
                    out_flac.unlink(missing_ok = True)
                    continue
                used_v2b_ids.add(row["sample_id"])
                picked.append({
                    "sample_id": sid,
                    "lang": lang,
                    "v2b_sample_id": row["sample_id"],
                    "audio_path": str(out_flac),
                    "duration_s": actual_dur,
                    "transcript": str(row["original"]).strip(),
                    "source": row.get("source"),
                })
                progressed = True
                break
        if not progressed:
            break
    if len(picked) < count:
        raise RuntimeError(f"{prefix} v2b 音频不足：{len(picked)} < {count}")
    return picked


def prepare_pool_2(
    replay_dir: Path,
    v2b_buckets_18: dict[str, list[dict]],
    shard_dir: Path,
    media_dir: Path,
    tts_langs: tuple[str, ...],
    rng: random.Random,
    used_replay_ids: set[str],
    used_v2b_ids: set[str],
) -> list[dict]:
    """第 2 类（50 条）：13 条口语短提问 + 12 条第 7 类 STEM 元指令（待 TTS）+ 25 条 v2b 真人语音。"""
    spoken_by_lang = _scan_replay_rows(
        path = replay_dir / "free_chat" / "train" / "samples.jsonl",
        langs = set(tts_langs),
        require_system = False,
        short_spoken = True,
    )
    picked_spoken = stratified_pick(
        by_lang = spoken_by_lang,
        langs = tts_langs,
        total = 13,
        rng = rng,
        used_ids = used_replay_ids,
        id_fn = lambda r: r["source_sample_id"],
    )
    rows = []
    for idx, item in enumerate(picked_spoken):
        rows.append({
            "sample_id": f"p2-tts-chat-{idx:02d}",
            "pool": 2,
            "source_kind": "tts_free_chat",
            "lang": item["lang"],
            "source_sample_id": item["source_sample_id"],
            "user_text": item["user_text"],
        })
    oral_specs = stem_meta.sample_stem_specs(
        count = 12,
        seed = selfplay.SEED + 2,
        langs = tts_langs,
        question_types = ("oral_conceptual",),
    )
    for idx, spec in enumerate(oral_specs):
        rows.append({
            "sample_id": f"p2-tts-stem-{idx:02d}",
            "pool": 2,
            "source_kind": "tts_stem_oral",
            **spec,
        })

    real_rows = _select_and_extract_v2b(
        buckets = v2b_buckets_18,
        langs = selfplay.TARGET_LANGS_18,
        count = 25,
        out_dir = media_dir / "audio_v2b",
        prefix = "p2-v2b",
        shard_dir = shard_dir,
        rng = rng,
        used_v2b_ids = used_v2b_ids,
        min_dur = 1.5,
        max_dur = 30.0,
    )
    for item in real_rows:
        rows.append({
            **item,
            "pool": 2,
            "source_kind": "v2b_real",
        })
    return rows


def _to_pil_image(obj):
    """把 Parquet 中的 PIL 对象或 bytes 字典统一解码为 RGB PIL.Image，完全丢弃文本字段。"""
    from PIL import Image

    if obj is None:
        return None
    if isinstance(obj, Image.Image):
        img = obj
    elif isinstance(obj, dict) and obj.get("bytes"):
        img = Image.open(fp = io.BytesIO(initial_bytes = obj["bytes"]))
        img.load()
    else:
        return None
    if min(img.width, img.height) < 128:
        return None
    return img.convert(mode = "RGB") if img.mode != "RGB" else img


def _stream_hf_images(spec: dict, out_dir: Path, start_index: int) -> list[dict]:
    """流式读取单个 HF Parquet 分片，只取图像列并用 mm_media.prepare_image 预处理。"""
    from datasets import load_dataset

    data_files = [f"hf://datasets/{spec['repo']}/{shard}" for shard in spec["shards"]]
    dataset = load_dataset(path = "parquet", data_files = data_files, split = "train", streaming = True)
    results = []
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
            pil = _to_pil_image(obj = cand)
            if pil is None:
                continue
            sid = f"p3-img-{start_index + len(results):02d}"
            meta = mm_media.prepare_image(image = pil, out_path = out_dir / f"{sid}.png")
            results.append({
                "sample_id": sid,
                "pool": 3,
                "media_type": "image",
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


def _collect_video_candidates(video_base: Path, exclusions: dict) -> list[dict]:
    """收集 #75 视频池全部候选，排除 #81 已用视频。"""
    rows = []
    for src_dir in VIDEO_SOURCES:
        manifest = video_base / src_dir / "manifest.jsonl"
        if not manifest.exists():
            continue
        with open(file = manifest, mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(s = line)
                clip_id = str(row["clip_id"])
                if (src_dir, clip_id) in exclusions["video_keys"]:
                    continue
                vrel = row.get("video_path")
                arel = row.get("audio_path")
                if not vrel:
                    continue
                vpath = video_base / src_dir / vrel
                apath = (video_base / src_dir / arel) if arel else vpath
                dur = float(row.get("duration") or 0.0)
                rows.append({
                    "source_dir": src_dir,
                    "source": row.get("source") or src_dir,
                    "clip_id": clip_id,
                    "lang": str(row.get("lang") or "unknown"),
                    "video_path": vpath,
                    "audio_path": apath,
                    "duration": dur,
                })
    return rows


def _audio_rms_valid(path: Path) -> bool:
    """检查音轨或视频内嵌音轨真实可读且非纯静音。"""
    if not path.exists():
        return False
    try:
        wave = load_audio(path = path, start_s = 0.0, stop_s = 10.0)
    except Exception:
        return False
    if len(wave) < SAMPLING_RATE:
        return False
    return float(np.sqrt(np.mean(wave.astype(np.float64) ** 2))) > 1e-4


def _prepare_av_clip(
    video_path: Path,
    audio_path: Path,
    out_stem: Path,
    model_dir: Path,
    tmp_dir: Path,
    fps: float | None = None,
) -> dict | None:
    """调用 mm_media.prepare_av 预处理音视频，并另存 16 kHz 单声道 FLAC 供 #81 ASR/打轴使用。"""
    if not video_path.exists() or not audio_path.exists():
        return None
    if not _audio_rms_valid(path = audio_path):
        return None

    mux_tmp = None
    source_for_av = video_path
    if video_path != audio_path:
        tmp_dir.mkdir(parents = True, exist_ok = True)
        mux_tmp = tmp_dir / f"{out_stem.name}.mux.mp4"
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-y",
            "-i", str(video_path),
            "-i", str(audio_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c", "copy", "-shortest", str(mux_tmp),
        ]
        res = subprocess.run(args = cmd, capture_output = True, check = False)
        if res.returncode != 0:
            mux_tmp.unlink(missing_ok = True)
            return None
        source_for_av = mux_tmp

    try:
        meta = mm_media.prepare_av(
            video_path = source_for_av,
            out_stem = out_stem,
            model_dir = model_dir,
            fps = fps,
        )
        wave = np.load(file = meta["audio"])
        flac_path = out_stem.with_suffix(".flac")
        mm_media.write_waveform(wave = wave, sample_rate = SAMPLING_RATE, out_path = flac_path)
        meta["audio_flac"] = str(flac_path)
        return meta
    except Exception:
        return None
    finally:
        if mux_tmp is not None:
            mux_tmp.unlink(missing_ok = True)


def prepare_pool_3(
    video_candidates: list[dict],
    media_dir: Path,
    rng: random.Random,
    used_video_keys: set[tuple[str, str]],
) -> list[dict]:
    """第 3 类（50 条）：35 张零泄漏 HF 裸图 + 15 段 15–60s 纯视觉静音视频。"""
    rows = []
    img_dir = media_dir / "images"
    img_index = 0
    for spec in IMAGE_PLAN:
        batch = _stream_hf_images(spec = spec, out_dir = img_dir, start_index = img_index)
        rows.extend(batch)
        img_index += len(batch)

    silent_cands = [
        r for r in video_candidates
        if 15.0 <= r["duration"] <= 60.0
        and (r["source_dir"], r["clip_id"]) not in used_video_keys
        and r["source_dir"] != "ProgramComputer__avspeech-visual-audio"
    ]
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in silent_cands:
        by_src[r["source_dir"]].append(r)
    src_keys = tuple(sorted(by_src.keys()))
    for k in src_keys:
        rng.shuffle(by_src[k])

    picked_videos = []
    cursors = {k: 0 for k in src_keys}
    vid_dir = media_dir / "video_silent"
    while len(picked_videos) < 15:
        progressed = False
        for src in src_keys:
            if len(picked_videos) >= 15:
                break
            bucket = by_src[src]
            while cursors[src] < len(bucket):
                cand = bucket[cursors[src]]
                cursors[src] += 1
                key = (cand["source_dir"], cand["clip_id"])
                if key in used_video_keys or not cand["video_path"].exists():
                    continue
                sid = f"p3-vid-{len(picked_videos):02d}"
                out_stem = vid_dir / sid
                try:
                    meta = mm_media.prepare_video(video_path = cand["video_path"], out_stem = out_stem)
                except Exception:
                    continue
                used_video_keys.add(key)
                picked_videos.append({
                    "sample_id": sid,
                    "pool": 3,
                    "media_type": "video",
                    "lang": cand["lang"],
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
    if len(picked_videos) < 15:
        raise RuntimeError(f"第 3 类纯视觉视频不足：{len(picked_videos)} < 15")
    rows.extend(picked_videos)
    return rows


def prepare_pool_4(
    video_candidates: list[dict],
    media_dir: Path,
    model_dir: Path,
    tmp_dir: Path,
    rng: random.Random,
    used_video_keys: set[tuple[str, str]],
) -> list[dict]:
    """第 4 类（50 条）：从 #75 视频池按多语种抽样 50 段 15–60s 有人声视频并预处理 av + 16 kHz FLAC。"""
    cands = [
        r for r in video_candidates
        if 15.0 <= r["duration"] <= 60.0
        and r["lang"] in selfplay.TARGET_LANGS_18
        and (r["source_dir"], r["clip_id"]) not in used_video_keys
    ]
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in cands:
        by_lang[r["lang"]].append(r)
    available_langs = tuple(lang for lang in selfplay.TARGET_LANGS_18 if by_lang.get(lang))
    for lang in available_langs:
        rng.shuffle(by_lang[lang])

    av_dir = media_dir / "av_joint"
    picked = []
    cursors = {lang: 0 for lang in available_langs}
    while len(picked) < 50:
        progressed = False
        lang_order = list(available_langs)
        rng.shuffle(lang_order)
        for lang in lang_order:
            if len(picked) >= 50:
                break
            bucket = by_lang[lang]
            while cursors[lang] < len(bucket):
                cand = bucket[cursors[lang]]
                cursors[lang] += 1
                key = (cand["source_dir"], cand["clip_id"])
                if key in used_video_keys:
                    continue
                sid = f"p4-av-{len(picked):02d}"
                out_stem = av_dir / sid
                meta = _prepare_av_clip(
                    video_path = cand["video_path"],
                    audio_path = cand["audio_path"],
                    out_stem = out_stem,
                    model_dir = model_dir,
                    tmp_dir = tmp_dir,
                )
                if meta is None:
                    continue
                used_video_keys.add(key)
                picked.append({
                    "sample_id": sid,
                    "pool": 4,
                    "media_type": "av",
                    "lang": lang,
                    "source": cand["source"],
                    "source_dir": cand["source_dir"],
                    "clip_id": cand["clip_id"],
                    "duration_s": round(number = float(meta["duration"] or cand["duration"]), ndigits = 3),
                    "av_source_path": str(cand["video_path"]),
                    "audio_path": meta["audio_flac"],
                    "video_frames": meta["frames"],
                    "video_meta": {
                        "total_num_frames": meta["total_num_frames"],
                        "fps": meta["fps"],
                        "duration": meta["duration"],
                        "width": meta["width"],
                        "height": meta["height"],
                        "frames_indices": meta["frames_indices"],
                    },
                    "av_prep": {
                        "frames": meta["frames"],
                        "audio": meta["audio"],
                        "meta": str(out_stem.with_suffix(".json")),
                    },
                })
                progressed = True
                break
        if not progressed:
            break
    if len(picked) < 50:
        raise RuntimeError(f"第 4 类有声视频不足：{len(picked)} < 50")
    return picked


def prepare_pool_5(
    v2b_buckets_10: dict[str, list[dict]],
    video_candidates: list[dict],
    shard_dir: Path,
    media_dir: Path,
    model_dir: Path,
    tmp_dir: Path,
    rng: random.Random,
    used_v2b_ids: set[str],
    used_video_keys: set[tuple[str, str]],
) -> list[dict]:
    """第 5 类（50 条，严格限定 Aligner 原生 10 语种）：25 条 v2b 语音（8–30s）+ 25 条 #75 有声视频（20–120s）。"""
    langs10 = selfplay.ALIGNER_LANGS_10
    audio_rows = _select_and_extract_v2b(
        buckets = v2b_buckets_10,
        langs = langs10,
        count = 25,
        out_dir = media_dir / "ts_loc" / "audio",
        prefix = "p5-aud",
        shard_dir = shard_dir,
        rng = rng,
        used_v2b_ids = used_v2b_ids,
        min_dur = 8.0,
        max_dur = 30.0,
    )
    rows = [{**item, "pool": 5, "media_type": "audio", "source_kind": "v2b_ts"} for item in audio_rows]

    vid_cands = [
        r for r in video_candidates
        if 20.0 <= r["duration"] <= 120.0
        and r["lang"] in langs10
        and (r["source_dir"], r["clip_id"]) not in used_video_keys
    ]
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in vid_cands:
        by_lang[r["lang"]].append(r)
    for lang in langs10:
        rng.shuffle(by_lang[lang])

    av_dir = media_dir / "ts_loc" / "av"
    picked_av = []
    cursors = {lang: 0 for lang in langs10}
    while len(picked_av) < 25:
        progressed = False
        for lang in langs10:
            if len(picked_av) >= 25:
                break
            bucket = by_lang[lang]
            while cursors[lang] < len(bucket):
                cand = bucket[cursors[lang]]
                cursors[lang] += 1
                key = (cand["source_dir"], cand["clip_id"])
                if key in used_video_keys:
                    continue
                sid = f"p5-av-{len(picked_av):02d}"
                out_stem = av_dir / sid
                meta = _prepare_av_clip(
                    video_path = cand["video_path"],
                    audio_path = cand["audio_path"],
                    out_stem = out_stem,
                    model_dir = model_dir,
                    tmp_dir = tmp_dir,
                )
                if meta is None:
                    continue
                used_video_keys.add(key)
                picked_av.append({
                    "sample_id": sid,
                    "pool": 5,
                    "media_type": "av",
                    "source_kind": "v75_ts",
                    "lang": lang,
                    "source": cand["source"],
                    "source_dir": cand["source_dir"],
                    "clip_id": cand["clip_id"],
                    "duration_s": round(number = float(meta["duration"] or cand["duration"]), ndigits = 3),
                    "av_source_path": str(cand["video_path"]),
                    "audio_path": meta["audio_flac"],
                    "video_frames": meta["frames"],
                    "video_meta": {
                        "total_num_frames": meta["total_num_frames"],
                        "fps": meta["fps"],
                        "duration": meta["duration"],
                        "width": meta["width"],
                        "height": meta["height"],
                        "frames_indices": meta["frames_indices"],
                    },
                    "av_prep": {
                        "frames": meta["frames"],
                        "audio": meta["audio"],
                        "meta": str(out_stem.with_suffix(".json")),
                    },
                })
                progressed = True
                break
        if not progressed:
            break
    if len(picked_av) < 25:
        raise RuntimeError(f"第 5 类有声视频不足：{len(picked_av)} < 25")
    rows.extend(picked_av)
    return rows


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-root", required = True, type = Path, help = "T82 数据根目录（写 pools/ 与 media/）")
    parser.add_argument("--replay-dir", default = DEFAULT_REPLAY_DIR, type = Path)
    parser.add_argument("--v2b-manifest", default = DEFAULT_V2B_MANIFEST, type = Path)
    parser.add_argument("--v2b-shard-dir", default = DEFAULT_V2B_SHARD_DIR, type = Path)
    parser.add_argument("--video-base", default = DEFAULT_VIDEO_BASE, type = Path)
    parser.add_argument("--t72-makesense", default = DEFAULT_T72_MAKESENSE, type = Path)
    parser.add_argument("--t81-110", default = DEFAULT_T81_110, type = Path)
    parser.add_argument("--t81-55", default = DEFAULT_T81_55, type = Path)
    parser.add_argument("--envs-dir", default = DEFAULT_ENVS_DIR, type = Path)
    parser.add_argument("--model-dir", default = DEFAULT_MODEL_DIR, type = Path)
    parser.add_argument("--seed", default = selfplay.SEED, type = int)
    return parser.parse_args(args = argv)


def run_prepare(args: argparse.Namespace) -> dict:
    rng = random.Random(x = args.seed)
    pools_dir = Path(args.out_root) / "pools"
    media_dir = Path(args.out_root) / "media"
    tmp_dir = Path(args.out_root) / "tmp"
    pools_dir.mkdir(parents = True, exist_ok = True)
    media_dir.mkdir(parents = True, exist_ok = True)

    tts_info = detect_tts_coverage(envs_dir = args.envs_dir)
    tts_langs = tuple(tts_info["supported_langs"]) or selfplay.TARGET_LANGS_18
    exclusions = load_exclusions(
        t72_path = args.t72_makesense,
        t81_110_path = args.t81_110,
        t81_55_path = args.t81_55,
    )
    used_replay_ids: set[str] = set()
    used_v2b_ids: set[str] = set(exclusions["v2b_ids"])
    used_video_keys: set[tuple[str, str]] = set(exclusions["video_keys"])

    print("[1/5] 准备第 1 类文本与 STEM 元指令池（50 条）...", flush = True)
    pool1 = prepare_pool_1(replay_dir = args.replay_dir, rng = rng, used_replay_ids = used_replay_ids)
    write_jsonl(path = pools_dir / "pool_1_text.jsonl", rows = pool1)

    print("[2/5] 扫描 v2b 清单并准备第 2 类语音池（50 条）...", flush = True)
    v2b_18 = _collect_v2b_buckets(
        manifest_path = args.v2b_manifest,
        langs = set(selfplay.TARGET_LANGS_18),
        min_dur = 1.5,
        max_dur = 30.0,
        exclusions = exclusions,
    )
    pool2 = prepare_pool_2(
        replay_dir = args.replay_dir,
        v2b_buckets_18 = v2b_18,
        shard_dir = args.v2b_shard_dir,
        media_dir = media_dir,
        tts_langs = tts_langs,
        rng = rng,
        used_replay_ids = used_replay_ids,
        used_v2b_ids = used_v2b_ids,
    )
    write_jsonl(path = pools_dir / "pool_2_audio.jsonl", rows = pool2)

    print("[3/5] 准备第 3 类零泄漏裸图（35 张）+ 纯视觉视频（15 段）...", flush = True)
    video_cands = _collect_video_candidates(video_base = args.video_base, exclusions = exclusions)
    pool3 = prepare_pool_3(
        video_candidates = video_cands,
        media_dir = media_dir,
        rng = rng,
        used_video_keys = used_video_keys,
    )
    write_jsonl(path = pools_dir / "pool_3_vision.jsonl", rows = pool3)

    print("[4/5] 准备第 4 类有声视频音画联合池（50 段）...", flush = True)
    pool4 = prepare_pool_4(
        video_candidates = video_cands,
        media_dir = media_dir,
        model_dir = args.model_dir,
        tmp_dir = tmp_dir,
        rng = rng,
        used_video_keys = used_video_keys,
    )
    write_jsonl(path = pools_dir / "pool_4_av.jsonl", rows = pool4)

    print("[5/5] 准备第 5 类时间段定位池（50 条，严格限定 10 语种）...", flush = True)
    v2b_10 = {
        lang: [r for r in v2b_18.get(lang, []) if 8.0 <= float(r["duration_s"]) <= 30.0]
        for lang in selfplay.ALIGNER_LANGS_10
    }
    pool5 = prepare_pool_5(
        v2b_buckets_10 = v2b_10,
        video_candidates = video_cands,
        shard_dir = args.v2b_shard_dir,
        media_dir = media_dir,
        model_dir = args.model_dir,
        tmp_dir = tmp_dir,
        rng = rng,
        used_v2b_ids = used_v2b_ids,
        used_video_keys = used_video_keys,
    )
    write_jsonl(path = pools_dir / "pool_5_ts.jsonl", rows = pool5)

    all_rows = pool1 + pool2 + pool3 + pool4 + pool5
    write_jsonl(path = pools_dir / "pools_all.jsonl", rows = all_rows)
    summary = {
        "seed": args.seed,
        "total": len(all_rows),
        "counts": {
            "pool_1": len(pool1),
            "pool_2": len(pool2),
            "pool_3": len(pool3),
            "pool_4": len(pool4),
            "pool_5": len(pool5),
        },
        "tts_coverage": tts_info,
        "pool_langs": {
            f"pool_{pid}": dict(Counter(r.get("lang") for r in rows))
            for pid, rows in ((1, pool1), (2, pool2), (3, pool3), (4, pool4), (5, pool5))
        },
        "pool_3_image_sources": dict(Counter(r["image_source_tag"] for r in pool3 if r["media_type"] == "image")),
        "pool_5_allowed_langs": list(selfplay.ALIGNER_LANGS_10),
    }
    mm_media.write_json(path = pools_dir / "pools_summary.json", data = summary)
    print(json.dumps(obj = summary, ensure_ascii = False, indent = 2))
    return summary


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    run_prepare(args = args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
