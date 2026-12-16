"""任务 #88：纯音频自回放 CE 数据集与评测集打包、Colab 一键解包路径重写与完整性核验工具。

提供四个纯 CPU 子命令：
- pack：在本机将 #88 所需的纯音频训练题池、可选 v2b cpt 锚点音频池、多模态/音频评测集与 FLEURS 18 语种测试集
  打包为 4 份路径可移植的标准 .tar（全部使用相对路径，零 /mnt/virtualDisk 与 /mnt/f 硬编码），并写出 checksums.json。
- unpack：在 Colab 上按可选校验、安全解包、自动改写全部清单路径到当前机器绝对路径、100% 校验音频存在、抽样解码
  校验 16 kHz 波形、可选同步 #87 音频锚点模型代码（不污染 processor_config.json），并写出 unpack_summary.json。
- verify-local：在解包目录上执行纯 CPU 端到端加载核验（零宿主路径残留、100% 文件存在、mm_prepare.read_items 与
  run_eval.read_manifest 读取校验、可选临时目录试跑 prepare_t88.prepare_prompts）。
- verify-checksums：按 checksums.json 单独核验目录内全部或指定 tar 文件的大小、MD5 与 SHA-256。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import re
import shutil
import sys
import tarfile
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline.eval import makesense_ts, mm_media, mm_prepare, run_eval
from pipeline.opd import selfplay
from pipeline.opd.media import content_modalities
from pipeline.opd.selfplay import prepare_pools, prepare_t84, prepare_t88
from pipeline.opd.store import read_jsonl, write_jsonl

BUNDLE_NAMES = ("audio_pool", "cpt_pool", "eval_mm", "eval_fleurs")
DEFAULT_EVAL_BENCHES = ("makesense_ts", "speech_ifeval", "mmau", "ifeval")
FORBIDDEN_HOST_PREFIXES = ("/mnt/virtualDisk", "/mnt/f")
PACK_FORBIDDEN_PREFIXES = ("/mnt/virtualDisk", "/mnt/f", "/home/luoxiao")

DEFAULT_T84_ROUNDS = Path("/mnt/virtualDisk/data/T84/rounds")
DEFAULT_V2B_MANIFEST = "/mnt/virtualDisk/dataset/audio/qwen3.5-asr/v2/train/manifest-v2b.jsonl"
DEFAULT_V2B_SHARD_DIR = Path("/mnt/f/models/qwen3.5-asr/shards/v2b-e0")
DEFAULT_EVAL_PREP_ROOT = Path("/mnt/virtualDisk/tmp/T72/prep")
DEFAULT_FLEURS_DIR = Path("/mnt/virtualDisk/dataset/audio/qwen3.5-asr/fleurs")
REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_SYNC_FILES = ("audio_video_utils.py", "processing_qwen3_5_mllm.py")
HASH_CHUNK_BYTES = 4 * 1024 * 1024

_BUSINESS_TEXT_KEYS = frozenset({
    "source_transcript",
    "transcript",
    "original",
    "script",
    "question",
    "user_text",
    "window_text",
    "raw_window_text",
    "envelope_text",
    "causal_table_text",
    "teacher_content",
    "teacher_system",
    "system",
    "meta_prompt",
    "q",
})
_STRAY_PATH_KEY_RE = re.compile(pattern = r"(?:^|_)(?:path|file|source|dir|root)$")


def _utc_now_iso() -> str:
    return datetime.now(tz = timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_only(spec: str | None, default_all: bool = True) -> list[str]:
    if not spec:
        return list(BUNDLE_NAMES) if default_all else []
    selected: list[str] = []
    for raw in str(spec).split(","):
        token = raw.strip().lower()
        if not token:
            continue
        if token not in BUNDLE_NAMES:
            raise ValueError(f"未知的打包项：{token}，可选 {BUNDLE_NAMES}")
        if token not in selected:
            selected.append(token)
    return selected


def _parse_csv(spec: str) -> list[str]:
    return [tok.strip() for tok in str(spec or "").split(",") if tok.strip()]


def _tar_bytes_info(name: str, data: bytes, mtime: int | None = None) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name = name)
    info.size = len(data)
    info.mtime = int(time.time()) if mtime is None else int(mtime)
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def _add_bytes_to_tar(archive: tarfile.TarFile, arcname: str, data: bytes, mtime: int | None = None) -> None:
    info = _tar_bytes_info(name = arcname, data = data, mtime = mtime)
    archive.addfile(tarinfo = info, fileobj = io.BytesIO(initial_bytes = data))


def _add_json_to_tar(archive: tarfile.TarFile, arcname: str, obj, mtime: int | None = None) -> None:
    payload = (json.dumps(obj = obj, ensure_ascii = False, indent = 2) + "\n").encode(encoding = "utf-8")
    _add_bytes_to_tar(
        archive = archive,
        arcname = arcname,
        data = payload,
        mtime = mtime,
    )


def _add_jsonl_to_tar(archive: tarfile.TarFile, arcname: str, rows: list[dict], mtime: int | None = None) -> str:
    text = "".join(json.dumps(obj = row, ensure_ascii = False) + "\n" for row in rows)
    _add_bytes_to_tar(
        archive = archive,
        arcname = arcname,
        data = text.encode(encoding = "utf-8"),
        mtime = mtime,
    )
    return text


def _add_file_to_tar(archive: tarfile.TarFile, src_path: Path, arcname: str) -> int:
    stat = src_path.stat()
    info = tarfile.TarInfo(name = arcname)
    info.size = stat.st_size
    info.mtime = int(stat.st_mtime)
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    with open(file = src_path, mode = "rb") as handle:
        archive.addfile(tarinfo = info, fileobj = handle)
    return int(stat.st_size)


def _hash_file(path: Path) -> dict:
    md5_hash = hashlib.md5(usedforsecurity = False)
    sha256_hash = hashlib.sha256()
    size_bytes = 0
    with open(file = path, mode = "rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            size_bytes += len(chunk)
            md5_hash.update(chunk)
            sha256_hash.update(chunk)
    return {
        "size_bytes": size_bytes,
        "md5": md5_hash.hexdigest(),
        "sha256": sha256_hash.hexdigest(),
    }


def _find_forbidden_in_text(text: str, prefixes: tuple[str, ...] = FORBIDDEN_HOST_PREFIXES) -> list[str]:
    return [prefix for prefix in prefixes if prefix in text]


def _assert_no_forbidden_text(text: str, context: str, prefixes: tuple[str, ...] = FORBIDDEN_HOST_PREFIXES) -> None:
    hits = _find_forbidden_in_text(text = text, prefixes = prefixes)
    if hits:
        raise ValueError(f"{context} 检测到残留宿主路径前缀：{hits}")


def _write_json_atomic(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.with_name(name = path.name + ".tmp")
    tmp.write_text(
        data = json.dumps(obj = data, ensure_ascii = False, indent = 2) + "\n",
        encoding = "utf-8",
    )
    tmp.replace(target = path)


def _write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.with_name(name = path.name + ".tmp")
    text = "".join(json.dumps(obj = row, ensure_ascii = False) + "\n" for row in rows)
    tmp.write_text(data = text, encoding = "utf-8")
    tmp.replace(target = path)


def _classify_audio_pool_subdir(src_path: Path, row: dict) -> str:
    parent_name = src_path.parent.name
    source_kind = str(row.get("source_kind") or "")
    task_group = str(row.get("task_group") or "")
    if parent_name in ("tts", "pool2_tts") or source_kind.startswith("tts"):
        return "pool2_tts"
    if parent_name == "pool2_v2b" or source_kind == "v2b_real":
        return "pool2_v2b"
    if parent_name == "5a_audio" or task_group == "5A":
        return "5a_audio"
    if parent_name == "5b_audio" or task_group == "5B":
        return "5b_audio"
    clean_parent = re.sub(pattern = r"[^A-Za-z0-9_.-]", repl = "_", string = parent_name).strip("._")
    return clean_parent or "misc"


def _assign_audio_pool_rel_path(
    src_path: Path,
    row: dict,
    src_to_rel: dict[Path, str],
    rel_to_src: dict[str, Path],
) -> str:
    resolved = src_path.resolve()
    if resolved in src_to_rel:
        return src_to_rel[resolved]
    subdir = _classify_audio_pool_subdir(src_path = src_path, row = row)
    base_rel = f"media/{subdir}/{src_path.name}"
    candidate = base_rel
    if candidate in rel_to_src and rel_to_src[candidate] != resolved:
        digest = hashlib.sha256(data = str(resolved).encode(encoding = "utf-8")).hexdigest()[:8]
        candidate = f"media/{subdir}/{src_path.stem}_{digest}{src_path.suffix}"
    src_to_rel[resolved] = candidate
    rel_to_src[candidate] = resolved
    return candidate


def _rewrite_audio_pool_row(
    row: dict,
    src_to_rel: dict[Path, str],
    rel_to_src: dict[str, Path],
    base_dir: Path,
) -> dict:
    """将单条 T84 纯音频条目的音频路径改写为相对 audio_pool/ 的路径，并清理无关绝对路径残留。"""
    student_content = row.get("student_content") or []
    modalities = content_modalities(content = student_content)
    if modalities != {"audio"}:
        raise ValueError(f"{row.get('sample_id')} 声明 modality = audio，但 student_content 模态为 {sorted(modalities)}")

    copied = dict(row)
    exact_rewrites: dict[str, str] = {}
    new_content: list[dict] = []
    primary_rel: str | None = None

    for part in student_content:
        part_copy = dict(part)
        if part_copy.get("type") == "audio":
            raw_p = str(part_copy.get("path") or "")
            if not raw_p:
                raise ValueError(f"{row.get('sample_id')} 缺少音频路径")
            src = Path(raw_p)
            if not src.is_absolute():
                src = (base_dir / src).resolve()
            if not src.is_file():
                raise FileNotFoundError(f"音频文件不存在：{src}（sample_id = {row.get('sample_id')}）")
            rel = _assign_audio_pool_rel_path(
                src_path = src,
                row = row,
                src_to_rel = src_to_rel,
                rel_to_src = rel_to_src,
            )
            exact_rewrites[raw_p] = rel
            exact_rewrites[str(src)] = rel
            part_copy["path"] = rel
            if primary_rel is None:
                primary_rel = rel
        new_content.append(part_copy)
    copied["student_content"] = new_content

    if copied.get("audio_path"):
        raw_ap = str(copied["audio_path"])
        if raw_ap in exact_rewrites:
            copied["audio_path"] = exact_rewrites[raw_ap]
        else:
            ap_src = Path(raw_ap)
            if not ap_src.is_absolute():
                ap_src = (base_dir / ap_src).resolve()
            if ap_src.is_file():
                rel = _assign_audio_pool_rel_path(
                    src_path = ap_src,
                    row = row,
                    src_to_rel = src_to_rel,
                    rel_to_src = rel_to_src,
                )
                exact_rewrites[raw_ap] = rel
                exact_rewrites[str(ap_src)] = rel
                copied["audio_path"] = rel
            elif primary_rel is not None:
                copied["audio_path"] = primary_rel

    # 改写其他与音频对应的绝对路径字段，剔除无关的宿主路径字段残留
    for key in list(copied.keys()):
        if key in ("student_content", "audio_path") or key in _BUSINESS_TEXT_KEYS:
            continue
        val = copied[key]
        if isinstance(val, str):
            if val in exact_rewrites:
                copied[key] = exact_rewrites[val]
            elif any(prefix in val for prefix in PACK_FORBIDDEN_PREFIXES):
                if _STRAY_PATH_KEY_RE.search(string = key) is not None or Path(val).is_absolute():
                    del copied[key]
            elif Path(val).is_absolute() and _STRAY_PATH_KEY_RE.search(string = key) is not None:
                del copied[key]

    return copied


def pack_audio_pool(
    t84_rounds: Path,
    out_dir: Path,
    overwrite: bool = False,
) -> dict:
    """打包 T84 全部纯音频条目与去重原始音频文件到 t88-audio-pool.tar。"""
    t84_rounds = Path(t84_rounds)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    tar_path = out_dir / "t88-audio-pool.tar"

    if tar_path.is_file() and not overwrite:
        return _inspect_existing_tar(
            tar_path = tar_path,
            bundle_type = "t88_audio_pool",
            meta_member = "audio_pool/bundle_meta.json",
        )

    if t84_rounds.is_file():
        manifest_pairs = [("round_01", t84_rounds)]
    else:
        found = sorted(t84_rounds.glob(pattern = "round_*/manifest.jsonl"))
        if not found and (t84_rounds / "manifest.jsonl").is_file():
            found = [t84_rounds / "manifest.jsonl"]
        if not found:
            raise FileNotFoundError(f"在 {t84_rounds} 下找不到 round_*/manifest.jsonl 或 manifest.jsonl")
        manifest_pairs = [
            (p.parent.name if p.parent != t84_rounds else "round_01", p)
            for p in found
        ]

    src_to_rel: dict[Path, str] = {}
    rel_to_src: dict[str, Path] = {}
    round_rows: dict[str, list[dict]] = {}
    skipped_non_audio: Counter = Counter()
    total_rows = 0

    for round_name, mpath in manifest_pairs:
        raw_rows = read_jsonl(path = mpath)
        kept: list[dict] = []
        for row in raw_rows:
            modality = str(row.get("modality") or "")
            if modality != "audio":
                skipped_non_audio[modality or "missing"] += 1
                continue
            rewritten = _rewrite_audio_pool_row(
                row = row,
                src_to_rel = src_to_rel,
                rel_to_src = rel_to_src,
                base_dir = mpath.parent,
            )
            kept.append(rewritten)
        round_rows[round_name] = kept
        total_rows += len(kept)

    if total_rows == 0:
        raise ValueError(f"{t84_rounds} 中没有任何 modality == 'audio' 的样本")

    by_subdir: Counter = Counter()
    for rel in rel_to_src:
        parts = rel.split("/")
        by_subdir[parts[1] if len(parts) >= 3 else "misc"] += 1

    tmp_tar = tar_path.with_name(name = tar_path.name + ".tmp")
    mtime = int(time.time())
    audio_bytes = 0
    file_count = 0

    try:
        with tarfile.open(name = tmp_tar, mode = "w") as archive:
            for round_name in sorted(round_rows):
                text = _add_jsonl_to_tar(
                    archive = archive,
                    arcname = f"audio_pool/rounds/{round_name}/manifest.jsonl",
                    rows = round_rows[round_name],
                    mtime = mtime,
                )
                _assert_no_forbidden_text(
                    text = text,
                    context = f"audio_pool/rounds/{round_name}/manifest.jsonl",
                    prefixes = PACK_FORBIDDEN_PREFIXES,
                )
                file_count += 1

            for rel in sorted(rel_to_src):
                src = rel_to_src[rel]
                audio_bytes += _add_file_to_tar(
                    archive = archive,
                    src_path = src,
                    arcname = f"audio_pool/{rel}",
                )
                file_count += 1

            bundle_meta = {
                "bundle_type": "t88_audio_pool",
                "relative_prefix": "audio_pool",
                "rounds": sorted(round_rows),
                "total_rows": total_rows,
                "skipped_non_audio": dict(sorted(skipped_non_audio.items())),
                "unique_audio_files": len(rel_to_src),
                "audio_bytes": audio_bytes,
                "by_subdir": dict(sorted(by_subdir.items())),
                "created_at": _utc_now_iso(),
            }
            _add_json_to_tar(
                archive = archive,
                arcname = "audio_pool/bundle_meta.json",
                obj = bundle_meta,
                mtime = mtime,
            )
            file_count += 1
        tmp_tar.replace(target = tar_path)
    finally:
        tmp_tar.unlink(missing_ok = True)

    hashes = _hash_file(path = tar_path)
    return {
        "bundle_type": "t88_audio_pool",
        "filename": tar_path.name,
        "file_count": file_count,
        "created_at": bundle_meta["created_at"],
        "meta": bundle_meta,
        **hashes,
    }


def _fast_extract_lang(line: str, target_set: set[str] | None = None) -> str | None:
    """用纯字符串定位从 JSONL 原始行快速提取 lang 字段，避免对数百万行逐条 json.loads。"""
    pos = 0
    first_val: str | None = None
    while True:
        key_idx = line.find('"lang"', pos)
        if key_idx < 0:
            return first_val
        colon_idx = line.find(":", key_idx + 6)
        if colon_idx < 0:
            return first_val
        quote_start = line.find('"', colon_idx + 1)
        if quote_start < 0:
            return first_val
        quote_end = line.find('"', quote_start + 1)
        if quote_end < 0:
            return first_val
        val = line[quote_start + 1 : quote_end]
        if first_val is None:
            first_val = val
        if target_set is None or val in target_set:
            return val
        pos = quote_end + 1


def _collect_t88_cpt_exclusions(
    t84_rounds: Path | None,
    t72_path: Path | None,
    t81_110_path: Path | None,
    t81_55_path: Path | None,
    t82_pools_path: Path | None,
    t86_pools_path: Path | None,
    t86_400_pools_path: Path | None,
) -> tuple[dict, dict]:
    """合并 T72(makesense_ts)、T81、T82、T86、T86_400 与 T84 全部已用样本 ID，返回 (exclusions, stats)。"""
    excl: dict = {
        "t72_uids": set(),
        "v2b_ids": set(),
        "video_keys": set(),
        "clip_ids": set(),
    }
    stats: dict[str, int] = {}

    if t72_path is not None and Path(t72_path).is_file():
        before = len(excl["t72_uids"])
        for row in read_jsonl(path = Path(t72_path)):
            q = row.get("q") or {}
            uid = str(q.get("uid") or "")
            if uid:
                excl["t72_uids"].add(uid)
                excl["t72_uids"].add(prepare_pools.safe_id(text = uid))
        stats["t72_makesense_uids"] = len(excl["t72_uids"]) - before
    else:
        stats["t72_makesense_uids"] = 0

    def _absorb_v2b_rows(rows: list[dict], stat_key: str) -> None:
        before = len(excl["v2b_ids"])
        for row in rows:
            for key in ("v2b_sample_id", "source_sample_id", "sample_id", "utt_id", "source_id"):
                val = row.get(key)
                if not val:
                    continue
                sval = str(val)
                excl["v2b_ids"].add(sval)
                match = makesense_ts.SAMPLE_ID.search(string = f'"sample_id": "{sval}"')
                if match is not None:
                    excl["t72_uids"].add(match.group(2))
        stats[stat_key] = len(excl["v2b_ids"]) - before

    for stat_key, path in (
        ("t81_110_ids", t81_110_path),
        ("t81_55_ids", t81_55_path),
        ("t82_ids", t82_pools_path),
        ("t86_ids", t86_pools_path),
        ("t86_400_ids", t86_400_pools_path),
    ):
        if path is not None and Path(path).is_file():
            _absorb_v2b_rows(rows = read_jsonl(path = Path(path)), stat_key = stat_key)
        else:
            stats[stat_key] = 0

    if t84_rounds is not None and Path(t84_rounds).exists():
        t84_rows = prepare_t88._load_t84_round_rows(source = Path(t84_rounds))
        _absorb_v2b_rows(rows = t84_rows, stat_key = "t84_ids")
    else:
        stats["t84_ids"] = 0

    stats["total_excluded_v2b_ids"] = len(excl["v2b_ids"])
    stats["total_excluded_t72_uids"] = len(excl["t72_uids"])
    return excl, stats


def _is_valid_cpt_v2b_row(row: dict, target_langs: set[str], exclusions: dict) -> tuple[bool, str | None]:
    if row.get("holdout"):
        return False, "holdout"
    lang = str(row.get("lang") or "")
    if lang not in target_langs:
        return False, "non_target_lang"
    if str(row.get("mode") or "") == "nonspeech":
        return False, "nonspeech"
    orig = str(row.get("original") or "").strip()
    if not orig:
        return False, "empty_transcript"
    dur = float(row.get("duration_s") or 0.0)
    if dur < 1.0:
        return False, "too_short"
    if prepare_pools.is_excluded_v2b(row = row, exclusions = exclusions):
        return False, "excluded"
    return True, None


def _stream_v2b_reservoir_candidates(
    v2b_manifest: Path,
    target_langs: tuple[str, ...],
    cap_per_lang: int,
    exclusions: dict,
    seed: int,
) -> tuple[dict[str, list[dict]], dict]:
    """流式扫描大型 v2b 清单：按语言做低内存蓄水池抽样，显著减少 json.loads 调用次数。"""
    target_set = set(target_langs)
    reservoir: dict[str, list[dict]] = {lang: [] for lang in target_langs}
    seen_per_lang: Counter = Counter()
    skipped: Counter = Counter()
    rng = random.Random(x = seed)
    lines_scanned = 0
    json_parsed = 0

    with open(file = v2b_manifest, mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            lines_scanned += 1
            lang = _fast_extract_lang(line = line, target_set = target_set)
            if lang not in target_set:
                skipped["non_target_lang"] += 1
                continue
            if '"holdout": true' in line or '"holdout":true' in line:
                skipped["holdout"] += 1
                continue
            if '"mode": "nonspeech"' in line or '"mode":"nonspeech"' in line:
                skipped["nonspeech"] += 1
                continue
            if '"original": ""' in line or '"original":""' in line:
                skipped["empty_transcript"] += 1
                continue

            seen_per_lang[lang] += 1
            bucket = reservoir[lang]
            if len(bucket) < cap_per_lang:
                json_parsed += 1
                row = json.loads(s = line)
                ok, reason = _is_valid_cpt_v2b_row(
                    row = row,
                    target_langs = target_set,
                    exclusions = exclusions,
                )
                if not ok:
                    skipped[reason or "invalid"] += 1
                    continue
                bucket.append(row)
            else:
                slot = rng.randrange(start = seen_per_lang[lang])
                if slot < cap_per_lang:
                    json_parsed += 1
                    row = json.loads(s = line)
                    ok, reason = _is_valid_cpt_v2b_row(
                        row = row,
                        target_langs = target_set,
                        exclusions = exclusions,
                    )
                    if not ok:
                        skipped[reason or "invalid"] += 1
                        continue
                    bucket[slot] = row

    scan_stats = {
        "lines_scanned": lines_scanned,
        "json_parsed": json_parsed,
        "candidates_per_lang": {lang: len(reservoir[lang]) for lang in target_langs if reservoir[lang]},
        "skipped_counts": dict(sorted(skipped.items())),
    }
    return reservoir, scan_stats


def pack_cpt_pool(
    v2b_manifest: Path,
    v2b_shard_dir: Path | None,
    out_dir: Path,
    cpt_count: int = 512,
    t84_rounds: Path | None = None,
    t72_path: Path | None = None,
    t81_110_path: Path | None = prepare_pools.DEFAULT_T81_110,
    t81_55_path: Path | None = prepare_pools.DEFAULT_T81_55,
    t82_pools_path: Path | None = prepare_t84.DEFAULT_T82_POOLS,
    t86_pools_path: Path | None = prepare_t84.DEFAULT_T86_POOLS,
    t86_400_pools_path: Path | None = prepare_t84.DEFAULT_T86_400_POOLS,
    seed: int = 88,
    overwrite: bool = False,
) -> dict:
    """从 v2b 按 18 语种均衡抽取零重合纯音频，解出 16 kHz 单声道 FLAC 并打包为 t88-cpt-pool-<N>.tar。"""
    v2b_manifest = Path(v2b_manifest)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    expected_tar = out_dir / f"t88-cpt-pool-{int(cpt_count)}.tar"
    if expected_tar.is_file() and not overwrite:
        return _inspect_existing_tar(
            tar_path = expected_tar,
            bundle_type = "t88_cpt_pool",
            meta_member = "cpt_pool/bundle_meta.json",
        )

    if not v2b_manifest.is_file():
        raise FileNotFoundError(f"v2b 清单不存在：{v2b_manifest}")

    exclusions, excl_stats = _collect_t88_cpt_exclusions(
        t84_rounds = t84_rounds,
        t72_path = t72_path,
        t81_110_path = t81_110_path,
        t81_55_path = t81_55_path,
        t82_pools_path = t82_pools_path,
        t86_pools_path = t86_pools_path,
        t86_400_pools_path = t86_400_pools_path,
    )

    target_langs = selfplay.TARGET_LANGS_18
    cap_per_lang = max(64, (int(cpt_count) // len(target_langs) + 1) * 4)
    reservoir, scan_stats = _stream_v2b_reservoir_candidates(
        v2b_manifest = v2b_manifest,
        target_langs = target_langs,
        cap_per_lang = cap_per_lang,
        exclusions = exclusions,
        seed = seed,
    )

    manifest_base = v2b_manifest.parent
    needed_paths: set[str] = set()
    for lang in target_langs:
        for row in reservoir[lang]:
            raw_ap = str(row.get("audio_path") or "")
            if not raw_ap:
                continue
            cand = Path(raw_ap)
            if not cand.is_absolute():
                cand = manifest_base / cand
            if not cand.is_file():
                needed_paths.add(raw_ap)

    shard_entries: dict[str, tuple[int, int, int]] = {}
    shard_names: list[str] = []
    shard_dir_path = Path(v2b_shard_dir) if v2b_shard_dir is not None else Path()
    if needed_paths and v2b_shard_dir is not None and (shard_dir_path / "index.tsv.gz").is_file():
        shard_entries = prepare_pools._lookup_shard_entries(
            needed_paths = needed_paths,
            shard_dir = shard_dir_path,
        )
        shard_names = prepare_pools._load_shard_names(shard_dir = shard_dir_path)

    rng = random.Random(x = seed + 17)
    active_langs = [lang for lang in target_langs if reservoir[lang]]
    for lang in active_langs:
        rng.shuffle(x = reservoir[lang])

    cpt_rows: list[dict] = []
    used_sids: set[str] = set()
    used_fnames: set[str] = set()
    by_lang: Counter = Counter()
    unpack_failed = 0
    total_duration_s = 0.0

    with tempfile.TemporaryDirectory(prefix = "t88_cpt_stage_", dir = str(out_dir)) as stage_tmp:
        stage_audio = Path(stage_tmp) / "audio"
        stage_audio.mkdir(parents = True, exist_ok = True)
        cursors = {lang: 0 for lang in active_langs}

        while len(cpt_rows) < cpt_count:
            progressed = False
            for lang in active_langs:
                if len(cpt_rows) >= cpt_count:
                    break
                bucket = reservoir[lang]
                while cursors[lang] < len(bucket):
                    row = bucket[cursors[lang]]
                    cursors[lang] += 1
                    sid = str(row.get("sample_id") or "")
                    if not sid or sid in used_sids:
                        continue

                    raw_ap = str(row.get("audio_path") or "")
                    row_for_unpack = row
                    if raw_ap and not Path(raw_ap).is_absolute():
                        rel_cand = manifest_base / raw_ap
                        if rel_cand.is_file():
                            row_for_unpack = {**row, "audio_path": str(rel_cand)}

                    safe_stem = prepare_pools.safe_id(text = sid)
                    fname = f"{safe_stem}.flac"
                    if fname in used_fnames:
                        digest = hashlib.sha256(data = sid.encode(encoding = "utf-8")).hexdigest()[:8]
                        fname = f"{safe_stem}_{digest}.flac"
                    out_flac = stage_audio / fname

                    actual_dur = prepare_pools._unpack_v2b_to_flac(
                        row = row_for_unpack,
                        out_path = out_flac,
                        shard_entries = shard_entries,
                        shard_names = shard_names,
                        shard_dir = shard_dir_path,
                    )
                    if actual_dur is None:
                        out_flac.unlink(missing_ok = True)
                        unpack_failed += 1
                        continue

                    used_sids.add(sid)
                    used_fnames.add(fname)
                    by_lang[lang] += 1
                    total_duration_s += actual_dur
                    orig = str(row.get("original") or "").strip()
                    script = str(row.get("script") or orig).strip()
                    cpt_rows.append({
                        "sample_id": sid,
                        "audio_path": f"audio/{fname}",
                        "lang": lang,
                        "duration_s": actual_dur,
                        "original": orig,
                        "script": script,
                        "source": row.get("source"),
                        "source_license": row.get("source_license"),
                    })
                    progressed = True
                    break
            if not progressed:
                break

        if len(cpt_rows) < cpt_count:
            raise RuntimeError(
                f"v2b cpt 音频池抽取数量不足：{len(cpt_rows)} < {cpt_count}"
                f"（候选语言分布：{scan_stats['candidates_per_lang']}，解包失败：{unpack_failed}）",
            )

        tar_path = out_dir / f"t88-cpt-pool-{len(cpt_rows)}.tar"
        tmp_tar = tar_path.with_name(name = tar_path.name + ".tmp")
        mtime = int(time.time())
        audio_bytes = 0
        file_count = 0

        try:
            with tarfile.open(name = tmp_tar, mode = "w") as archive:
                manifest_text = _add_jsonl_to_tar(
                    archive = archive,
                    arcname = "cpt_pool/manifest.jsonl",
                    rows = cpt_rows,
                    mtime = mtime,
                )
                _assert_no_forbidden_text(
                    text = manifest_text,
                    context = "cpt_pool/manifest.jsonl",
                    prefixes = PACK_FORBIDDEN_PREFIXES,
                )
                file_count += 1

                for row in cpt_rows:
                    rel_audio = row["audio_path"]
                    fname = Path(rel_audio).name
                    audio_bytes += _add_file_to_tar(
                        archive = archive,
                        src_path = stage_audio / fname,
                        arcname = f"cpt_pool/{rel_audio}",
                    )
                    file_count += 1

                bundle_meta = {
                    "bundle_type": "t88_cpt_pool",
                    "relative_prefix": "cpt_pool",
                    "total_rows": len(cpt_rows),
                    "total_duration_s": round(number = total_duration_s, ndigits = 3),
                    "audio_bytes": audio_bytes,
                    "by_lang": dict(sorted(by_lang.items())),
                    "exclusions": excl_stats,
                    "scan_stats": {
                        "lines_scanned": scan_stats["lines_scanned"],
                        "json_parsed": scan_stats["json_parsed"],
                        "unpack_failed": unpack_failed,
                        "skipped_counts": scan_stats["skipped_counts"],
                    },
                    "seed": int(seed),
                    "created_at": _utc_now_iso(),
                }
                _add_json_to_tar(
                    archive = archive,
                    arcname = "cpt_pool/bundle_meta.json",
                    obj = bundle_meta,
                    mtime = mtime,
                )
                file_count += 1
            tmp_tar.replace(target = tar_path)
        finally:
            tmp_tar.unlink(missing_ok = True)

    hashes = _hash_file(path = tar_path)
    return {
        "bundle_type": "t88_cpt_pool",
        "filename": tar_path.name,
        "file_count": file_count,
        "created_at": bundle_meta["created_at"],
        "meta": bundle_meta,
        **hashes,
    }


def _eval_prep_rel_path(src_path: Path, eval_prep_root: Path, bench: str, rel_to_src: dict[str, Path]) -> str:
    resolved = src_path.resolve()
    root_resolved = eval_prep_root.resolve()
    bench_resolved = (eval_prep_root / bench).resolve()
    try:
        rel = resolved.relative_to(root_resolved).as_posix()
    except ValueError:
        try:
            rel = f"{bench}/{resolved.relative_to(bench_resolved).as_posix()}"
        except ValueError:
            rel = f"{bench}/audio/{src_path.name}"
    if rel in rel_to_src and rel_to_src[rel] != resolved:
        digest = hashlib.sha256(data = str(resolved).encode(encoding = "utf-8")).hexdigest()[:8]
        p = Path(rel)
        rel = (p.parent / f"{p.stem}_{digest}{p.suffix}").as_posix()
    rel_to_src[rel] = resolved
    return rel


def _sanitize_done_json(raw_obj: dict) -> dict:
    """保留 done.json 的基础完成元数据，剔除绑定本机路径的 config 字段以避免宿主路径残留。"""
    clean = {
        key: val
        for key, val in raw_obj.items()
        if key != "config"
    }
    clean["bundled"] = True
    return clean


def pack_eval_mm(
    eval_prep_root: Path,
    benches: list[str],
    out_dir: Path,
    overwrite: bool = False,
) -> dict:
    """打包多模态/音频评测集准备目录（items.jsonl、audio 与元数据）到 t88-eval-mm.tar。"""
    eval_prep_root = Path(eval_prep_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    tar_path = out_dir / "t88-eval-mm.tar"

    if tar_path.is_file() and not overwrite:
        return _inspect_existing_tar(
            tar_path = tar_path,
            bundle_type = "t88_eval_mm",
            meta_member = "eval/prep/bundle_meta.json",
        )

    if not benches:
        raise ValueError("eval_mm 评测集列表不能为空")

    bench_items: dict[str, list[dict]] = {}
    bench_meta_files: dict[str, list[tuple[str, bytes]]] = {}
    rel_to_src: dict[str, Path] = {}
    bench_stats: dict[str, dict] = {}
    total_items = 0

    for bench in benches:
        bench_dir = eval_prep_root / bench
        items_path = bench_dir / "items.jsonl"
        if not items_path.is_file():
            raise FileNotFoundError(f"评测集 {bench} 缺少 {items_path}")

        raw_items = read_jsonl(path = items_path)
        rewritten_items: list[dict] = []
        bench_audio_rels: set[str] = set()

        for item in raw_items:
            item_copy = json.loads(s = json.dumps(obj = item, ensure_ascii = False))
            media = item_copy.get("media") or {}
            if isinstance(media, dict):
                audio_obj = media.get("audio")
                if isinstance(audio_obj, dict) and audio_obj.get("path"):
                    src = Path(str(audio_obj["path"]))
                    if not src.is_absolute():
                        src = (eval_prep_root / src).resolve()
                    if not src.is_file():
                        raise FileNotFoundError(f"评测音频不存在：{src}（bench = {bench}, id = {item_copy.get('id')}）")
                    rel = _eval_prep_rel_path(
                        src_path = src,
                        eval_prep_root = eval_prep_root,
                        bench = bench,
                        rel_to_src = rel_to_src,
                    )
                    audio_obj["path"] = rel
                    bench_audio_rels.add(rel)

                if isinstance(media.get("images"), list):
                    for img in media["images"]:
                        if isinstance(img, dict) and img.get("path"):
                            src = Path(str(img["path"]))
                            if not src.is_absolute():
                                src = (eval_prep_root / src).resolve()
                            if not src.is_file():
                                raise FileNotFoundError(f"评测图片不存在：{src}")
                            img["path"] = _eval_prep_rel_path(
                                src_path = src,
                                eval_prep_root = eval_prep_root,
                                bench = bench,
                                rel_to_src = rel_to_src,
                            )

                if isinstance(media.get("images_by_number"), dict):
                    for img in media["images_by_number"].values():
                        if isinstance(img, dict) and img.get("path"):
                            src = Path(str(img["path"]))
                            if not src.is_absolute():
                                src = (eval_prep_root / src).resolve()
                            if not src.is_file():
                                raise FileNotFoundError(f"评测图片不存在：{src}")
                            img["path"] = _eval_prep_rel_path(
                                src_path = src,
                                eval_prep_root = eval_prep_root,
                                bench = bench,
                                rel_to_src = rel_to_src,
                            )

            meta = item_copy.get("meta")
            if isinstance(meta, dict) and isinstance(meta.get("audio_source"), str):
                if Path(meta["audio_source"]).is_absolute():
                    meta["audio_source"] = Path(meta["audio_source"]).name

            rewritten_items.append(item_copy)

        bench_items[bench] = rewritten_items
        total_items += len(rewritten_items)
        bench_audio_bytes = sum(rel_to_src[rel].stat().st_size for rel in bench_audio_rels)
        bench_stats[bench] = {
            "items": len(rewritten_items),
            "audio_files": len(bench_audio_rels),
            "audio_bytes": bench_audio_bytes,
        }

        extra_meta: list[tuple[str, bytes]] = []
        for entry in sorted(bench_dir.iterdir()):
            if not entry.is_file() or entry.name == "items.jsonl" or not entry.name.endswith(".json"):
                continue
            if entry.name == mm_prepare.DONE:
                sanitized = _sanitize_done_json(raw_obj = json.loads(s = entry.read_text(encoding = "utf-8")))
                payload = (json.dumps(obj = sanitized, ensure_ascii = False, indent = 2) + "\n").encode(encoding = "utf-8")
            else:
                raw_text = entry.read_text(encoding = "utf-8")
                _assert_no_forbidden_text(
                    text = raw_text,
                    context = f"eval/prep/{bench}/{entry.name}",
                    prefixes = PACK_FORBIDDEN_PREFIXES,
                )
                payload = raw_text.encode(encoding = "utf-8")
            extra_meta.append((entry.name, payload))
        bench_meta_files[bench] = extra_meta

    tmp_tar = tar_path.with_name(name = tar_path.name + ".tmp")
    mtime = int(time.time())
    total_audio_bytes = 0
    file_count = 0

    try:
        with tarfile.open(name = tmp_tar, mode = "w") as archive:
            for bench in benches:
                items_text = _add_jsonl_to_tar(
                    archive = archive,
                    arcname = f"eval/prep/{bench}/items.jsonl",
                    rows = bench_items[bench],
                    mtime = mtime,
                )
                _assert_no_forbidden_text(
                    text = items_text,
                    context = f"eval/prep/{bench}/items.jsonl",
                    prefixes = PACK_FORBIDDEN_PREFIXES,
                )
                file_count += 1
                for fname, payload in bench_meta_files[bench]:
                    _add_bytes_to_tar(
                        archive = archive,
                        arcname = f"eval/prep/{bench}/{fname}",
                        data = payload,
                        mtime = mtime,
                    )
                    file_count += 1

            for rel in sorted(rel_to_src):
                total_audio_bytes += _add_file_to_tar(
                    archive = archive,
                    src_path = rel_to_src[rel],
                    arcname = f"eval/prep/{rel}",
                )
                file_count += 1

            bundle_meta = {
                "bundle_type": "t88_eval_mm",
                "relative_prefix": "eval/prep",
                "benches": list(benches),
                "bench_stats": bench_stats,
                "total_items": total_items,
                "total_audio_files": len(rel_to_src),
                "total_audio_bytes": total_audio_bytes,
                "created_at": _utc_now_iso(),
            }
            _add_json_to_tar(
                archive = archive,
                arcname = "eval/prep/bundle_meta.json",
                obj = bundle_meta,
                mtime = mtime,
            )
            file_count += 1
        tmp_tar.replace(target = tar_path)
    finally:
        tmp_tar.unlink(missing_ok = True)

    hashes = _hash_file(path = tar_path)
    return {
        "bundle_type": "t88_eval_mm",
        "filename": tar_path.name,
        "file_count": file_count,
        "created_at": bundle_meta["created_at"],
        "meta": bundle_meta,
        **hashes,
    }


def pack_eval_fleurs(
    fleurs_dir: Path,
    out_dir: Path,
    langs: tuple[str, ...] = selfplay.TARGET_LANGS_18,
    overwrite: bool = False,
) -> dict:
    """打包 FLEURS 18 语种测试清单与对应 FLAC 音频到 t88-eval-fleurs-test.tar。"""
    fleurs_dir = Path(fleurs_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    tar_path = out_dir / "t88-eval-fleurs-test.tar"

    if tar_path.is_file() and not overwrite:
        return _inspect_existing_tar(
            tar_path = tar_path,
            bundle_type = "t88_eval_fleurs",
            meta_member = "eval/fleurs/bundle_meta.json",
        )

    fleurs_root_resolved = fleurs_dir.resolve()
    lang_rows: dict[str, list[dict]] = {}
    rel_to_src: dict[str, Path] = {}
    by_lang: dict[str, int] = {}

    for lang in langs:
        manifest_path = fleurs_dir / lang / "test.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"FLEURS 缺少语种 {lang} 的测试清单：{manifest_path}")
        raw_rows = read_jsonl(path = manifest_path)
        cleaned_rows: list[dict] = []
        for row in raw_rows:
            row_copy = dict(row)
            raw_ap = str(row_copy.get("audio_path") or "")
            if not raw_ap:
                raise ValueError(f"FLEURS {lang}/test.jsonl 存在空 audio_path：{row_copy.get('sample_id')}")
            cand = Path(raw_ap)
            if cand.is_absolute():
                src = cand.resolve()
                try:
                    rel = src.relative_to(fleurs_root_resolved).as_posix()
                except ValueError as err:
                    raise ValueError(f"FLEURS 音频 {src} 不在 {fleurs_dir} 之下") from err
            else:
                rel = Path(raw_ap).as_posix()
                src = (fleurs_dir / raw_ap).resolve()
            if not src.is_file():
                raise FileNotFoundError(f"FLEURS 音频不存在：{src}（lang = {lang}）")
            row_copy["audio_path"] = rel
            rel_to_src[rel] = src
            cleaned_rows.append(row_copy)
        lang_rows[lang] = cleaned_rows
        by_lang[lang] = len(cleaned_rows)

    summary_path = fleurs_dir / "summary.json"
    summary_bytes: bytes | None = None
    if summary_path.is_file():
        summary_text = summary_path.read_text(encoding = "utf-8")
        _assert_no_forbidden_text(
            text = summary_text,
            context = "eval/fleurs/summary.json",
            prefixes = PACK_FORBIDDEN_PREFIXES,
        )
        summary_bytes = summary_text.encode(encoding = "utf-8")

    tmp_tar = tar_path.with_name(name = tar_path.name + ".tmp")
    mtime = int(time.time())
    total_audio_bytes = 0
    file_count = 0

    try:
        with tarfile.open(name = tmp_tar, mode = "w") as archive:
            for lang in langs:
                text = _add_jsonl_to_tar(
                    archive = archive,
                    arcname = f"eval/fleurs/{lang}/test.jsonl",
                    rows = lang_rows[lang],
                    mtime = mtime,
                )
                _assert_no_forbidden_text(
                    text = text,
                    context = f"eval/fleurs/{lang}/test.jsonl",
                    prefixes = PACK_FORBIDDEN_PREFIXES,
                )
                file_count += 1

            if summary_bytes is not None:
                _add_bytes_to_tar(
                    archive = archive,
                    arcname = "eval/fleurs/summary.json",
                    data = summary_bytes,
                    mtime = mtime,
                )
                file_count += 1

            for rel in sorted(rel_to_src):
                total_audio_bytes += _add_file_to_tar(
                    archive = archive,
                    src_path = rel_to_src[rel],
                    arcname = f"eval/fleurs/{rel}",
                )
                file_count += 1

            bundle_meta = {
                "bundle_type": "t88_eval_fleurs",
                "relative_prefix": "eval/fleurs",
                "langs": list(langs),
                "by_lang": by_lang,
                "total_items": sum(by_lang.values()),
                "total_audio_files": len(rel_to_src),
                "total_audio_bytes": total_audio_bytes,
                "has_summary_json": summary_bytes is not None,
                "created_at": _utc_now_iso(),
            }
            _add_json_to_tar(
                archive = archive,
                arcname = "eval/fleurs/bundle_meta.json",
                obj = bundle_meta,
                mtime = mtime,
            )
            file_count += 1
        tmp_tar.replace(target = tar_path)
    finally:
        tmp_tar.unlink(missing_ok = True)

    hashes = _hash_file(path = tar_path)
    return {
        "bundle_type": "t88_eval_fleurs",
        "filename": tar_path.name,
        "file_count": file_count,
        "created_at": bundle_meta["created_at"],
        "meta": bundle_meta,
        **hashes,
    }


def _inspect_existing_tar(tar_path: Path, bundle_type: str, meta_member: str) -> dict:
    """复用已有 tar 时计算校验和并读取其内部 bundle_meta.json。"""
    hashes = _hash_file(path = tar_path)
    meta = {}
    file_count = 0
    with tarfile.open(name = tar_path, mode = "r") as archive:
        members = archive.getmembers()
        file_count = sum(1 for m in members if m.isfile())
        if meta_member in {m.name for m in members}:
            extracted = archive.extractfile(member = meta_member)
            if extracted is not None:
                meta = json.loads(s = extracted.read().decode(encoding = "utf-8"))
    return {
        "bundle_type": bundle_type,
        "filename": tar_path.name,
        "file_count": file_count,
        "created_at": meta.get("created_at") or _utc_now_iso(),
        "reused_existing": True,
        "meta": meta,
        **hashes,
    }


def run_pack(
    out_dir: Path,
    t84_rounds: Path = DEFAULT_T84_ROUNDS,
    v2b_manifest: str | Path | None = DEFAULT_V2B_MANIFEST,
    v2b_shard_dir: Path | None = DEFAULT_V2B_SHARD_DIR,
    cpt_count: int = 512,
    eval_prep_root: Path = DEFAULT_EVAL_PREP_ROOT,
    eval_benches: list[str] | tuple[str, ...] = DEFAULT_EVAL_BENCHES,
    fleurs_dir: Path = DEFAULT_FLEURS_DIR,
    fleurs_langs: tuple[str, ...] = selfplay.TARGET_LANGS_18,
    only: list[str] | None = None,
    seed: int = 88,
    overwrite: bool = False,
    t72_path: Path | None = None,
    t81_110_path: Path | None = prepare_pools.DEFAULT_T81_110,
    t81_55_path: Path | None = prepare_pools.DEFAULT_T81_55,
    t82_pools_path: Path | None = prepare_t84.DEFAULT_T82_POOLS,
    t86_pools_path: Path | None = prepare_t84.DEFAULT_T86_POOLS,
    t86_400_pools_path: Path | None = prepare_t84.DEFAULT_T86_400_POOLS,
) -> dict:
    """按选定列表打包 4 份独立 tar 并原子写出 checksums.json。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    selected = list(BUNDLE_NAMES) if not only else list(only)

    checksums_path = out_dir / "checksums.json"
    existing_bundles: dict[str, dict] = {}
    if checksums_path.is_file():
        old_data = json.loads(s = checksums_path.read_text(encoding = "utf-8"))
        for key, entry in (old_data.get("bundles") or {}).items():
            fname = entry.get("filename")
            if fname and (out_dir / fname).is_file():
                existing_bundles[key] = entry

    results: dict[str, dict] = {}
    if "audio_pool" in selected:
        results["audio_pool"] = pack_audio_pool(
            t84_rounds = t84_rounds,
            out_dir = out_dir,
            overwrite = overwrite,
        )

    v2b_str = str(v2b_manifest).strip() if v2b_manifest is not None else ""
    if "cpt_pool" in selected and v2b_str and int(cpt_count) > 0:
        resolved_t72 = t72_path
        if resolved_t72 is None:
            cand_t72 = Path(eval_prep_root) / "makesense_ts" / "items.jsonl"
            resolved_t72 = cand_t72 if cand_t72.is_file() else prepare_pools.DEFAULT_T72_MAKESENSE
        results["cpt_pool"] = pack_cpt_pool(
            v2b_manifest = Path(v2b_str),
            v2b_shard_dir = v2b_shard_dir,
            out_dir = out_dir,
            cpt_count = int(cpt_count),
            t84_rounds = t84_rounds if Path(t84_rounds).exists() else None,
            t72_path = resolved_t72,
            t81_110_path = t81_110_path,
            t81_55_path = t81_55_path,
            t82_pools_path = t82_pools_path,
            t86_pools_path = t86_pools_path,
            t86_400_pools_path = t86_400_pools_path,
            seed = int(seed),
            overwrite = overwrite,
        )

    if "eval_mm" in selected:
        results["eval_mm"] = pack_eval_mm(
            eval_prep_root = eval_prep_root,
            benches = list(eval_benches),
            out_dir = out_dir,
            overwrite = overwrite,
        )

    if "eval_fleurs" in selected:
        results["eval_fleurs"] = pack_eval_fleurs(
            fleurs_dir = fleurs_dir,
            out_dir = out_dir,
            langs = tuple(fleurs_langs),
            overwrite = overwrite,
        )

    merged_bundles = dict(existing_bundles)
    for key, info in results.items():
        merged_bundles[key] = {
            "bundle_type": info["bundle_type"],
            "filename": info["filename"],
            "size_bytes": info["size_bytes"],
            "md5": info["md5"],
            "sha256": info["sha256"],
            "file_count": info["file_count"],
            "created_at": info["created_at"],
        }

    checksums_doc = {
        "schema_version": 1,
        "updated_at": _utc_now_iso(),
        "bundles": merged_bundles,
    }
    _write_json_atomic(path = checksums_path, data = checksums_doc)
    return {
        "out_dir": str(out_dir),
        "checksums_path": str(checksums_path),
        "packed_bundles": list(results.keys()),
        "bundles": results,
    }


def _discover_src_bundles(src_dir: Path, only: list[str] | None) -> tuple[dict[str, Path], dict[str, dict]]:
    """从 src_dir 发现可解包的 tar 文件与 checksums.json 中的校验记录。"""
    src_dir = Path(src_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"打包源目录不存在：{src_dir}")

    checksum_entries: dict[str, dict] = {}
    checksums_path = src_dir / "checksums.json"
    if checksums_path.is_file():
        doc = json.loads(s = checksums_path.read_text(encoding = "utf-8"))
        checksum_entries = dict(doc.get("bundles") or {})

    requested = list(BUNDLE_NAMES) if not only else list(only)
    explicit = bool(only)
    found: dict[str, Path] = {}

    for key in requested:
        candidate: Path | None = None
        if key in checksum_entries and checksum_entries[key].get("filename"):
            cand_from_cs = src_dir / checksum_entries[key]["filename"]
            if cand_from_cs.is_file():
                candidate = cand_from_cs
        if candidate is None:
            if key == "audio_pool":
                cand = src_dir / "t88-audio-pool.tar"
                if cand.is_file():
                    candidate = cand
            elif key == "cpt_pool":
                matches = sorted(src_dir.glob(pattern = "t88-cpt-pool-*.tar"))
                if len(matches) == 1:
                    candidate = matches[0]
                elif len(matches) > 1:
                    raise ValueError(f"{src_dir} 中存在多个 cpt_pool tar，请通过 checksums.json 指定唯一文件：{matches}")
            elif key == "eval_mm":
                cand = src_dir / "t88-eval-mm.tar"
                if cand.is_file():
                    candidate = cand
            elif key == "eval_fleurs":
                cand = src_dir / "t88-eval-fleurs-test.tar"
                if cand.is_file():
                    candidate = cand

        if candidate is None:
            if explicit:
                raise FileNotFoundError(f"在 {src_dir} 中未找到指定的打包文件：{key}")
            continue
        found[key] = candidate

    if not found:
        raise FileNotFoundError(f"在 {src_dir} 中未找到任何 #88 tar 打包文件")
    return found, checksum_entries


def verify_checksums(src_dir: Path, only: list[str] | None = None) -> dict:
    """按 checksums.json 核验目录中 tar 文件的大小、MD5 与 SHA-256。"""
    src_dir = Path(src_dir)
    checksums_path = src_dir / "checksums.json"
    if not checksums_path.is_file():
        raise FileNotFoundError(f"缺少校验文件：{checksums_path}")

    doc = json.loads(s = checksums_path.read_text(encoding = "utf-8"))
    entries = doc.get("bundles") or {}
    keys = list(only) if only else sorted(entries.keys())
    if not keys:
        raise ValueError(f"{checksums_path} 中未记录任何打包文件")

    checked: dict[str, dict] = {}
    for key in keys:
        if key not in entries:
            raise ValueError(f"{checksums_path} 中缺少 {key} 的校验记录")
        expected = entries[key]
        tar_path = src_dir / expected["filename"]
        if not tar_path.is_file():
            raise FileNotFoundError(f"待校验文件不存在：{tar_path}")
        actual = _hash_file(path = tar_path)
        if actual["size_bytes"] != int(expected["size_bytes"]):
            raise ValueError(
                f"{tar_path.name} 大小不匹配：期望 {expected['size_bytes']}，实际 {actual['size_bytes']}",
            )
        if actual["md5"] != expected["md5"]:
            raise ValueError(
                f"{tar_path.name} MD5 不匹配：期望 {expected['md5']}，实际 {actual['md5']}",
            )
        if expected.get("sha256") and actual["sha256"] != expected["sha256"]:
            raise ValueError(
                f"{tar_path.name} SHA-256 不匹配：期望 {expected['sha256']}，实际 {actual['sha256']}",
            )
        checked[key] = {
            "filename": tar_path.name,
            "size_bytes": actual["size_bytes"],
            "md5": actual["md5"],
            "sha256": actual["sha256"],
            "ok": True,
        }

    return {
        "src_dir": str(src_dir),
        "checksums_path": str(checksums_path),
        "verified": checked,
        "all_ok": True,
    }


def _safe_extract_tar(tar_path: Path, dest: Path) -> int:
    """安全解压标准 tar，拦截绝对路径与父目录穿越成员。"""
    dest = Path(dest).resolve()
    dest.mkdir(parents = True, exist_ok = True)
    extracted_files = 0
    with tarfile.open(name = tar_path, mode = "r") as archive:
        members = archive.getmembers()
        for member in members:
            mpath = Path(member.name)
            if mpath.is_absolute() or ".." in mpath.parts:
                raise ValueError(f"tar 包含非法成员路径：{member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"tar 包含不支持的链接成员：{member.name}")
            target = (dest / mpath).resolve()
            try:
                target.relative_to(dest)
            except ValueError as err:
                raise ValueError(f"tar 成员越界：{member.name}") from err
            if member.isfile():
                extracted_files += 1
        archive.extractall(path = dest, members = members, filter = "data")
    return extracted_files


def _decode_audio_sample(path: Path) -> tuple[str, int, float]:
    """实际解码一条音频并校验 16 kHz 非空有限波形，优先 soundfile，回退 torchcodec。"""
    try:
        import soundfile as sf

        wave, sample_rate = sf.read(file = str(path), dtype = "float32")
        if int(sample_rate) != mm_media.SAMPLING_RATE:
            raise ValueError(f"{path} 采样率为 {sample_rate}，期望 {mm_media.SAMPLING_RATE}")
        if wave.ndim > 1:
            wave = wave.mean(axis = 1)
        backend = "soundfile"
    except ModuleNotFoundError:
        from pipeline.train.data import load_audio

        wave = load_audio(path = path)
        sample_rate = mm_media.SAMPLING_RATE
        backend = "torchcodec"

    if wave.size == 0:
        raise ValueError(f"{path} 解码得到空波形")
    if not bool(np.isfinite(wave).all()):
        raise ValueError(f"{path} 解码波形包含 NaN 或 Inf")
    dur_s = round(number = float(wave.size) / float(sample_rate), ndigits = 3)
    return backend, int(sample_rate), dur_s


def _verify_decode_samples(audio_paths: list[Path], max_samples: int, seed: int = 88) -> dict:
    unique = sorted({Path(p).resolve() for p in audio_paths})
    if max_samples <= 0 or not unique:
        return {
            "requested": int(max_samples),
            "checked": 0,
            "passed": 0,
            "backend": None,
            "samples": [],
        }
    rng = random.Random(x = seed)
    chosen = unique if len(unique) <= max_samples else sorted(rng.sample(population = unique, k = max_samples))
    samples_info: list[dict] = []
    backend_used: str | None = None
    for path in chosen:
        backend, sr, dur_s = _decode_audio_sample(path = path)
        backend_used = backend
        samples_info.append({
            "path": str(path),
            "sample_rate": sr,
            "duration_s": dur_s,
        })
    return {
        "requested": int(max_samples),
        "checked": len(chosen),
        "passed": len(samples_info),
        "backend": backend_used,
        "samples": samples_info,
    }


def _rewrite_unpacked_audio_pool(dest: Path) -> tuple[dict, list[Path]]:
    base_dir = (dest / "audio_pool").resolve()
    rounds_dir = base_dir / "rounds"
    manifests = sorted(rounds_dir.glob(pattern = "round_*/manifest.jsonl"))
    if not manifests:
        raise FileNotFoundError(f"解包后未找到 audio_pool 清单：{rounds_dir}")

    verified_paths: list[Path] = []
    total_rows = 0
    for mpath in manifests:
        rows = read_jsonl(path = mpath)
        rewritten: list[dict] = []
        for row in rows:
            copied = dict(row)
            new_content: list[dict] = []
            for part in copied.get("student_content") or []:
                p_copy = dict(part)
                if p_copy.get("type") == "audio":
                    raw_p = str(p_copy.get("path") or "")
                    resolved = Path(raw_p) if Path(raw_p).is_absolute() else (base_dir / raw_p).resolve()
                    if not resolved.is_file():
                        raise FileNotFoundError(f"audio_pool 引用音频不存在：{resolved}（sample_id = {copied.get('sample_id')}）")
                    p_copy["path"] = str(resolved)
                    verified_paths.append(resolved)
                new_content.append(p_copy)
            copied["student_content"] = new_content

            if copied.get("audio_path"):
                raw_ap = str(copied["audio_path"])
                ap_resolved = Path(raw_ap) if Path(raw_ap).is_absolute() else (base_dir / raw_ap).resolve()
                if not ap_resolved.is_file():
                    raise FileNotFoundError(f"audio_pool audio_path 不存在：{ap_resolved}")
                copied["audio_path"] = str(ap_resolved)
                verified_paths.append(ap_resolved)

            line_text = json.dumps(obj = copied, ensure_ascii = False)
            _assert_no_forbidden_text(
                text = line_text,
                context = f"{mpath} ({copied.get('sample_id')})",
                prefixes = FORBIDDEN_HOST_PREFIXES,
            )
            rewritten.append(copied)
        _write_jsonl_atomic(path = mpath, rows = rewritten)
        total_rows += len(rewritten)

    summary = {
        "rounds_dir": str(rounds_dir),
        "rounds": [p.parent.name for p in manifests],
        "total_rows": total_rows,
        "unique_audio_files": len({p.resolve() for p in verified_paths}),
    }
    return summary, verified_paths


def _rewrite_unpacked_cpt_pool(dest: Path) -> tuple[dict, list[Path]]:
    base_dir = (dest / "cpt_pool").resolve()
    manifest_path = base_dir / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"解包后未找到 cpt_pool 清单：{manifest_path}")

    rows = read_jsonl(path = manifest_path)
    rewritten: list[dict] = []
    verified_paths: list[Path] = []
    by_lang: Counter = Counter()

    for row in rows:
        copied = dict(row)
        raw_ap = str(copied.get("audio_path") or "")
        if not raw_ap:
            raise ValueError(f"cpt_pool 清单存在空 audio_path：{copied.get('sample_id')}")
        resolved = Path(raw_ap) if Path(raw_ap).is_absolute() else (base_dir / raw_ap).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"cpt_pool 音频不存在：{resolved}（sample_id = {copied.get('sample_id')}）")
        copied["audio_path"] = str(resolved)
        verified_paths.append(resolved)
        by_lang[str(copied.get("lang") or "unknown")] += 1
        _assert_no_forbidden_text(
            text = json.dumps(obj = copied, ensure_ascii = False),
            context = f"{manifest_path} ({copied.get('sample_id')})",
            prefixes = FORBIDDEN_HOST_PREFIXES,
        )
        rewritten.append(copied)

    _write_jsonl_atomic(path = manifest_path, rows = rewritten)
    summary = {
        "manifest_path": str(manifest_path),
        "total_rows": len(rewritten),
        "by_lang": dict(sorted(by_lang.items())),
    }
    return summary, verified_paths


def _rewrite_unpacked_eval_mm(dest: Path) -> tuple[dict, list[Path]]:
    prep_root = (dest / "eval" / "prep").resolve()
    if not prep_root.is_dir():
        raise FileNotFoundError(f"解包后未找到 eval/prep 目录：{prep_root}")

    bench_dirs = sorted(p for p in prep_root.iterdir() if p.is_dir() and (p / "items.jsonl").is_file())
    if not bench_dirs:
        raise FileNotFoundError(f"在 {prep_root} 下未找到任何 <bench>/items.jsonl")

    verified_paths: list[Path] = []
    bench_summary: dict[str, dict] = {}

    for bench_dir in bench_dirs:
        items_path = bench_dir / "items.jsonl"
        rows = read_jsonl(path = items_path)
        rewritten: list[dict] = []
        bench_audio: set[Path] = set()

        for item in rows:
            item_copy = json.loads(s = json.dumps(obj = item, ensure_ascii = False))
            media = item_copy.get("media") or {}
            if isinstance(media, dict):
                audio_obj = media.get("audio")
                if isinstance(audio_obj, dict) and audio_obj.get("path"):
                    raw_p = str(audio_obj["path"])
                    resolved = Path(raw_p) if Path(raw_p).is_absolute() else (prep_root / raw_p).resolve()
                    if not resolved.is_file():
                        raise FileNotFoundError(
                            f"eval_mm 音频不存在：{resolved}（bench = {bench_dir.name}, id = {item_copy.get('id')}）",
                        )
                    audio_obj["path"] = str(resolved)
                    bench_audio.add(resolved)
                    verified_paths.append(resolved)

                if isinstance(media.get("images"), list):
                    for img in media["images"]:
                        if isinstance(img, dict) and img.get("path"):
                            raw_p = str(img["path"])
                            resolved = Path(raw_p) if Path(raw_p).is_absolute() else (prep_root / raw_p).resolve()
                            if not resolved.is_file():
                                raise FileNotFoundError(f"eval_mm 图片不存在：{resolved}")
                            img["path"] = str(resolved)

                if isinstance(media.get("images_by_number"), dict):
                    for img in media["images_by_number"].values():
                        if isinstance(img, dict) and img.get("path"):
                            raw_p = str(img["path"])
                            resolved = Path(raw_p) if Path(raw_p).is_absolute() else (prep_root / raw_p).resolve()
                            if not resolved.is_file():
                                raise FileNotFoundError(f"eval_mm 图片不存在：{resolved}")
                            img["path"] = str(resolved)

            _assert_no_forbidden_text(
                text = json.dumps(obj = item_copy, ensure_ascii = False),
                context = f"{items_path} ({item_copy.get('id')})",
                prefixes = FORBIDDEN_HOST_PREFIXES,
            )
            rewritten.append(item_copy)

        _write_jsonl_atomic(path = items_path, rows = rewritten)
        bench_summary[bench_dir.name] = {
            "items": len(rewritten),
            "audio_files": len(bench_audio),
        }

    summary = {
        "prep_root": str(prep_root),
        "benches": sorted(bench_summary.keys()),
        "bench_stats": bench_summary,
    }
    return summary, verified_paths


def _verify_unpacked_eval_fleurs(dest: Path) -> tuple[dict, list[Path]]:
    fleurs_root = (dest / "eval" / "fleurs").resolve()
    if not fleurs_root.is_dir():
        raise FileNotFoundError(f"解包后未找到 eval/fleurs 目录：{fleurs_root}")

    meta_path = fleurs_root / "bundle_meta.json"
    if meta_path.is_file():
        expected_langs = json.loads(s = meta_path.read_text(encoding = "utf-8")).get("langs") or []
    else:
        expected_langs = sorted(
            p.name for p in fleurs_root.iterdir() if p.is_dir() and (p / "test.jsonl").is_file()
        )
    if not expected_langs:
        raise FileNotFoundError(f"在 {fleurs_root} 下未找到任何 <lang>/test.jsonl")

    verified_paths: list[Path] = []
    by_lang: dict[str, int] = {}

    for lang in expected_langs:
        manifest_path = fleurs_root / lang / "test.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"FLEURS 缺少语种清单：{manifest_path}")
        raw_text = manifest_path.read_text(encoding = "utf-8")
        _assert_no_forbidden_text(
            text = raw_text,
            context = str(manifest_path),
            prefixes = FORBIDDEN_HOST_PREFIXES,
        )
        rows = run_eval.read_manifest(manifest_dir = fleurs_root, lang = lang, limit = None)
        for row in rows:
            rel_ap = str(row.get("audio_path") or "")
            if not rel_ap:
                raise ValueError(f"FLEURS {manifest_path} 存在空 audio_path")
            resolved = Path(rel_ap) if Path(rel_ap).is_absolute() else (fleurs_root / rel_ap).resolve()
            if not resolved.is_file():
                raise FileNotFoundError(f"FLEURS 音频不存在：{resolved}")
            verified_paths.append(resolved)
        by_lang[lang] = len(rows)

    summary = {
        "fleurs_dir": str(fleurs_root),
        "langs": list(expected_langs),
        "by_lang": by_lang,
        "total_items": sum(by_lang.values()),
    }
    return summary, verified_paths


def sync_model_anchor_code(model_dir: Path, repo_root: Path = REPO_ROOT) -> dict:
    """将仓库 qwen3.5-0.8b-mllm 中的 #87 音频锚点代码同步到目标模型目录，并确认不污染 processor_config.json。"""
    model_dir = Path(model_dir).resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"目标模型目录不存在：{model_dir}")
    src_dir = Path(repo_root).resolve() / "qwen3.5-0.8b-mllm"
    for fname in MODEL_SYNC_FILES:
        if not (src_dir / fname).is_file():
            raise FileNotFoundError(f"仓库源文件缺失：{src_dir / fname}")

    proc_cfg_path = model_dir / "processor_config.json"
    proc_cfg_before = proc_cfg_path.read_bytes() if proc_cfg_path.is_file() else None

    synced: list[str] = []
    for fname in MODEL_SYNC_FILES:
        src = src_dir / fname
        dst = model_dir / fname
        tmp = dst.with_name(name = dst.name + ".tmp")
        shutil.copy2(src = src, dst = tmp)
        tmp.replace(target = dst)
        synced.append(fname)

    proc_cfg_after = proc_cfg_path.read_bytes() if proc_cfg_path.is_file() else None
    if proc_cfg_before != proc_cfg_after:
        raise RuntimeError(f"同步模型代码时意外改动了 {proc_cfg_path}")

    audio_interval_val = None
    if proc_cfg_path.is_file():
        cfg = json.loads(s = proc_cfg_path.read_text(encoding = "utf-8"))
        audio_interval_val = cfg.get("audio_timestamp_interval")
        if audio_interval_val is not None:
            raise ValueError(
                f"{proc_cfg_path} 的基础配置已被污染：audio_timestamp_interval = {audio_interval_val!r}（基础模型目录应保持未设置或 null）",
            )

    return {
        "model_dir": str(model_dir),
        "source_dir": str(src_dir),
        "synced_files": synced,
        "processor_config_exists": proc_cfg_path.is_file(),
        "processor_config_unchanged": True,
        "base_audio_timestamp_interval": audio_interval_val,
    }


def run_unpack(
    src_dir: Path,
    dest: Path,
    only: list[str] | None = None,
    verify_checksum: bool = False,
    sync_model_dir: Path | None = None,
    verify_decode_samples: int = 8,
    overwrite: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict:
    """在目标机器（如 Colab）校验、解包、重写清单路径、抽样解码核验并写出 unpack_summary.json。"""
    src_dir = Path(src_dir).resolve()
    dest = Path(dest).resolve()
    dest.mkdir(parents = True, exist_ok = True)

    tar_map, _ = _discover_src_bundles(src_dir = src_dir, only = only)
    checksum_report = None
    if verify_checksum:
        checksum_report = verify_checksums(src_dir = src_dir, only = list(tar_map.keys()))

    bundle_subpaths = {
        "audio_pool": dest / "audio_pool",
        "cpt_pool": dest / "cpt_pool",
        "eval_mm": dest / "eval" / "prep",
        "eval_fleurs": dest / "eval" / "fleurs",
    }

    extracted_counts: dict[str, int] = {}
    for key, tar_path in tar_map.items():
        subpath = bundle_subpaths[key]
        if overwrite and subpath.exists():
            shutil.rmtree(path = subpath)
        extracted_counts[key] = _safe_extract_tar(tar_path = tar_path, dest = dest)

    bundle_summaries: dict[str, dict] = {}
    all_audio_paths: list[Path] = []

    if "audio_pool" in tar_map:
        info, paths = _rewrite_unpacked_audio_pool(dest = dest)
        info["extracted_files"] = extracted_counts["audio_pool"]
        bundle_summaries["audio_pool"] = info
        all_audio_paths.extend(paths)

    if "cpt_pool" in tar_map:
        info, paths = _rewrite_unpacked_cpt_pool(dest = dest)
        info["extracted_files"] = extracted_counts["cpt_pool"]
        bundle_summaries["cpt_pool"] = info
        all_audio_paths.extend(paths)

    if "eval_mm" in tar_map:
        info, paths = _rewrite_unpacked_eval_mm(dest = dest)
        info["extracted_files"] = extracted_counts["eval_mm"]
        bundle_summaries["eval_mm"] = info
        all_audio_paths.extend(paths)

    if "eval_fleurs" in tar_map:
        info, paths = _verify_unpacked_eval_fleurs(dest = dest)
        info["extracted_files"] = extracted_counts["eval_fleurs"]
        bundle_summaries["eval_fleurs"] = info
        all_audio_paths.extend(paths)

    decode_report = _verify_decode_samples(
        audio_paths = all_audio_paths,
        max_samples = int(verify_decode_samples),
    )

    model_sync_report = None
    if sync_model_dir is not None:
        model_sync_report = sync_model_anchor_code(model_dir = sync_model_dir, repo_root = repo_root)

    ready_paths = {
        "t84_rounds": str(dest / "audio_pool" / "rounds") if (dest / "audio_pool" / "rounds").is_dir() else None,
        "cpt_manifest": str(dest / "cpt_pool" / "manifest.jsonl") if (dest / "cpt_pool" / "manifest.jsonl").is_file() else None,
        "eval_prep_root": str(dest / "eval" / "prep") if (dest / "eval" / "prep").is_dir() else None,
        "eval_fleurs_dir": str(dest / "eval" / "fleurs") if (dest / "eval" / "fleurs").is_dir() else None,
    }

    summary = {
        "src_dir": str(src_dir),
        "dest": str(dest),
        "verified_checksums": bool(verify_checksum),
        "checksum_report": checksum_report,
        "unpacked_bundles": list(tar_map.keys()),
        "bundles": bundle_summaries,
        "decode_check": decode_report,
        "model_sync": model_sync_report,
        "ready_paths": ready_paths,
        "created_at": _utc_now_iso(),
    }
    _write_json_atomic(path = dest / "unpack_summary.json", data = summary)
    return summary


def run_verify_local(
    dest: Path,
    model_dir: Path | None = None,
    verify_decode_samples: int = 8,
) -> dict:
    """对解包后的本地目录执行纯 CPU 端到端核验：零残留路径、100% 音频存在、加载器试读与可选 prepare_t88 试跑。"""
    dest = Path(dest).resolve()
    if not dest.is_dir():
        raise FileNotFoundError(f"目标目录不存在：{dest}")

    checked_bundles: dict[str, dict] = {}
    all_audio_paths: list[Path] = []

    # 1. audio_pool
    audio_rounds = dest / "audio_pool" / "rounds"
    if audio_rounds.is_dir():
        manifests = sorted(audio_rounds.glob(pattern = "round_*/manifest.jsonl"))
        if not manifests:
            raise FileNotFoundError(f"{audio_rounds} 下缺少 round_*/manifest.jsonl")
        audio_rows = 0
        audio_files: set[Path] = set()
        for mpath in manifests:
            raw_text = mpath.read_text(encoding = "utf-8")
            _assert_no_forbidden_text(
                text = raw_text,
                context = str(mpath),
                prefixes = FORBIDDEN_HOST_PREFIXES,
            )
            for row in read_jsonl(path = mpath):
                audio_rows += 1
                for part in row.get("student_content") or []:
                    if part.get("type") == "audio":
                        p = Path(str(part.get("path") or ""))
                        if not p.is_file():
                            raise FileNotFoundError(f"audio_pool 音频缺失：{p}")
                        audio_files.add(p.resolve())
                if row.get("audio_path"):
                    ap = Path(str(row["audio_path"]))
                    if not ap.is_file():
                        raise FileNotFoundError(f"audio_pool audio_path 缺失：{ap}")
                    audio_files.add(ap.resolve())
        all_audio_paths.extend(audio_files)
        checked_bundles["audio_pool"] = {
            "rounds": len(manifests),
            "rows": audio_rows,
            "unique_audio_files": len(audio_files),
        }

    # 2. cpt_pool
    cpt_manifest = dest / "cpt_pool" / "manifest.jsonl"
    cpt_total = 0
    if cpt_manifest.is_file():
        _assert_no_forbidden_text(
            text = cpt_manifest.read_text(encoding = "utf-8"),
            context = str(cpt_manifest),
            prefixes = FORBIDDEN_HOST_PREFIXES,
        )
        cpt_rows = read_jsonl(path = cpt_manifest)
        cpt_total = len(cpt_rows)
        cpt_files: set[Path] = set()
        for row in cpt_rows:
            raw_ap = str(row.get("audio_path") or "")
            p = Path(raw_ap) if Path(raw_ap).is_absolute() else (cpt_manifest.parent / raw_ap).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"cpt_pool 音频缺失：{p}")
            cpt_files.add(p.resolve())
        all_audio_paths.extend(cpt_files)
        checked_bundles["cpt_pool"] = {
            "rows": cpt_total,
            "unique_audio_files": len(cpt_files),
        }

    # 3. eval/prep（用 mm_prepare.read_items 实测加载）
    eval_prep_root = dest / "eval" / "prep"
    if eval_prep_root.is_dir():
        bench_dirs = sorted(p for p in eval_prep_root.iterdir() if p.is_dir() and (p / "items.jsonl").is_file())
        bench_report: dict[str, dict] = {}
        for bench_dir in bench_dirs:
            items_path = bench_dir / "items.jsonl"
            _assert_no_forbidden_text(
                text = items_path.read_text(encoding = "utf-8"),
                context = str(items_path),
                prefixes = FORBIDDEN_HOST_PREFIXES,
            )
            items = mm_prepare.read_items(prep_dir = bench_dir)
            bench_files: set[Path] = set()
            for item in items:
                media = item.get("media") or {}
                audio_obj = media.get("audio") if isinstance(media, dict) else None
                if isinstance(audio_obj, dict) and audio_obj.get("path"):
                    p = Path(str(audio_obj["path"]))
                    if not p.is_file():
                        raise FileNotFoundError(f"eval_mm 音频缺失：{p}（bench = {bench_dir.name}）")
                    bench_files.add(p.resolve())
            all_audio_paths.extend(bench_files)
            bench_report[bench_dir.name] = {
                "items": len(items),
                "audio_files": len(bench_files),
            }
        checked_bundles["eval_mm"] = {"benches": bench_report}

    # 4. eval/fleurs（用 run_eval.read_manifest 实测加载）
    fleurs_dir = dest / "eval" / "fleurs"
    if fleurs_dir.is_dir():
        fleurs_info, fleurs_paths = _verify_unpacked_eval_fleurs(dest = dest)
        all_audio_paths.extend(fleurs_paths)
        checked_bundles["eval_fleurs"] = fleurs_info

    if not checked_bundles:
        raise FileNotFoundError(f"{dest} 下未发现任何已解包的 #88 数据集目录")

    decode_report = _verify_decode_samples(
        audio_paths = all_audio_paths,
        max_samples = int(verify_decode_samples),
    )

    prepare_smoke = None
    if model_dir is not None and audio_rounds.is_dir():
        with tempfile.TemporaryDirectory(prefix = "t88_verify_prompts_") as tmp_dir:
            tmp_out = Path(tmp_dir)
            smoke_cpt_count = min(16, cpt_total) if cpt_manifest.is_file() and cpt_total > 0 else 0
            summary = prepare_t88.prepare_prompts(
                reuse_t84_rounds = audio_rounds,
                out_dir = tmp_out,
                teacher_prompt_style = "clean_v2",
                add_5a_nothink = True,
                seed_5ab_think = True,
                cpt_manifest = cpt_manifest if smoke_cpt_count > 0 else None,
                cpt_count = smoke_cpt_count,
                model_dir = Path(model_dir),
            )
            prompt_rows = read_jsonl(path = tmp_out / "prompts.jsonl")
            for row in prompt_rows:
                for part in row.get("student_content") or []:
                    if part.get("type") == "audio":
                        p = Path(str(part.get("path") or ""))
                        if not p.is_file():
                            raise FileNotFoundError(f"prepare_t88 生成的提示音频缺失：{p}")
            prepare_smoke = {
                "total_prompts": summary["total_prompts"],
                "chat_prompts": summary["chat_prompts"],
                "cpt_prompts": summary["cpt_prompts"],
                "ok": True,
            }

    return {
        "dest": str(dest),
        "checked_bundles": checked_bundles,
        "decode_check": decode_report,
        "prepare_t88_smoke": prepare_smoke,
        "all_ok": True,
    }


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description = __doc__,
        formatter_class = argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest = "cmd", required = True)

    # 1. pack
    p_pack = sub.add_parser(name = "pack", help = "本机打包 4 份独立 tar 与 checksums.json")
    p_pack.add_argument(
        "--out-dir",
        required = True,
        type = Path,
        help = "输出目录（写 t88-*.tar 与 checksums.json）",
    )
    p_pack.add_argument("--t84-rounds", default = DEFAULT_T84_ROUNDS, type = Path)
    p_pack.add_argument(
        "--v2b-manifest",
        default = DEFAULT_V2B_MANIFEST,
        help = "v2b 训练清单路径；传空字符串或 --cpt-count 0 跳过 cpt_pool 打包",
    )
    p_pack.add_argument("--v2b-shard-dir", default = DEFAULT_V2B_SHARD_DIR, type = Path)
    p_pack.add_argument("--cpt-count", default = 512, type = int)
    p_pack.add_argument("--eval-prep-root", default = DEFAULT_EVAL_PREP_ROOT, type = Path)
    p_pack.add_argument("--eval-benches", default = ",".join(DEFAULT_EVAL_BENCHES))
    p_pack.add_argument("--fleurs-dir", default = DEFAULT_FLEURS_DIR, type = Path)
    p_pack.add_argument(
        "--fleurs-langs",
        default = ",".join(selfplay.TARGET_LANGS_18),
        help = "逗号分隔的 FLEURS 目标语言列表（默认全部 18 种项目语言）",
    )
    p_pack.add_argument(
        "--only",
        default = None,
        help = "可选逗号分隔打包项：audio_pool,cpt_pool,eval_mm,eval_fleurs（默认全部）",
    )
    p_pack.add_argument("--seed", default = 88, type = int)
    p_pack.add_argument("--overwrite", action = "store_true")
    p_pack.add_argument("--t72-makesense", default = None, type = Path)
    p_pack.add_argument("--t81-110", default = prepare_pools.DEFAULT_T81_110, type = Path)
    p_pack.add_argument("--t81-55", default = prepare_pools.DEFAULT_T81_55, type = Path)
    p_pack.add_argument("--t82-pools", default = prepare_t84.DEFAULT_T82_POOLS, type = Path)
    p_pack.add_argument("--t86-pools", default = prepare_t84.DEFAULT_T86_POOLS, type = Path)
    p_pack.add_argument("--t86-400-pools", default = prepare_t84.DEFAULT_T86_400_POOLS, type = Path)

    # 2. unpack
    p_unpack = sub.add_parser(name = "unpack", help = "在 Colab 解包、改写路径、同步模型代码并核验音频可读")
    p_unpack.add_argument(
        "--src-dir",
        required = True,
        type = Path,
        help = "Drive 上的打包目录（含 t88-*.tar 与可选 checksums.json）",
    )
    p_unpack.add_argument(
        "--dest",
        required = True,
        type = Path,
        help = "本地解压目标目录（如 /content/t88）",
    )
    p_unpack.add_argument(
        "--only",
        default = None,
        help = "可选逗号分隔解包项：audio_pool,cpt_pool,eval_mm,eval_fleurs（默认自动解开全部已存在 tar）",
    )
    p_unpack.add_argument("--verify-checksum", action = "store_true")
    p_unpack.add_argument(
        "--sync-model-dir",
        default = None,
        type = Path,
        help = "可选同步 #87 音频锚点代码的目标模型目录（如 $REPO/qwen3.5-2b-mllm）",
    )
    p_unpack.add_argument("--verify-decode-samples", default = 8, type = int)
    p_unpack.add_argument("--overwrite", action = "store_true")

    # 3. verify-local
    p_verify = sub.add_parser(name = "verify-local", help = "纯 CPU 端到端加载核验已解包目录")
    p_verify.add_argument(
        "--dest",
        required = True,
        type = Path,
        help = "unpack 解压后的目录",
    )
    p_verify.add_argument(
        "--model-dir",
        default = None,
        type = Path,
        help = "可选模型目录；传入时在临时目录试跑 prepare_t88.prepare_prompts",
    )
    p_verify.add_argument("--verify-decode-samples", default = 8, type = int)

    # 4. verify-checksums
    p_cs = sub.add_parser(name = "verify-checksums", help = "按 checksums.json 核验目录内 tar 完整性")
    p_cs.add_argument("--src-dir", required = True, type = Path)
    p_cs.add_argument("--only", default = None)

    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    if args.cmd == "pack":
        only = _parse_only(spec = args.only, default_all = True)
        report = run_pack(
            out_dir = args.out_dir,
            t84_rounds = args.t84_rounds,
            v2b_manifest = args.v2b_manifest,
            v2b_shard_dir = args.v2b_shard_dir,
            cpt_count = int(args.cpt_count),
            eval_prep_root = args.eval_prep_root,
            eval_benches = _parse_csv(spec = args.eval_benches),
            fleurs_dir = args.fleurs_dir,
            fleurs_langs = tuple(_parse_csv(spec = args.fleurs_langs)),
            only = only,
            seed = int(args.seed),
            overwrite = bool(args.overwrite),
            t72_path = args.t72_makesense,
            t81_110_path = args.t81_110,
            t81_55_path = args.t81_55,
            t82_pools_path = args.t82_pools,
            t86_pools_path = args.t86_pools,
            t86_400_pools_path = args.t86_400_pools,
        )
        print(json.dumps(obj = report, ensure_ascii = False, indent = 2), flush = True)
        return 0

    if args.cmd == "unpack":
        only = _parse_only(spec = args.only, default_all = False) or None
        summary = run_unpack(
            src_dir = args.src_dir,
            dest = args.dest,
            only = only,
            verify_checksum = bool(args.verify_checksum),
            sync_model_dir = args.sync_model_dir,
            verify_decode_samples = int(args.verify_decode_samples),
            overwrite = bool(args.overwrite),
        )
        print(json.dumps(obj = summary, ensure_ascii = False, indent = 2), flush = True)
        return 0

    if args.cmd == "verify-local":
        report = run_verify_local(
            dest = args.dest,
            model_dir = args.model_dir,
            verify_decode_samples = int(args.verify_decode_samples),
        )
        print(json.dumps(obj = report, ensure_ascii = False, indent = 2), flush = True)
        return 0

    if args.cmd == "verify-checksums":
        only = _parse_only(spec = args.only, default_all = False) or None
        report = verify_checksums(src_dir = args.src_dir, only = only)
        print(json.dumps(obj = report, ensure_ascii = False, indent = 2), flush = True)
        return 0

    raise SystemExit(f"未知子命令：{args.cmd}")


if __name__ == "__main__":
    sys.exit(main())
