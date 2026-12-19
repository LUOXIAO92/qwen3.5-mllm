"""任务 #85：全模态自回放 CE 数据集、同输入在线 OPD 提示池与多语种音视频评测集打包及 Colab 解包核验工具。

提供四个纯 CPU 子命令：
- pack：在本机将 #85 定稿的零穿帮离线自回放 CE 数据集（纯音频 ce_audio 与有声视频 ce_av）、零重合
  同输入在线 OPD 提示池（opd_pool：text / image / 无声 video，x_T = x_S）以及独立隔离评测集
  （#75 eval_av_180、#88 eval_42 与 #88 未见副语言探针 probe_13）打包为 4 份路径可移植的
  .tar.gz 压缩包（优先调用多线程 pigz，全部使用相对路径，零宿主路径硬编码），并写出 checksums.json
  与 bundle_summary.json。
- unpack：在 Colab 上按可选校验、单遍流式安全解包、自动改写全部 JSONL 清单与音视频 .json 元数据中的
  相对路径到当前虚拟机本地 SSD 绝对路径，重建 final_dataset/、11 个模块化 pools/、opd_pools/ 与
  benchmarks/ 目录，抽样解码核验音频/图像/视频张量，可选同步 #87 1.0 秒音频锚点代码（不改动基础模型
  processor_config.json），并写出 unpack_summary.json。
- verify-local：在解包目录上执行端到端完整性核验（全目录扫描确认零宿主路径残留、100% 媒体文件存在、
  CE 样本零教师 logits 字段、OPD 样本严格满足 x_T = x_S 且不含 Agent 题；传入 --model-dir 时实测
  加载融合 AutoProcessor 并在 1.0 秒时间锚点下跑通纯音频 chat、纯音频 cpt、有声视频 av、OPD text、
  OPD image、OPD video 六种模式的模型输入构造）。
- verify-checksums：按 checksums.json 单独核验目录内全部或指定 .tar.gz 文件的大小、MD5 与 SHA-256。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pipeline.audio_anchor import apply_audio_timestamp_interval
from pipeline.colab.t88_bundle import sync_model_anchor_code
from pipeline.eval import mm_media
from pipeline.opd.media import (
    build_prompt_inputs,
    build_student_inputs,
    build_teacher_inputs,
    content_modalities,
)
from pipeline.opd.store import read_jsonl

BUNDLE_NAMES = ("ce_audio", "ce_av", "opd_pool", "eval_av_180")
BUNDLE_FILENAMES = {
    "ce_audio": "t85-ce-audio.tar.gz",
    "ce_av": "t85-ce-av.tar.gz",
    "opd_pool": "t85-opd-pool.tar.gz",
    "eval_av_180": "t85-eval-av-180.tar.gz",
}
BUNDLE_TYPES = {
    "ce_audio": "t85_ce_audio",
    "ce_av": "t85_ce_av",
    "opd_pool": "t85_opd_pool",
    "eval_av_180": "t85_eval_av_180",
}

FORBIDDEN_HOST_PREFIXES = ("/mnt/virtualDisk", "/mnt/f", "/home/luoxiao")
PACK_FORBIDDEN_PREFIXES = ("/mnt/virtualDisk", "/mnt/f", "/home/luoxiao")

DEFAULT_T85_ROOT = Path("/mnt/virtualDisk/data/T85")
DEFAULT_EVAL_AV_180 = Path("/mnt/virtualDisk/data/T84/eval_av_180.jsonl")
DEFAULT_T88_EVAL_42 = Path(
    "/home/luoxiao/workspace/qwen3.5-asr-work/data/T88_v3/final_dataset_v2/replay_eval/rollout.jsonl"
)
DEFAULT_T88_PROBE_13 = Path(
    "/home/luoxiao/workspace/qwen3.5-asr-work/data/T88_v3/eval/paralinguistic_unseen_probe.json"
)
DEFAULT_T88_PROBE_AUDIO_DIR = Path(
    "/home/luoxiao/workspace/qwen3.5-asr-work/data/T88_v3/tts"
)
REPO_ROOT = Path(__file__).resolve().parents[2]
HASH_CHUNK_BYTES = 4 * 1024 * 1024

_BUSINESS_TEXT_KEYS = frozenset({
    "acoustic_desc",
    "category",
    "causal_table_text",
    "envelope_text",
    "meta_prompt",
    "original",
    "q",
    "question",
    "raw_text",
    "raw_window_text",
    "script",
    "source_transcript",
    "system",
    "system_text",
    "teacher_content",
    "teacher_system",
    "transcript",
    "user_text",
    "window_text",
})
_STRAY_PATH_KEY_RE = re.compile(pattern = r"(?:^|_)(?:path|file|source|dir|root|frames|prep)$")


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


def _clean_token(text: str, fallback: str = "misc") -> str:
    cleaned = re.sub(pattern = r"[^A-Za-z0-9_.-]", repl = "_", string = str(text or "")).strip("._")
    return cleaned or fallback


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


def _find_forbidden_in_text(
    text: str,
    prefixes: tuple[str, ...] = FORBIDDEN_HOST_PREFIXES,
    allow_root: Path | None = None,
) -> list[str]:
    probe = text
    if allow_root is not None:
        root_str = str(Path(allow_root).resolve())
        probe = probe.replace(root_str, "<DEST_ROOT>")
    return [prefix for prefix in prefixes if prefix in probe]


def _assert_no_forbidden_text(
    text: str,
    context: str,
    prefixes: tuple[str, ...] = FORBIDDEN_HOST_PREFIXES,
    allow_root: Path | None = None,
) -> None:
    hits = _find_forbidden_in_text(
        text = text,
        prefixes = prefixes,
        allow_root = allow_root,
    )
    if hits:
        raise ValueError(f"{context} 检测到残留宿主路径前缀：{hits}")


def _write_json_atomic(path: Path, data) -> None:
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


def _tar_bytes_info(name: str, data: bytes, mtime: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name = name)
    info.size = len(data)
    info.mtime = int(mtime)
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def _add_bytes_to_tar(
    archive: tarfile.TarFile,
    arcname: str,
    data: bytes,
    mtime: int,
) -> None:
    info = _tar_bytes_info(name = arcname, data = data, mtime = mtime)
    archive.addfile(tarinfo = info, fileobj = io.BytesIO(initial_bytes = data))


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


def _write_tar_gz_bundle(
    tar_path: Path,
    bundle_meta_arcname: str,
    bundle_meta: dict,
    jsonl_members: list[tuple[str, list[dict]]],
    json_members: list[tuple[str, object]],
    rel_to_bytes: dict[str, bytes],
    rel_to_src: dict[str, Path],
    pigz_threads: int = 16,
    compress_level: int = 1,
) -> int:
    """将元数据、JSONL 清单、改写后的内存文件与原始媒体流式打包为 .tar.gz。

    bundle_meta.json 固定作为第 1 个 tar 成员写入，支持后续毫秒级读取包头元数据而无需扫完全包。
    优先使用 pigz 多线程压缩，未安装 pigz 时依次回退系统 gzip 与 Python 标准库 tarfile w:gz。
    """
    tar_path = Path(tar_path)
    tar_path.parent.mkdir(parents = True, exist_ok = True)
    tmp_tar = tar_path.with_name(name = tar_path.name + ".tmp")
    mtime = int(time.time())
    file_count = 0

    meta_bytes = (
        json.dumps(obj = bundle_meta, ensure_ascii = False, indent = 2) + "\n"
    ).encode(encoding = "utf-8")
    _assert_no_forbidden_text(
        text = meta_bytes.decode(encoding = "utf-8"),
        context = bundle_meta_arcname,
        prefixes = PACK_FORBIDDEN_PREFIXES,
    )

    prepared_jsonls: list[tuple[str, bytes]] = []
    for arcname, rows in jsonl_members:
        text = "".join(json.dumps(obj = row, ensure_ascii = False) + "\n" for row in rows)
        _assert_no_forbidden_text(
            text = text,
            context = arcname,
            prefixes = PACK_FORBIDDEN_PREFIXES,
        )
        prepared_jsonls.append((arcname, text.encode(encoding = "utf-8")))

    prepared_jsons: list[tuple[str, bytes]] = []
    for arcname, obj in json_members:
        text = json.dumps(obj = obj, ensure_ascii = False, indent = 2) + "\n"
        _assert_no_forbidden_text(
            text = text,
            context = arcname,
            prefixes = PACK_FORBIDDEN_PREFIXES,
        )
        prepared_jsons.append((arcname, text.encode(encoding = "utf-8")))

    def _populate_archive(archive: tarfile.TarFile) -> int:
        count = 0
        _add_bytes_to_tar(
            archive = archive,
            arcname = bundle_meta_arcname,
            data = meta_bytes,
            mtime = mtime,
        )
        count += 1
        for arcname, payload in prepared_jsonls:
            _add_bytes_to_tar(
                archive = archive,
                arcname = arcname,
                data = payload,
                mtime = mtime,
            )
            count += 1
        for arcname, payload in prepared_jsons:
            _add_bytes_to_tar(
                archive = archive,
                arcname = arcname,
                data = payload,
                mtime = mtime,
            )
            count += 1
        for rel in sorted(rel_to_bytes):
            _add_bytes_to_tar(
                archive = archive,
                arcname = rel,
                data = rel_to_bytes[rel],
                mtime = mtime,
            )
            count += 1
        for rel in sorted(rel_to_src):
            _add_file_to_tar(
                archive = archive,
                src_path = rel_to_src[rel],
                arcname = rel,
            )
            count += 1
        return count

    pigz_bin = shutil.which(cmd = "pigz")
    gzip_bin = shutil.which(cmd = "gzip")
    compressor_cmd: list[str] | None = None
    if pigz_bin:
        compressor_cmd = [pigz_bin, "-p", str(max(1, int(pigz_threads))), f"-{int(compress_level)}"]
    elif gzip_bin:
        compressor_cmd = [gzip_bin, f"-{int(compress_level)}"]

    try:
        if compressor_cmd is not None:
            with open(file = tmp_tar, mode = "wb") as out_handle:
                proc = subprocess.Popen(
                    args = compressor_cmd,
                    stdin = subprocess.PIPE,
                    stdout = out_handle,
                    stderr = subprocess.PIPE,
                )
                err_bytes = b""
                try:
                    assert proc.stdin is not None
                    with tarfile.open(fileobj = proc.stdin, mode = "w|") as archive:
                        file_count = _populate_archive(archive = archive)
                    proc.stdin.close()
                    proc.stdin = None
                    _, err_bytes = proc.communicate()
                except BaseException:
                    if proc.stdin is not None and not proc.stdin.closed:
                        proc.stdin.close()
                    proc.kill()
                    proc.wait()
                    raise
                if proc.returncode != 0:
                    err_msg = err_bytes.decode(encoding = "utf-8", errors = "replace").strip()
                    raise RuntimeError(f"压缩进程失败（exit = {proc.returncode}）：{err_msg}")
        else:
            with tarfile.open(
                name = tmp_tar,
                mode = "w:gz",
                compresslevel = int(compress_level),
            ) as archive:
                file_count = _populate_archive(archive = archive)
        tmp_tar.replace(target = tar_path)
    finally:
        tmp_tar.unlink(missing_ok = True)

    return file_count


def _inspect_existing_tar_gz(
    tar_path: Path,
    bundle_type: str,
    meta_member: str,
) -> dict:
    """读取已存在 .tar.gz 的包头 bundle_meta.json 并计算哈希，避免重打包。"""
    bundle_meta: dict | None = None
    with tarfile.open(name = tar_path, mode = "r|gz") as archive:
        for member in archive:
            if member.name == meta_member:
                extracted = archive.extractfile(member = member)
                if extracted is not None:
                    bundle_meta = json.loads(
                        s = extracted.read().decode(encoding = "utf-8"),
                    )
                break
    if not isinstance(bundle_meta, dict):
        raise ValueError(f"{tar_path} 中未找到元数据成员 {meta_member}")
    hashes = _hash_file(path = tar_path)
    return {
        "bundle_type": bundle_type,
        "filename": tar_path.name,
        "file_count": int(bundle_meta.get("file_count") or 0),
        "created_at": str(bundle_meta.get("created_at") or _utc_now_iso()),
        "meta": bundle_meta,
        **hashes,
    }


def _validate_tar_member(member: tarfile.TarInfo, dest: Path) -> None:
    mpath = Path(member.name)
    if mpath.is_absolute() or ".." in mpath.parts:
        raise ValueError(f"压缩包包含非法成员路径：{member.name}")
    if member.issym() or member.islnk():
        raise ValueError(f"压缩包包含不支持的链接成员：{member.name}")
    target = (dest / mpath).resolve()
    try:
        target.relative_to(dest)
    except ValueError as err:
        raise ValueError(f"压缩包成员越界：{member.name}") from err


def _safe_extract_tar_gz(tar_path: Path, dest: Path) -> int:
    """单遍流式安全解压 .tar.gz（或标准 .tar），逐成员校验路径边界后再落盘。"""
    tar_path = Path(tar_path).resolve()
    dest = Path(dest).resolve()
    dest.mkdir(parents = True, exist_ok = True)
    extracted_files = 0

    is_gz = tar_path.name.endswith(".tar.gz") or tar_path.name.endswith(".tgz")
    pigz_bin = shutil.which(cmd = "pigz") if is_gz else None
    gzip_bin = shutil.which(cmd = "gzip") if is_gz else None
    decomp_cmd: list[str] | None = None
    if pigz_bin:
        decomp_cmd = [pigz_bin, "-dc", str(tar_path)]
    elif gzip_bin:
        decomp_cmd = [gzip_bin, "-dc", str(tar_path)]

    if decomp_cmd is not None:
        proc = subprocess.Popen(
            args = decomp_cmd,
            stdout = subprocess.PIPE,
            stderr = subprocess.PIPE,
        )
        try:
            assert proc.stdout is not None
            with tarfile.open(fileobj = proc.stdout, mode = "r|") as archive:
                for member in archive:
                    _validate_tar_member(member = member, dest = dest)
                    if member.isfile():
                        extracted_files += 1
                    archive.extract(member = member, path = dest, filter = "data")
            proc.stdout.close()
            proc.stdout = None
            err_bytes = proc.stderr.read() if proc.stderr is not None else b""
            if proc.stderr is not None:
                proc.stderr.close()
                proc.stderr = None
            ret = proc.wait()
            if ret != 0:
                err_msg = err_bytes.decode(encoding = "utf-8", errors = "replace").strip()
                raise RuntimeError(f"解压 {tar_path.name} 失败（exit = {ret}）：{err_msg}")
        except BaseException:
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()
            if proc.stderr is not None and not proc.stderr.closed:
                proc.stderr.close()
            proc.kill()
            proc.wait()
            raise
        return extracted_files

    mode = "r|gz" if is_gz else "r|"
    with tarfile.open(name = tar_path, mode = mode) as archive:
        for member in archive:
            _validate_tar_member(member = member, dest = dest)
            if member.isfile():
                extracted_files += 1
            archive.extract(member = member, path = dest, filter = "data")
    return extracted_files


def _split_compound_suffix(filename: str) -> tuple[str, str]:
    for suffix in (".frames.npy", ".audio.npy"):
        if filename.endswith(suffix):
            return filename[: -len(suffix)], suffix
    p = Path(filename)
    return p.stem, p.suffix


def _assign_rel_file(
    src_path: Path,
    rel_dir: str,
    src_to_rel: dict[Path, str],
    rel_to_src: dict[str, Path],
    reserved_rels: set[str],
) -> str:
    resolved = src_path.resolve()
    if resolved in src_to_rel:
        return src_to_rel[resolved]
    stem, suffix = _split_compound_suffix(filename = src_path.name)
    candidate = f"{rel_dir}/{stem}{suffix}"
    if candidate in reserved_rels and rel_to_src.get(candidate) != resolved:
        digest = hashlib.sha256(data = str(resolved).encode(encoding = "utf-8")).hexdigest()[:8]
        candidate = f"{rel_dir}/{stem}_{digest}{suffix}"
    src_to_rel[resolved] = candidate
    rel_to_src[candidate] = resolved
    reserved_rels.add(candidate)
    return candidate


def _strip_stray_host_fields(
    copied: dict,
    keep_keys: set[str],
    exact_rewrites: dict[str, str],
) -> None:
    for key in list(copied.keys()):
        if key in keep_keys or key in _BUSINESS_TEXT_KEYS:
            continue
        val = copied[key]
        if isinstance(val, str):
            if val in exact_rewrites:
                copied[key] = exact_rewrites[val]
            elif any(prefix in val for prefix in PACK_FORBIDDEN_PREFIXES):
                del copied[key]
            elif Path(val).is_absolute() and _STRAY_PATH_KEY_RE.search(string = key) is not None:
                del copied[key]
        elif isinstance(val, (dict, list)):
            serialized = json.dumps(obj = val, ensure_ascii = False)
            if any(prefix in serialized for prefix in PACK_FORBIDDEN_PREFIXES):
                del copied[key]


def _assert_clean_ce_row(row: dict, context: str) -> None:
    for key in row:
        if "teacher" in key or "top32" in key or "top64" in key:
            raise ValueError(f"{context} 离线 CE 样本不允许携带特权教师字段：{key}")
    gen_ids = row.get("gen_ids")
    if not isinstance(gen_ids, list) or len(gen_ids) == 0:
        raise ValueError(f"{context} 离线 CE 样本缺少非空 gen_ids")


def _decode_audio_sample(path: Path) -> tuple[str, int, float]:
    """实际解码一条音频并校验 16 kHz 非空有限波形，优先 soundfile，回退 torchcodec。"""
    try:
        import soundfile as sf

        wave, sample_rate = sf.read(file = str(path), dtype = "float32")
        if int(sample_rate) != mm_media.SAMPLING_RATE:
            raise ValueError(
                f"{path} 采样率为 {sample_rate}，期望 {mm_media.SAMPLING_RATE}",
            )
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


def _estimate_image_tokens_from_file(path: Path) -> int:
    from PIL import Image

    with Image.open(fp = path) as handle:
        target_h, target_w = mm_media.image_target_size(
            height = handle.height,
            width = handle.width,
        )
    return int(mm_media.image_tokens(height = target_h, width = target_w))


def _rewrite_audio_row_for_pack(
    row: dict,
    subdir: str,
    base_dir: Path,
    src_to_rel: dict[Path, str],
    rel_to_src: dict[str, Path],
    reserved_rels: set[str],
    require_gen_ids: bool = True,
) -> dict:
    sid = str(row.get("sample_id") or "")
    if require_gen_ids:
        _assert_clean_ce_row(row = row, context = f"ce_audio ({sid})")
    student_content = row.get("student_content") or []
    modalities = content_modalities(content = student_content)
    if modalities != {"audio"}:
        raise ValueError(f"{sid} 期望纯音频模态，实际 student_content 模态为 {sorted(modalities)}")

    copied = copy.deepcopy(row)
    exact_rewrites: dict[str, str] = {}
    new_content: list[dict] = []
    primary_rel: str | None = None
    rel_dir = f"media/ce_audio/{_clean_token(text = subdir)}"

    for part in student_content:
        p_copy = dict(part)
        if p_copy.get("type") == "audio":
            raw_p = str(p_copy.get("path") or "")
            if not raw_p:
                raise ValueError(f"{sid} 缺少音频路径")
            src = Path(raw_p)
            if not src.is_absolute():
                src = (base_dir / src).resolve()
            if not src.is_file():
                raise FileNotFoundError(f"音频文件不存在：{src}（sample_id = {sid}）")
            if p_copy.get("duration") is None:
                _, _, dur_s = _decode_audio_sample(path = src)
                p_copy["duration"] = dur_s
            else:
                p_copy["duration"] = float(p_copy["duration"])
            rel = _assign_rel_file(
                src_path = src,
                rel_dir = rel_dir,
                src_to_rel = src_to_rel,
                rel_to_src = rel_to_src,
                reserved_rels = reserved_rels,
            )
            exact_rewrites[raw_p] = rel
            exact_rewrites[str(src)] = rel
            exact_rewrites[str(src.resolve())] = rel
            p_copy["path"] = rel
            if primary_rel is None:
                primary_rel = rel
        new_content.append(p_copy)
    copied["student_content"] = new_content

    if copied.get("audio_path"):
        raw_ap = str(copied["audio_path"])
        if raw_ap in exact_rewrites:
            copied["audio_path"] = exact_rewrites[raw_ap]
        elif primary_rel is not None:
            copied["audio_path"] = primary_rel

    _strip_stray_host_fields(
        copied = copied,
        keep_keys = {"student_content", "audio_path"},
        exact_rewrites = exact_rewrites,
    )
    return copied


def _load_probe_13_rows_for_pack(
    probe_json_path: Path,
    probe_audio_dir: Path,
    src_to_rel: dict[Path, str],
    rel_to_src: dict[str, Path],
    reserved_rels: set[str],
) -> list[dict]:
    raw_items = json.loads(s = Path(probe_json_path).read_text(encoding = "utf-8"))
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError(f"副语言探针文件格式异常或为空：{probe_json_path}")

    audio_index: dict[str, Path] = {}
    if probe_audio_dir.is_dir():
        for flac in sorted(probe_audio_dir.rglob(pattern = "*.flac")):
            audio_index.setdefault(flac.stem, flac.resolve())

    probe_rows: list[dict] = []
    for item in raw_items:
        sid = str(item.get("sample_id") or "")
        if not sid:
            raise ValueError(f"{probe_json_path} 存在缺少 sample_id 的条目")
        flac_path: Path | None = None
        if item.get("audio_path"):
            cand = Path(str(item["audio_path"]))
            if not cand.is_absolute():
                cand = (probe_json_path.parent / cand).resolve()
            if cand.is_file():
                flac_path = cand.resolve()
        if flac_path is None:
            flac_path = audio_index.get(sid)
        if flac_path is None or not flac_path.is_file():
            raise FileNotFoundError(
                f"未找到副语言探针 {sid} 的音频文件（查找目录：{probe_audio_dir}）",
            )
        _, _, dur_s = _decode_audio_sample(path = flac_path)
        question = str(item.get("question") or "")
        base_row = {
            "sample_id": sid,
            "modality": "audio",
            "prompt_format": "chat",
            "thinking": bool(item.get("thinking", False)),
            "lang": item.get("lang"),
            "category": item.get("category"),
            "script": item.get("script"),
            "question": question,
            "acoustic_desc": item.get("acoustic_desc"),
            "duration_s": dur_s,
            "audio_path": str(flac_path),
            "student_content": [
                {"type": "audio", "path": str(flac_path), "duration": dur_s},
                {"type": "text", "text": question},
            ],
        }
        rewritten = _rewrite_audio_row_for_pack(
            row = base_row,
            subdir = "t88_probe_13",
            base_dir = probe_json_path.parent,
            src_to_rel = src_to_rel,
            rel_to_src = rel_to_src,
            reserved_rels = reserved_rels,
            require_gen_ids = False,
        )
        probe_rows.append(rewritten)
    return probe_rows


def _rewrite_av_prep_for_pack(
    prep: dict,
    rel_dir: str,
    base_dir: Path,
    row_tokens: int | None,
    part_tokens: int | None,
    src_to_rel: dict[Path, str],
    rel_to_src: dict[str, Path],
    meta_src_to_rel: dict[Path, str],
    rel_to_bytes: dict[str, bytes],
    reserved_rels: set[str],
    context: str,
) -> tuple[dict, int]:
    if not isinstance(prep, dict):
        raise ValueError(f"{context} 的 av 片段缺少 prep 字典")
    raw_frames = str(prep.get("frames") or "")
    raw_audio = str(prep.get("audio") or "")
    raw_meta = str(prep.get("meta") or "")
    if not (raw_frames and raw_audio and raw_meta):
        raise ValueError(f"{context} 的 av.prep 缺少 frames / audio / meta 字段")

    frames_src = Path(raw_frames) if Path(raw_frames).is_absolute() else (base_dir / raw_frames).resolve()
    audio_src = Path(raw_audio) if Path(raw_audio).is_absolute() else (base_dir / raw_audio).resolve()
    meta_src = Path(raw_meta) if Path(raw_meta).is_absolute() else (base_dir / raw_meta).resolve()
    for label, fpath in (("frames", frames_src), ("audio", audio_src), ("meta", meta_src)):
        if not fpath.is_file():
            raise FileNotFoundError(f"{context} 的 av.prep.{label} 文件不存在：{fpath}")

    frames_rel = _assign_rel_file(
        src_path = frames_src,
        rel_dir = rel_dir,
        src_to_rel = src_to_rel,
        rel_to_src = rel_to_src,
        reserved_rels = reserved_rels,
    )
    audio_rel = _assign_rel_file(
        src_path = audio_src,
        rel_dir = rel_dir,
        src_to_rel = src_to_rel,
        rel_to_src = rel_to_src,
        reserved_rels = reserved_rels,
    )

    meta_obj = json.loads(s = meta_src.read_text(encoding = "utf-8"))
    if not isinstance(meta_obj, dict):
        raise ValueError(f"{context} 的元数据文件格式异常：{meta_src}")
    resolved_tokens = (
        part_tokens
        or row_tokens
        or meta_obj.get("av_tokens")
        or meta_obj.get("tokens")
    )
    if resolved_tokens is None or int(resolved_tokens) <= 0:
        raise ValueError(f"{context} 缺少正整数 av_tokens")
    tokens_int = int(resolved_tokens)

    meta_resolved = meta_src.resolve()
    if meta_resolved in meta_src_to_rel:
        meta_rel = meta_src_to_rel[meta_resolved]
    else:
        stem, suffix = _split_compound_suffix(filename = meta_src.name)
        candidate = f"{rel_dir}/{stem}{suffix}"
        if candidate in reserved_rels:
            digest = hashlib.sha256(
                data = str(meta_resolved).encode(encoding = "utf-8"),
            ).hexdigest()[:8]
            candidate = f"{rel_dir}/{stem}_{digest}{suffix}"
        meta_clean = dict(meta_obj)
        meta_clean["frames"] = frames_rel
        meta_clean["audio"] = audio_rel
        meta_clean["av_tokens"] = tokens_int
        for mkey in list(meta_clean.keys()):
            mval = meta_clean[mkey]
            if isinstance(mval, str) and any(p in mval for p in PACK_FORBIDDEN_PREFIXES):
                del meta_clean[mkey]
        meta_text = json.dumps(obj = meta_clean, ensure_ascii = False, indent = 2) + "\n"
        _assert_no_forbidden_text(
            text = meta_text,
            context = f"{candidate} (from {meta_src})",
            prefixes = PACK_FORBIDDEN_PREFIXES,
        )
        meta_src_to_rel[meta_resolved] = candidate
        rel_to_bytes[candidate] = meta_text.encode(encoding = "utf-8")
        reserved_rels.add(candidate)
        meta_rel = candidate

    new_prep = {
        "frames": frames_rel,
        "audio": audio_rel,
        "meta": meta_rel,
    }
    return new_prep, tokens_int


def _rewrite_ce_av_row_for_pack(
    row: dict,
    base_dir: Path,
    src_to_rel: dict[Path, str],
    rel_to_src: dict[str, Path],
    meta_src_to_rel: dict[Path, str],
    rel_to_bytes: dict[str, bytes],
    reserved_rels: set[str],
) -> dict:
    sid = str(row.get("sample_id") or "")
    _assert_clean_ce_row(row = row, context = f"ce_av ({sid})")
    student_content = row.get("student_content") or []
    modalities = content_modalities(content = student_content)
    if modalities != {"av"}:
        raise ValueError(f"{sid} 期望 av 模态，实际 student_content 模态为 {sorted(modalities)}")

    copied = copy.deepcopy(row)
    subpool = _clean_token(text = str(row.get("subpool_tag") or f"pool{row.get('pool') or 'av'}"))
    rel_dir = f"media/ce_av/{subpool}"
    new_content: list[dict] = []
    resolved_av_tokens: int | None = None

    for part in student_content:
        p_copy = dict(part)
        if p_copy.get("type") == "av":
            p_copy.pop("path", None)
            new_prep, tok = _rewrite_av_prep_for_pack(
                prep = p_copy.get("prep") or {},
                rel_dir = rel_dir,
                base_dir = base_dir,
                row_tokens = int(row["av_tokens"]) if row.get("av_tokens") is not None else None,
                part_tokens = int(p_copy["tokens"]) if p_copy.get("tokens") is not None else None,
                src_to_rel = src_to_rel,
                rel_to_src = rel_to_src,
                meta_src_to_rel = meta_src_to_rel,
                rel_to_bytes = rel_to_bytes,
                reserved_rels = reserved_rels,
                context = f"ce_av ({sid})",
            )
            p_copy["prep"] = new_prep
            p_copy["tokens"] = tok
            resolved_av_tokens = tok
        new_content.append(p_copy)

    copied["student_content"] = new_content
    if resolved_av_tokens is not None:
        copied["av_tokens"] = resolved_av_tokens

    _strip_stray_host_fields(
        copied = copied,
        keep_keys = {"student_content"},
        exact_rewrites = {},
    )
    return copied


def _rewrite_opd_row_for_pack(
    row: dict,
    base_dir: Path,
    src_to_rel: dict[Path, str],
    rel_to_src: dict[str, Path],
    reserved_rels: set[str],
) -> dict:
    sid = str(row.get("sample_id") or "")
    modality = str(row.get("modality") or "")
    if modality not in ("text", "image", "video"):
        raise ValueError(f"OPD 样本 {sid} 模态不在 (text, image, video) 内：{modality}")

    source_kind = str(row.get("source_kind") or "").lower()
    if "agent" in source_kind or "agent" in str(row.get("subpool_tag") or "").lower():
        raise ValueError(f"OPD 提示池发现未授权的 Agent 样本：{sid}（source_kind = {source_kind}）")

    student_content = row.get("student_content") or []
    teacher_content = row.get("teacher_content") or []
    if student_content != teacher_content:
        raise ValueError(f"OPD 样本 {sid} 违反同输入约束（student_content != teacher_content）")
    if (row.get("system") or "") != (row.get("teacher_system") or ""):
        raise ValueError(f"OPD 样本 {sid} 违反同输入约束（system != teacher_system）")

    copied = copy.deepcopy(row)
    exact_rewrites: dict[str, str] = {}
    new_student: list[dict] = []

    for part in student_content:
        p_copy = dict(part)
        kind = p_copy.get("type")
        if kind == "text":
            new_student.append(p_copy)
        elif kind == "image":
            raw_p = str(p_copy.get("path") or "")
            if not raw_p:
                raise ValueError(f"OPD 图像样本 {sid} 缺少 path")
            src = Path(raw_p) if Path(raw_p).is_absolute() else (base_dir / raw_p).resolve()
            if not src.is_file():
                raise FileNotFoundError(f"OPD 图像文件不存在：{src}（sample_id = {sid}）")
            if p_copy.get("tokens") is None:
                p_copy["tokens"] = _estimate_image_tokens_from_file(path = src)
            else:
                p_copy["tokens"] = int(p_copy["tokens"])
            rel = _assign_rel_file(
                src_path = src,
                rel_dir = "media/opd_image",
                src_to_rel = src_to_rel,
                rel_to_src = rel_to_src,
                reserved_rels = reserved_rels,
            )
            exact_rewrites[raw_p] = rel
            exact_rewrites[str(src)] = rel
            exact_rewrites[str(src.resolve())] = rel
            p_copy["path"] = rel
            new_student.append(p_copy)
        elif kind == "video":
            raw_f = str(p_copy.get("frames") or "")
            if not raw_f:
                raise ValueError(f"OPD 无声视频样本 {sid} 缺少 frames")
            src = Path(raw_f) if Path(raw_f).is_absolute() else (base_dir / raw_f).resolve()
            if not src.is_file():
                raise FileNotFoundError(f"OPD 视频帧文件不存在：{src}（sample_id = {sid}）")
            if not isinstance(p_copy.get("meta"), dict):
                raise ValueError(f"OPD 无声视频样本 {sid} 缺少内联 meta 字典")
            _assert_no_forbidden_text(
                text = json.dumps(obj = p_copy["meta"], ensure_ascii = False),
                context = f"opd video meta ({sid})",
                prefixes = PACK_FORBIDDEN_PREFIXES,
            )
            rel = _assign_rel_file(
                src_path = src,
                rel_dir = "media/opd_video",
                src_to_rel = src_to_rel,
                rel_to_src = rel_to_src,
                reserved_rels = reserved_rels,
            )
            exact_rewrites[raw_f] = rel
            exact_rewrites[str(src)] = rel
            exact_rewrites[str(src.resolve())] = rel
            p_copy["frames"] = rel
            new_student.append(p_copy)
        else:
            raise ValueError(f"OPD 样本 {sid} 包含不支持的片段类型：{kind}")

    copied["student_content"] = new_student
    copied["teacher_content"] = copy.deepcopy(new_student)
    if copied.get("image_path") and str(copied["image_path"]) in exact_rewrites:
        copied["image_path"] = exact_rewrites[str(copied["image_path"])]
    if copied.get("video_frames") and str(copied["video_frames"]) in exact_rewrites:
        copied["video_frames"] = exact_rewrites[str(copied["video_frames"])]

    _strip_stray_host_fields(
        copied = copied,
        keep_keys = {"student_content", "teacher_content"},
        exact_rewrites = exact_rewrites,
    )
    return copied


def _rewrite_eval_av_180_row_for_pack(
    row: dict,
    base_dir: Path,
    src_to_rel: dict[Path, str],
    rel_to_src: dict[str, Path],
    meta_src_to_rel: dict[Path, str],
    rel_to_bytes: dict[str, bytes],
    reserved_rels: set[str],
) -> dict:
    sid = str(row.get("sample_id") or "")
    student_content = row.get("student_content") or []
    modalities = content_modalities(content = student_content)
    if modalities != {"av"}:
        raise ValueError(f"eval_av_180 ({sid}) 期望 av 模态，实际为 {sorted(modalities)}")

    copied = copy.deepcopy(row)
    rel_dir = "media/eval_av_180"
    new_student: list[dict] = []
    frames_rel_used: str | None = None
    prep_used: dict | None = None
    tokens_used: int | None = None

    for part in student_content:
        p_copy = dict(part)
        if p_copy.get("type") == "av":
            p_copy.pop("path", None)
            new_prep, tok = _rewrite_av_prep_for_pack(
                prep = p_copy.get("prep") or {},
                rel_dir = rel_dir,
                base_dir = base_dir,
                row_tokens = int(row["av_tokens"]) if row.get("av_tokens") is not None else None,
                part_tokens = int(p_copy["tokens"]) if p_copy.get("tokens") is not None else None,
                src_to_rel = src_to_rel,
                rel_to_src = rel_to_src,
                meta_src_to_rel = meta_src_to_rel,
                rel_to_bytes = rel_to_bytes,
                reserved_rels = reserved_rels,
                context = f"eval_av_180 ({sid})",
            )
            p_copy["prep"] = new_prep
            p_copy["tokens"] = tok
            frames_rel_used = new_prep["frames"]
            prep_used = dict(new_prep)
            tokens_used = tok
        new_student.append(p_copy)
    copied["student_content"] = new_student

    if isinstance(copied.get("teacher_content"), list):
        new_teacher: list[dict] = []
        for part in copied["teacher_content"]:
            t_copy = dict(part)
            if t_copy.get("type") == "video":
                if frames_rel_used is not None:
                    t_copy["frames"] = frames_rel_used
                else:
                    raw_f = str(t_copy.get("frames") or "")
                    f_src = Path(raw_f) if Path(raw_f).is_absolute() else (base_dir / raw_f).resolve()
                    t_copy["frames"] = _assign_rel_file(
                        src_path = f_src,
                        rel_dir = rel_dir,
                        src_to_rel = src_to_rel,
                        rel_to_src = rel_to_src,
                        reserved_rels = reserved_rels,
                    )
            new_teacher.append(t_copy)
        copied["teacher_content"] = new_teacher

    if tokens_used is not None:
        copied["av_tokens"] = tokens_used
    if prep_used is not None:
        copied["av_prep"] = prep_used
    if frames_rel_used is not None and "video_frames" in copied:
        copied["video_frames"] = frames_rel_used

    for drop_key in ("av_source_path", "audio_path"):
        copied.pop(drop_key, None)

    _strip_stray_host_fields(
        copied = copied,
        keep_keys = {"student_content", "teacher_content", "av_prep", "video_frames"},
        exact_rewrites = {},
    )
    return copied


def pack_ce_audio(
    train_jsonl: Path,
    eval_jsonl: Path,
    out_dir: Path,
    t88_eval_42: Path | None = DEFAULT_T88_EVAL_42,
    t88_probe_13: Path | None = DEFAULT_T88_PROBE_13,
    t88_probe_audio_dir: Path = DEFAULT_T88_PROBE_AUDIO_DIR,
    overwrite: bool = False,
    pigz_threads: int = 16,
) -> dict:
    """打包 #85 纯音频离线 CE 训练/验证集以及 #88 eval_42 与 probe_13 独立评测集。"""
    out_dir = Path(out_dir)
    tar_path = out_dir / BUNDLE_FILENAMES["ce_audio"]
    meta_arcname = "manifests/ce_audio/bundle_meta.json"
    if tar_path.is_file() and not overwrite:
        return _inspect_existing_tar_gz(
            tar_path = tar_path,
            bundle_type = BUNDLE_TYPES["ce_audio"],
            meta_member = meta_arcname,
        )

    src_to_rel: dict[Path, str] = {}
    rel_to_src: dict[str, Path] = {}
    reserved_rels: set[str] = set()

    raw_train = read_jsonl(path = Path(train_jsonl))
    raw_eval = read_jsonl(path = Path(eval_jsonl))
    train_audio: list[dict] = []
    eval_audio: list[dict] = []
    subpool_counts: Counter = Counter()

    for idx, row in enumerate(raw_train):
        if str(row.get("modality") or "") != "audio":
            continue
        subdir = str(row.get("subpool_tag") or f"pool_{row.get('pool') or 'audio'}")
        rewritten = _rewrite_audio_row_for_pack(
            row = row,
            subdir = subdir,
            base_dir = Path(train_jsonl).parent,
            src_to_rel = src_to_rel,
            rel_to_src = rel_to_src,
            reserved_rels = reserved_rels,
            require_gen_ids = True,
        )
        rewritten["_split_index"] = idx
        train_audio.append(rewritten)
        subpool_counts[subdir] += 1

    for idx, row in enumerate(raw_eval):
        if str(row.get("modality") or "") != "audio":
            continue
        subdir = str(row.get("subpool_tag") or f"pool_{row.get('pool') or 'audio'}")
        rewritten = _rewrite_audio_row_for_pack(
            row = row,
            subdir = subdir,
            base_dir = Path(eval_jsonl).parent,
            src_to_rel = src_to_rel,
            rel_to_src = rel_to_src,
            reserved_rels = reserved_rels,
            require_gen_ids = True,
        )
        rewritten["_split_index"] = idx
        eval_audio.append(rewritten)
        subpool_counts[subdir] += 1

    if not train_audio:
        raise ValueError(f"{train_jsonl} 中未找到任何 modality == 'audio' 的样本")

    eval_42_rows: list[dict] = []
    if t88_eval_42 is not None and Path(t88_eval_42).is_file():
        for row in read_jsonl(path = Path(t88_eval_42)):
            eval_42_rows.append(
                _rewrite_audio_row_for_pack(
                    row = row,
                    subdir = "t88_eval_42",
                    base_dir = Path(t88_eval_42).parent,
                    src_to_rel = src_to_rel,
                    rel_to_src = rel_to_src,
                    reserved_rels = reserved_rels,
                    require_gen_ids = True,
                )
            )

    probe_13_rows: list[dict] = []
    if t88_probe_13 is not None and Path(t88_probe_13).is_file():
        probe_13_rows = _load_probe_13_rows_for_pack(
            probe_json_path = Path(t88_probe_13),
            probe_audio_dir = Path(t88_probe_audio_dir),
            src_to_rel = src_to_rel,
            rel_to_src = rel_to_src,
            reserved_rels = reserved_rels,
        )

    jsonl_members: list[tuple[str, list[dict]]] = [
        ("manifests/ce_audio/replay_train.jsonl", train_audio),
        ("manifests/ce_audio/replay_eval.jsonl", eval_audio),
    ]
    if eval_42_rows:
        jsonl_members.append(("manifests/ce_audio/t88_eval_42.jsonl", eval_42_rows))
    if probe_13_rows:
        jsonl_members.append(("manifests/ce_audio/t88_probe_13.jsonl", probe_13_rows))

    media_bytes = sum(int(p.stat().st_size) for p in rel_to_src.values())
    expected_file_count = 1 + len(jsonl_members) + len(rel_to_src)
    created_at = _utc_now_iso()
    bundle_meta = {
        "bundle_type": BUNDLE_TYPES["ce_audio"],
        "train_rows": len(train_audio),
        "eval_rows": len(eval_audio),
        "total_ce_audio_rows": len(train_audio) + len(eval_audio),
        "t88_eval_42_rows": len(eval_42_rows),
        "t88_probe_13_rows": len(probe_13_rows),
        "by_subpool": dict(sorted(subpool_counts.items())),
        "unique_audio_files": len(rel_to_src),
        "uncompressed_media_bytes": media_bytes,
        "file_count": expected_file_count,
        "created_at": created_at,
    }

    file_count = _write_tar_gz_bundle(
        tar_path = tar_path,
        bundle_meta_arcname = meta_arcname,
        bundle_meta = bundle_meta,
        jsonl_members = jsonl_members,
        json_members = [],
        rel_to_bytes = {},
        rel_to_src = rel_to_src,
        pigz_threads = pigz_threads,
    )
    hashes = _hash_file(path = tar_path)
    return {
        "bundle_type": BUNDLE_TYPES["ce_audio"],
        "filename": tar_path.name,
        "file_count": file_count,
        "created_at": created_at,
        "meta": bundle_meta,
        **hashes,
    }


def pack_ce_av(
    train_jsonl: Path,
    eval_jsonl: Path,
    out_dir: Path,
    overwrite: bool = False,
    pigz_threads: int = 16,
) -> dict:
    """打包 #85 有声视频离线 CE 训练/验证集及其预处理 .frames.npy / .audio.npy / .json。"""
    out_dir = Path(out_dir)
    tar_path = out_dir / BUNDLE_FILENAMES["ce_av"]
    meta_arcname = "manifests/ce_av/bundle_meta.json"
    if tar_path.is_file() and not overwrite:
        return _inspect_existing_tar_gz(
            tar_path = tar_path,
            bundle_type = BUNDLE_TYPES["ce_av"],
            meta_member = meta_arcname,
        )

    src_to_rel: dict[Path, str] = {}
    rel_to_src: dict[str, Path] = {}
    meta_src_to_rel: dict[Path, str] = {}
    rel_to_bytes: dict[str, bytes] = {}
    reserved_rels: set[str] = set()

    raw_train = read_jsonl(path = Path(train_jsonl))
    raw_eval = read_jsonl(path = Path(eval_jsonl))
    train_av: list[dict] = []
    eval_av: list[dict] = []
    subpool_counts: Counter = Counter()

    for idx, row in enumerate(raw_train):
        if str(row.get("modality") or "") != "av":
            continue
        rewritten = _rewrite_ce_av_row_for_pack(
            row = row,
            base_dir = Path(train_jsonl).parent,
            src_to_rel = src_to_rel,
            rel_to_src = rel_to_src,
            meta_src_to_rel = meta_src_to_rel,
            rel_to_bytes = rel_to_bytes,
            reserved_rels = reserved_rels,
        )
        rewritten["_split_index"] = idx
        train_av.append(rewritten)
        subpool_counts[str(row.get("subpool_tag") or "av")] += 1

    for idx, row in enumerate(raw_eval):
        if str(row.get("modality") or "") != "av":
            continue
        rewritten = _rewrite_ce_av_row_for_pack(
            row = row,
            base_dir = Path(eval_jsonl).parent,
            src_to_rel = src_to_rel,
            rel_to_src = rel_to_src,
            meta_src_to_rel = meta_src_to_rel,
            rel_to_bytes = rel_to_bytes,
            reserved_rels = reserved_rels,
        )
        rewritten["_split_index"] = idx
        eval_av.append(rewritten)
        subpool_counts[str(row.get("subpool_tag") or "av")] += 1

    if not train_av:
        raise ValueError(f"{train_jsonl} 中未找到任何 modality == 'av' 的样本")

    jsonl_members = [
        ("manifests/ce_av/replay_train.jsonl", train_av),
        ("manifests/ce_av/replay_eval.jsonl", eval_av),
    ]
    media_bytes = sum(int(p.stat().st_size) for p in rel_to_src.values()) + sum(
        len(b) for b in rel_to_bytes.values()
    )
    expected_file_count = 1 + len(jsonl_members) + len(rel_to_bytes) + len(rel_to_src)
    created_at = _utc_now_iso()
    bundle_meta = {
        "bundle_type": BUNDLE_TYPES["ce_av"],
        "train_rows": len(train_av),
        "eval_rows": len(eval_av),
        "total_ce_av_rows": len(train_av) + len(eval_av),
        "by_subpool": dict(sorted(subpool_counts.items())),
        "unique_binary_files": len(rel_to_src),
        "unique_meta_json_files": len(rel_to_bytes),
        "uncompressed_media_bytes": media_bytes,
        "file_count": expected_file_count,
        "created_at": created_at,
    }

    file_count = _write_tar_gz_bundle(
        tar_path = tar_path,
        bundle_meta_arcname = meta_arcname,
        bundle_meta = bundle_meta,
        jsonl_members = jsonl_members,
        json_members = [],
        rel_to_bytes = rel_to_bytes,
        rel_to_src = rel_to_src,
        pigz_threads = pigz_threads,
    )
    hashes = _hash_file(path = tar_path)
    return {
        "bundle_type": BUNDLE_TYPES["ce_av"],
        "filename": tar_path.name,
        "file_count": file_count,
        "created_at": created_at,
        "meta": bundle_meta,
        **hashes,
    }


def pack_opd_pool(
    opd_jsonl: Path,
    out_dir: Path,
    overwrite: bool = False,
    pigz_threads: int = 16,
) -> dict:
    """打包 #85 同输入在线 OPD 提示池（text / image / 无声 video，严格满足 x_T = x_S）。"""
    out_dir = Path(out_dir)
    tar_path = out_dir / BUNDLE_FILENAMES["opd_pool"]
    meta_arcname = "manifests/opd_pool/bundle_meta.json"
    if tar_path.is_file() and not overwrite:
        return _inspect_existing_tar_gz(
            tar_path = tar_path,
            bundle_type = BUNDLE_TYPES["opd_pool"],
            meta_member = meta_arcname,
        )

    src_to_rel: dict[Path, str] = {}
    rel_to_src: dict[str, Path] = {}
    reserved_rels: set[str] = set()

    raw_opd = read_jsonl(path = Path(opd_jsonl))
    if not raw_opd:
        raise ValueError(f"OPD 提示池为空：{opd_jsonl}")

    rewritten_opd: list[dict] = []
    by_mod_mode: Counter = Counter()
    by_mod: Counter = Counter()
    for row in raw_opd:
        rewritten = _rewrite_opd_row_for_pack(
            row = row,
            base_dir = Path(opd_jsonl).parent,
            src_to_rel = src_to_rel,
            rel_to_src = rel_to_src,
            reserved_rels = reserved_rels,
        )
        rewritten_opd.append(rewritten)
        mod = str(rewritten.get("modality") or "")
        mode = "think" if bool(rewritten.get("thinking", False)) else "nothink"
        by_mod[mod] += 1
        by_mod_mode[f"{mod}|{mode}"] += 1

    jsonl_members = [("manifests/opd_pool/opd_all_built.jsonl", rewritten_opd)]
    media_bytes = sum(int(p.stat().st_size) for p in rel_to_src.values())
    expected_file_count = 1 + len(jsonl_members) + len(rel_to_src)
    created_at = _utc_now_iso()
    bundle_meta = {
        "bundle_type": BUNDLE_TYPES["opd_pool"],
        "total_rows": len(rewritten_opd),
        "by_modality": dict(sorted(by_mod.items())),
        "by_modality_mode": dict(sorted(by_mod_mode.items())),
        "unique_media_files": len(rel_to_src),
        "uncompressed_media_bytes": media_bytes,
        "file_count": expected_file_count,
        "created_at": created_at,
    }

    file_count = _write_tar_gz_bundle(
        tar_path = tar_path,
        bundle_meta_arcname = meta_arcname,
        bundle_meta = bundle_meta,
        jsonl_members = jsonl_members,
        json_members = [],
        rel_to_bytes = {},
        rel_to_src = rel_to_src,
        pigz_threads = pigz_threads,
    )
    hashes = _hash_file(path = tar_path)
    return {
        "bundle_type": BUNDLE_TYPES["opd_pool"],
        "filename": tar_path.name,
        "file_count": file_count,
        "created_at": created_at,
        "meta": bundle_meta,
        **hashes,
    }


def pack_eval_av_180(
    eval_av_jsonl: Path,
    out_dir: Path,
    overwrite: bool = False,
    pigz_threads: int = 16,
) -> dict:
    """打包 #75 180 题零重叠多语种有声视频迁移评测集（eval_av_180）。"""
    out_dir = Path(out_dir)
    tar_path = out_dir / BUNDLE_FILENAMES["eval_av_180"]
    meta_arcname = "manifests/eval_av_180/bundle_meta.json"
    if tar_path.is_file() and not overwrite:
        return _inspect_existing_tar_gz(
            tar_path = tar_path,
            bundle_type = BUNDLE_TYPES["eval_av_180"],
            meta_member = meta_arcname,
        )

    src_to_rel: dict[Path, str] = {}
    rel_to_src: dict[str, Path] = {}
    meta_src_to_rel: dict[Path, str] = {}
    rel_to_bytes: dict[str, bytes] = {}
    reserved_rels: set[str] = set()

    raw_rows = read_jsonl(path = Path(eval_av_jsonl))
    if not raw_rows:
        raise ValueError(f"eval_av_180 清单为空：{eval_av_jsonl}")

    rewritten_rows: list[dict] = []
    by_slice: Counter = Counter()
    for row in raw_rows:
        rewritten = _rewrite_eval_av_180_row_for_pack(
            row = row,
            base_dir = Path(eval_av_jsonl).parent,
            src_to_rel = src_to_rel,
            rel_to_src = rel_to_src,
            meta_src_to_rel = meta_src_to_rel,
            rel_to_bytes = rel_to_bytes,
            reserved_rels = reserved_rels,
        )
        rewritten_rows.append(rewritten)
        by_slice[str(rewritten.get("eval_slice") or "unknown")] += 1

    jsonl_members = [("manifests/eval_av_180/eval_av_180.jsonl", rewritten_rows)]
    media_bytes = sum(int(p.stat().st_size) for p in rel_to_src.values()) + sum(
        len(b) for b in rel_to_bytes.values()
    )
    expected_file_count = 1 + len(jsonl_members) + len(rel_to_bytes) + len(rel_to_src)
    created_at = _utc_now_iso()
    bundle_meta = {
        "bundle_type": BUNDLE_TYPES["eval_av_180"],
        "total_rows": len(rewritten_rows),
        "by_slice": dict(sorted(by_slice.items())),
        "unique_binary_files": len(rel_to_src),
        "unique_meta_json_files": len(rel_to_bytes),
        "uncompressed_media_bytes": media_bytes,
        "file_count": expected_file_count,
        "created_at": created_at,
    }

    file_count = _write_tar_gz_bundle(
        tar_path = tar_path,
        bundle_meta_arcname = meta_arcname,
        bundle_meta = bundle_meta,
        jsonl_members = jsonl_members,
        json_members = [],
        rel_to_bytes = rel_to_bytes,
        rel_to_src = rel_to_src,
        pigz_threads = pigz_threads,
    )
    hashes = _hash_file(path = tar_path)
    return {
        "bundle_type": BUNDLE_TYPES["eval_av_180"],
        "filename": tar_path.name,
        "file_count": file_count,
        "created_at": created_at,
        "meta": bundle_meta,
        **hashes,
    }


def run_pack(
    out_dir: Path,
    t85_root: Path = DEFAULT_T85_ROOT,
    eval_av_180: Path | None = DEFAULT_EVAL_AV_180,
    t88_eval_42: Path | None = DEFAULT_T88_EVAL_42,
    t88_probe_13: Path | None = DEFAULT_T88_PROBE_13,
    t88_probe_audio_dir: Path = DEFAULT_T88_PROBE_AUDIO_DIR,
    only: list[str] | None = None,
    overwrite: bool = False,
    pigz_threads: int = 16,
) -> dict:
    """打包所选 #85 数据包并生成 checksums.json 与零宿主路径的 bundle_summary.json。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    t85_root = Path(t85_root)
    selected = list(only) if only is not None else list(BUNDLE_NAMES)

    train_jsonl = t85_root / "final_dataset" / "replay_train" / "rollout.jsonl"
    eval_jsonl = t85_root / "final_dataset" / "replay_eval" / "rollout.jsonl"
    opd_jsonl = t85_root / "opd_pools" / "opd_all_built.jsonl"

    checksums_path = out_dir / "checksums.json"
    existing_entries: dict[str, dict] = {}
    if checksums_path.is_file():
        prev = json.loads(s = checksums_path.read_text(encoding = "utf-8"))
        if isinstance(prev, dict) and isinstance(prev.get("bundles"), dict):
            existing_entries.update(prev["bundles"])

    packed: dict[str, dict] = {}
    if "ce_audio" in selected:
        packed["ce_audio"] = pack_ce_audio(
            train_jsonl = train_jsonl,
            eval_jsonl = eval_jsonl,
            out_dir = out_dir,
            t88_eval_42 = t88_eval_42,
            t88_probe_13 = t88_probe_13,
            t88_probe_audio_dir = t88_probe_audio_dir,
            overwrite = overwrite,
            pigz_threads = pigz_threads,
        )

    if "ce_av" in selected:
        packed["ce_av"] = pack_ce_av(
            train_jsonl = train_jsonl,
            eval_jsonl = eval_jsonl,
            out_dir = out_dir,
            overwrite = overwrite,
            pigz_threads = pigz_threads,
        )

    if "opd_pool" in selected:
        packed["opd_pool"] = pack_opd_pool(
            opd_jsonl = opd_jsonl,
            out_dir = out_dir,
            overwrite = overwrite,
            pigz_threads = pigz_threads,
        )

    if "eval_av_180" in selected and eval_av_180 is not None and str(eval_av_180):
        packed["eval_av_180"] = pack_eval_av_180(
            eval_av_jsonl = Path(eval_av_180),
            out_dir = out_dir,
            overwrite = overwrite,
            pigz_threads = pigz_threads,
        )

    merged_bundles = dict(existing_entries)
    merged_bundles.update(packed)
    ordered_bundles = {
        key: merged_bundles[key]
        for key in BUNDLE_NAMES
        if key in merged_bundles
    }

    created_at = _utc_now_iso()
    checksum_doc = {
        "version": 1,
        "task": "T85",
        "created_at": created_at,
        "bundles": ordered_bundles,
    }
    _assert_no_forbidden_text(
        text = json.dumps(obj = checksum_doc, ensure_ascii = False),
        context = "checksums.json",
        prefixes = PACK_FORBIDDEN_PREFIXES,
    )
    _write_json_atomic(path = checksums_path, data = checksum_doc)

    total_compressed = sum(int(entry["size_bytes"]) for entry in ordered_bundles.values())
    total_uncompressed = sum(
        int((entry.get("meta") or {}).get("uncompressed_media_bytes") or 0)
        for entry in ordered_bundles.values()
    )
    bundle_summary = {
        "task": "T85",
        "created_at": created_at,
        "bundle_keys": list(ordered_bundles.keys()),
        "total_compressed_bytes": total_compressed,
        "total_compressed_gib": round(number = total_compressed / (2 ** 30), ndigits = 3),
        "total_uncompressed_media_bytes": total_uncompressed,
        "total_uncompressed_media_gib": round(number = total_uncompressed / (2 ** 30), ndigits = 3),
        "bundles": {
            key: {
                "filename": entry["filename"],
                "size_bytes": entry["size_bytes"],
                "size_gib": round(number = entry["size_bytes"] / (2 ** 30), ndigits = 3),
                "md5": entry["md5"],
                "sha256": entry["sha256"],
                "file_count": entry["file_count"],
                "meta": entry.get("meta"),
            }
            for key, entry in ordered_bundles.items()
        },
    }
    _assert_no_forbidden_text(
        text = json.dumps(obj = bundle_summary, ensure_ascii = False),
        context = "bundle_summary.json",
        prefixes = PACK_FORBIDDEN_PREFIXES,
    )
    _write_json_atomic(path = out_dir / "bundle_summary.json", data = bundle_summary)
    return bundle_summary


def verify_checksums(src_dir: Path, only: list[str] | None = None) -> dict:
    """按 checksums.json 校验目录内全部或指定 .tar.gz 包的大小、MD5 与 SHA-256。"""
    src_dir = Path(src_dir).resolve()
    checksums_path = src_dir / "checksums.json"
    if not checksums_path.is_file():
        raise FileNotFoundError(f"未找到校验和清单：{checksums_path}")

    doc = json.loads(s = checksums_path.read_text(encoding = "utf-8"))
    entries = doc.get("bundles") if isinstance(doc, dict) else None
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"{checksums_path} 中没有有效的 bundles 记录")

    keys = list(only) if only is not None else list(entries.keys())
    checked: dict[str, dict] = {}
    for key in keys:
        if key not in entries:
            raise ValueError(f"{checksums_path} 中缺少 {key} 的校验记录")
        expected = entries[key]
        tar_path = src_dir / str(expected["filename"])
        if not tar_path.is_file():
            raise FileNotFoundError(f"待校验压缩包不存在：{tar_path}")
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


def _discover_src_bundles(
    src_dir: Path,
    only: list[str] | None = None,
) -> dict[str, Path]:
    src_dir = Path(src_dir).resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"数据包源目录不存在：{src_dir}")

    checksums_path = src_dir / "checksums.json"
    filename_overrides: dict[str, str] = {}
    if checksums_path.is_file():
        doc = json.loads(s = checksums_path.read_text(encoding = "utf-8"))
        for key, entry in (doc.get("bundles") or {}).items():
            if isinstance(entry, dict) and entry.get("filename"):
                filename_overrides[key] = str(entry["filename"])

    found: dict[str, Path] = {}
    target_keys = list(only) if only is not None else list(BUNDLE_NAMES)
    for key in target_keys:
        fname = filename_overrides.get(key, BUNDLE_FILENAMES[key])
        candidate = src_dir / fname
        if candidate.is_file():
            found[key] = candidate
        elif only is not None:
            raise FileNotFoundError(f"未找到指定解包项 {key} 对应的文件：{candidate}")

    if not found:
        raise FileNotFoundError(f"在 {src_dir} 下未找到任何 t85-*.tar.gz 数据包")
    return found


def _resolve_local_media(raw_path: str, dest: Path, context: str) -> Path:
    if not raw_path:
        raise ValueError(f"{context} 存在空媒体路径")
    p = Path(raw_path)
    resolved = p.resolve() if p.is_absolute() else (dest / p).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{context} 引用的媒体文件不存在：{resolved}")
    return resolved


def _rewrite_av_meta_json_on_unpack(
    meta_path: Path,
    dest: Path,
    rewritten_metas: set[Path],
    context: str,
) -> dict:
    meta_resolved = meta_path.resolve()
    meta_obj = json.loads(s = meta_resolved.read_text(encoding = "utf-8"))
    if not isinstance(meta_obj, dict):
        raise ValueError(f"{context} 元数据 JSON 格式异常：{meta_resolved}")
    frames_p = _resolve_local_media(
        raw_path = str(meta_obj.get("frames") or ""),
        dest = dest,
        context = f"{context}.meta.frames",
    )
    audio_p = _resolve_local_media(
        raw_path = str(meta_obj.get("audio") or ""),
        dest = dest,
        context = f"{context}.meta.audio",
    )
    if meta_resolved not in rewritten_metas:
        meta_obj["frames"] = str(frames_p)
        meta_obj["audio"] = str(audio_p)
        _assert_no_forbidden_text(
            text = json.dumps(obj = meta_obj, ensure_ascii = False),
            context = str(meta_resolved),
            prefixes = FORBIDDEN_HOST_PREFIXES,
            allow_root = dest,
        )
        _write_json_atomic(path = meta_resolved, data = meta_obj)
        rewritten_metas.add(meta_resolved)
    return meta_obj


def _rewrite_unpacked_audio_rows(
    rows: list[dict],
    dest: Path,
    audio_files: set[Path],
    context: str,
) -> list[dict]:
    rewritten: list[dict] = []
    for row in rows:
        copied = copy.deepcopy(row)
        sid = str(copied.get("sample_id") or "")
        new_content: list[dict] = []
        for part in copied.get("student_content") or []:
            p_copy = dict(part)
            if p_copy.get("type") == "audio":
                resolved = _resolve_local_media(
                    raw_path = str(p_copy.get("path") or ""),
                    dest = dest,
                    context = f"{context} ({sid})",
                )
                p_copy["path"] = str(resolved)
                audio_files.add(resolved)
            new_content.append(p_copy)
        copied["student_content"] = new_content

        if copied.get("audio_path"):
            ap_resolved = _resolve_local_media(
                raw_path = str(copied["audio_path"]),
                dest = dest,
                context = f"{context}.audio_path ({sid})",
            )
            copied["audio_path"] = str(ap_resolved)
            audio_files.add(ap_resolved)

        _assert_no_forbidden_text(
            text = json.dumps(obj = copied, ensure_ascii = False),
            context = f"{context} ({sid})",
            prefixes = FORBIDDEN_HOST_PREFIXES,
            allow_root = dest,
        )
        rewritten.append(copied)
    return rewritten


def _rewrite_unpacked_av_rows(
    rows: list[dict],
    dest: Path,
    rewritten_metas: set[Path],
    av_files: set[Path],
    context: str,
) -> list[dict]:
    rewritten: list[dict] = []
    for row in rows:
        copied = copy.deepcopy(row)
        sid = str(copied.get("sample_id") or "")
        new_student: list[dict] = []
        frames_abs: str | None = None
        prep_abs: dict | None = None

        for part in copied.get("student_content") or []:
            p_copy = dict(part)
            if p_copy.get("type") == "av":
                prep = p_copy.get("prep") or {}
                frames_p = _resolve_local_media(
                    raw_path = str(prep.get("frames") or ""),
                    dest = dest,
                    context = f"{context} ({sid}) frames",
                )
                audio_p = _resolve_local_media(
                    raw_path = str(prep.get("audio") or ""),
                    dest = dest,
                    context = f"{context} ({sid}) audio",
                )
                meta_p = _resolve_local_media(
                    raw_path = str(prep.get("meta") or ""),
                    dest = dest,
                    context = f"{context} ({sid}) meta",
                )
                meta_obj = _rewrite_av_meta_json_on_unpack(
                    meta_path = meta_p,
                    dest = dest,
                    rewritten_metas = rewritten_metas,
                    context = f"{context} ({sid})",
                )
                if p_copy.get("tokens") is None:
                    p_copy["tokens"] = int(
                        copied.get("av_tokens") or meta_obj.get("av_tokens") or 0
                    )
                if int(p_copy["tokens"]) <= 0:
                    raise ValueError(f"{context} ({sid}) av tokens 非正整数")
                p_copy.pop("path", None)
                prep_abs = {
                    "frames": str(frames_p),
                    "audio": str(audio_p),
                    "meta": str(meta_p),
                }
                p_copy["prep"] = prep_abs
                frames_abs = str(frames_p)
                av_files.update((frames_p, audio_p, meta_p))
            new_student.append(p_copy)
        copied["student_content"] = new_student

        if isinstance(copied.get("teacher_content"), list):
            new_teacher: list[dict] = []
            for part in copied["teacher_content"]:
                t_copy = dict(part)
                if t_copy.get("type") == "video":
                    f_p = (
                        Path(frames_abs)
                        if frames_abs is not None
                        else _resolve_local_media(
                            raw_path = str(t_copy.get("frames") or ""),
                            dest = dest,
                            context = f"{context} ({sid}) teacher video",
                        )
                    )
                    t_copy["frames"] = str(f_p)
                    av_files.add(f_p)
                new_teacher.append(t_copy)
            copied["teacher_content"] = new_teacher

        if prep_abs is not None and "av_prep" in copied:
            copied["av_prep"] = dict(prep_abs)
        if frames_abs is not None and "video_frames" in copied:
            copied["video_frames"] = frames_abs

        _assert_no_forbidden_text(
            text = json.dumps(obj = copied, ensure_ascii = False),
            context = f"{context} ({sid})",
            prefixes = FORBIDDEN_HOST_PREFIXES,
            allow_root = dest,
        )
        rewritten.append(copied)
    return rewritten


def _rewrite_unpacked_opd_rows(
    rows: list[dict],
    dest: Path,
    image_files: set[Path],
    video_files: set[Path],
    context: str,
) -> list[dict]:
    rewritten: list[dict] = []
    for row in rows:
        copied = copy.deepcopy(row)
        sid = str(copied.get("sample_id") or "")
        new_student: list[dict] = []
        img_abs: str | None = None
        vid_abs: str | None = None

        for part in copied.get("student_content") or []:
            p_copy = dict(part)
            kind = p_copy.get("type")
            if kind == "image":
                img_p = _resolve_local_media(
                    raw_path = str(p_copy.get("path") or ""),
                    dest = dest,
                    context = f"{context} ({sid}) image",
                )
                p_copy["path"] = str(img_p)
                img_abs = str(img_p)
                image_files.add(img_p)
            elif kind == "video":
                vid_p = _resolve_local_media(
                    raw_path = str(p_copy.get("frames") or ""),
                    dest = dest,
                    context = f"{context} ({sid}) video",
                )
                p_copy["frames"] = str(vid_p)
                vid_abs = str(vid_p)
                video_files.add(vid_p)
            new_student.append(p_copy)

        copied["student_content"] = new_student
        copied["teacher_content"] = copy.deepcopy(new_student)
        if img_abs is not None and "image_path" in copied:
            copied["image_path"] = img_abs
        if vid_abs is not None and "video_frames" in copied:
            copied["video_frames"] = vid_abs

        _assert_no_forbidden_text(
            text = json.dumps(obj = copied, ensure_ascii = False),
            context = f"{context} ({sid})",
            prefixes = FORBIDDEN_HOST_PREFIXES,
            allow_root = dest,
        )
        rewritten.append(copied)
    return rewritten


def _strip_internal_order(rows: list[dict]) -> list[dict]:
    ordered = sorted(rows, key = lambda r: (int(r.get("_split_index", 0)), str(r.get("sample_id") or "")))
    cleaned: list[dict] = []
    for row in ordered:
        item = dict(row)
        item.pop("_split_index", None)
        cleaned.append(item)
    return cleaned


def _rebuild_unpacked_views(dest: Path) -> dict:
    """根据 dest/manifests/ 下已解包的清单重建 final_dataset/、pools/、opd_pools/ 与 benchmarks/。"""
    dest = Path(dest).resolve()
    manifests_root = dest / "manifests"
    train_parts: list[dict] = []
    eval_parts: list[dict] = []

    for sub in ("ce_audio", "ce_av"):
        tr_p = manifests_root / sub / "replay_train.jsonl"
        ev_p = manifests_root / sub / "replay_eval.jsonl"
        if tr_p.is_file():
            train_parts.extend(read_jsonl(path = tr_p))
        if ev_p.is_file():
            eval_parts.extend(read_jsonl(path = ev_p))

    views_info: dict = {}
    if train_parts or eval_parts:
        merged_train = _strip_internal_order(rows = train_parts)
        merged_eval = _strip_internal_order(rows = eval_parts)
        train_out = dest / "final_dataset" / "replay_train" / "rollout.jsonl"
        eval_out = dest / "final_dataset" / "replay_eval" / "rollout.jsonl"
        _write_jsonl_atomic(path = train_out, rows = merged_train)
        _write_jsonl_atomic(path = eval_out, rows = merged_eval)

        pools_dir = dest / "pools"
        if pools_dir.is_dir():
            for stale in pools_dir.glob(pattern = "*.jsonl"):
                stale.unlink(missing_ok = True)
        by_subpool_rows: dict[str, list[dict]] = defaultdict(list)
        subpool_stats: dict[str, dict] = {}
        for split_name, split_rows in (("train", merged_train), ("eval", merged_eval)):
            for row in split_rows:
                tag = str(row.get("subpool_tag") or f"pool_{row.get('pool') or 'misc'}")
                by_subpool_rows[tag].append(row)
                stat = subpool_stats.setdefault(
                    tag,
                    {"total": 0, "train": 0, "eval": 0, "think": 0, "nothink": 0},
                )
                stat["total"] += 1
                stat[split_name] += 1
                if bool(row.get("thinking", False)):
                    stat["think"] += 1
                else:
                    stat["nothink"] += 1

        for tag in sorted(by_subpool_rows):
            _write_jsonl_atomic(path = pools_dir / f"{tag}.jsonl", rows = by_subpool_rows[tag])

        opd_all_p = dest / "opd_pools" / "opd_all_built.jsonl"
        opd_rows_existing = read_jsonl(path = opd_all_p) if opd_all_p.is_file() else []
        opd_breakdown = Counter(
            f"{r.get('modality')}|{'think' if bool(r.get('thinking', False)) else 'nothink'}"
            for r in opd_rows_existing
        )
        dataset_summary = {
            "offline_ce_total": len(merged_train) + len(merged_eval),
            "offline_ce_train": len(merged_train),
            "offline_ce_eval": len(merged_eval),
            "by_subpool": dict(sorted(subpool_stats.items())),
            "online_opd_prompts_total": len(opd_rows_existing),
            "online_opd_breakdown": dict(sorted(opd_breakdown.items())),
            "created_at": _utc_now_iso(),
        }
        _write_json_atomic(
            path = dest / "final_dataset" / "dataset_summary.json",
            data = dataset_summary,
        )
        views_info["final_dataset"] = {
            "replay_train": str(train_out),
            "replay_eval": str(eval_out),
            "train_rows": len(merged_train),
            "eval_rows": len(merged_eval),
            "subpools": sorted(by_subpool_rows.keys()),
        }

    eval_42_src = manifests_root / "ce_audio" / "t88_eval_42.jsonl"
    if eval_42_src.is_file():
        eval_42_rows = read_jsonl(path = eval_42_src)
        eval_42_dst = dest / "benchmarks" / "t88_eval_42.jsonl"
        _write_jsonl_atomic(path = eval_42_dst, rows = eval_42_rows)
        views_info["t88_eval_42"] = {"path": str(eval_42_dst), "rows": len(eval_42_rows)}

    probe_13_src = manifests_root / "ce_audio" / "t88_probe_13.jsonl"
    if probe_13_src.is_file():
        probe_13_rows = read_jsonl(path = probe_13_src)
        probe_13_jsonl = dest / "benchmarks" / "t88_probe_13.jsonl"
        probe_13_json = dest / "benchmarks" / "t88_probe_13.json"
        _write_jsonl_atomic(path = probe_13_jsonl, rows = probe_13_rows)
        _write_json_atomic(path = probe_13_json, data = probe_13_rows)
        views_info["t88_probe_13"] = {
            "jsonl_path": str(probe_13_jsonl),
            "json_path": str(probe_13_json),
            "rows": len(probe_13_rows),
        }

    opd_manifest = manifests_root / "opd_pool" / "opd_all_built.jsonl"
    if opd_manifest.is_file():
        opd_rows = read_jsonl(path = opd_manifest)
        opd_dir = dest / "opd_pools"
        _write_jsonl_atomic(path = opd_dir / "opd_all_built.jsonl", rows = opd_rows)
        for mod in ("text", "image", "video"):
            sub_rows = [r for r in opd_rows if r.get("modality") == mod]
            _write_jsonl_atomic(path = opd_dir / f"opd_{mod}.jsonl", rows = sub_rows)
        if (dest / "final_dataset" / "dataset_summary.json").is_file():
            ds_doc = json.loads(
                s = (dest / "final_dataset" / "dataset_summary.json").read_text(encoding = "utf-8"),
            )
            ds_doc["online_opd_prompts_total"] = len(opd_rows)
            ds_doc["online_opd_breakdown"] = dict(
                sorted(
                    Counter(
                        f"{r.get('modality')}|{'think' if bool(r.get('thinking', False)) else 'nothink'}"
                        for r in opd_rows
                    ).items()
                )
            )
            _write_json_atomic(
                path = dest / "final_dataset" / "dataset_summary.json",
                data = ds_doc,
            )
        views_info["opd_pools"] = {
            "all_path": str(opd_dir / "opd_all_built.jsonl"),
            "total_rows": len(opd_rows),
            "by_modality": dict(sorted(Counter(r.get("modality") for r in opd_rows).items())),
        }

    av180_manifest = manifests_root / "eval_av_180" / "eval_av_180.jsonl"
    if av180_manifest.is_file():
        av180_rows = read_jsonl(path = av180_manifest)
        av180_dst = dest / "benchmarks" / "eval_av_180.jsonl"
        _write_jsonl_atomic(path = av180_dst, rows = av180_rows)
        views_info["eval_av_180"] = {"path": str(av180_dst), "rows": len(av180_rows)}

    return views_info


def _verify_media_samples(
    audio_paths: list[Path],
    image_paths: list[Path],
    npy_paths: list[Path],
    max_samples: int = 8,
    seed: int = 85,
) -> dict:
    rng = random.Random(x = seed)

    def _pick(paths: list[Path]) -> list[Path]:
        uniq = sorted({Path(p).resolve() for p in paths})
        if max_samples <= 0 or not uniq:
            return []
        return uniq if len(uniq) <= max_samples else sorted(rng.sample(population = uniq, k = max_samples))

    checked_audio = []
    audio_backend = None
    for ap in _pick(paths = audio_paths):
        backend, sr, dur_s = _decode_audio_sample(path = ap)
        audio_backend = backend
        checked_audio.append({"path": str(ap), "sample_rate": sr, "duration_s": dur_s})

    checked_images = []
    picked_images = _pick(paths = image_paths)
    if picked_images:
        from PIL import Image

        for ip in picked_images:
            with Image.open(fp = ip) as handle:
                rgb = handle.convert(mode = "RGB")
                w, h = rgb.size
            if w <= 0 or h <= 0:
                raise ValueError(f"图像尺寸非法：{ip} -> ({w}, {h})")
            checked_images.append({"path": str(ip), "width": w, "height": h})

    checked_npy = []
    for np_p in _pick(paths = npy_paths):
        arr = np.load(file = np_p, mmap_mode = "r")
        if arr.size == 0:
            raise ValueError(f"张量文件为空：{np_p}")
        checked_npy.append({"path": str(np_p), "shape": list(arr.shape), "dtype": str(arr.dtype)})

    return {
        "requested_per_kind": int(max_samples),
        "audio": {"checked": len(checked_audio), "backend": audio_backend, "samples": checked_audio},
        "image": {"checked": len(checked_images), "samples": checked_images},
        "npy": {"checked": len(checked_npy), "samples": checked_npy},
    }


def run_unpack(
    src_dir: Path,
    dest: Path,
    only: list[str] | None = None,
    verify_checksum: bool = False,
    sync_model_dir: Path | None = None,
    verify_decode_samples: int = 8,
    overwrite: bool = False,
    skip_extract: bool = False,
    repo_root: Path = REPO_ROOT,
) -> dict:
    """在 Colab 校验压缩包、流式解包、改写清单与音视频元数据路径并生成训练就绪目录。"""
    src_dir = Path(src_dir).resolve()
    dest = Path(dest).resolve()
    dest.mkdir(parents = True, exist_ok = True)

    tar_map = _discover_src_bundles(src_dir = src_dir, only = only)
    checksum_report = None
    if verify_checksum:
        checksum_report = verify_checksums(src_dir = src_dir, only = list(tar_map.keys()))

    cleanup_targets = {
        "ce_audio": [dest / "manifests" / "ce_audio", dest / "media" / "ce_audio"],
        "ce_av": [dest / "manifests" / "ce_av", dest / "media" / "ce_av"],
        "opd_pool": [
            dest / "manifests" / "opd_pool",
            dest / "media" / "opd_image",
            dest / "media" / "opd_video",
        ],
        "eval_av_180": [dest / "manifests" / "eval_av_180", dest / "media" / "eval_av_180"],
    }

    extracted_counts: dict[str, int] = {}
    for key, tar_path in tar_map.items():
        if skip_extract:
            extracted_counts[key] = 0
            continue
        if overwrite:
            for target_dir in cleanup_targets.get(key, []):
                if target_dir.exists():
                    shutil.rmtree(path = target_dir)
        extracted_counts[key] = _safe_extract_tar_gz(tar_path = tar_path, dest = dest)

    audio_files: set[Path] = set()
    image_files: set[Path] = set()
    video_files: set[Path] = set()
    av_files: set[Path] = set()
    rewritten_metas: set[Path] = set()
    bundle_summaries: dict[str, dict] = {}

    if "ce_audio" in tar_map:
        m_dir = dest / "manifests" / "ce_audio"
        counts: dict[str, int] = {}
        for fname in (
            "replay_train.jsonl",
            "replay_eval.jsonl",
            "t88_eval_42.jsonl",
            "t88_probe_13.jsonl",
        ):
            fpath = m_dir / fname
            if not fpath.is_file():
                continue
            rewritten = _rewrite_unpacked_audio_rows(
                rows = read_jsonl(path = fpath),
                dest = dest,
                audio_files = audio_files,
                context = f"ce_audio/{fname}",
            )
            _write_jsonl_atomic(path = fpath, rows = rewritten)
            counts[fname] = len(rewritten)
        bundle_summaries["ce_audio"] = {
            "extracted_files": extracted_counts["ce_audio"],
            "manifests": counts,
            "unique_audio_files": len(audio_files),
        }

    if "ce_av" in tar_map:
        m_dir = dest / "manifests" / "ce_av"
        counts = {}
        ce_av_set: set[Path] = set()
        for fname in ("replay_train.jsonl", "replay_eval.jsonl"):
            fpath = m_dir / fname
            if not fpath.is_file():
                continue
            rewritten = _rewrite_unpacked_av_rows(
                rows = read_jsonl(path = fpath),
                dest = dest,
                rewritten_metas = rewritten_metas,
                av_files = ce_av_set,
                context = f"ce_av/{fname}",
            )
            _write_jsonl_atomic(path = fpath, rows = rewritten)
            counts[fname] = len(rewritten)
        av_files.update(ce_av_set)
        bundle_summaries["ce_av"] = {
            "extracted_files": extracted_counts["ce_av"],
            "manifests": counts,
            "unique_av_files": len(ce_av_set),
        }

    if "opd_pool" in tar_map:
        fpath = dest / "manifests" / "opd_pool" / "opd_all_built.jsonl"
        rewritten = _rewrite_unpacked_opd_rows(
            rows = read_jsonl(path = fpath),
            dest = dest,
            image_files = image_files,
            video_files = video_files,
            context = "opd_pool/opd_all_built.jsonl",
        )
        _write_jsonl_atomic(path = fpath, rows = rewritten)
        bundle_summaries["opd_pool"] = {
            "extracted_files": extracted_counts["opd_pool"],
            "total_rows": len(rewritten),
            "unique_image_files": len(image_files),
            "unique_video_files": len(video_files),
        }

    if "eval_av_180" in tar_map:
        fpath = dest / "manifests" / "eval_av_180" / "eval_av_180.jsonl"
        av180_set: set[Path] = set()
        rewritten = _rewrite_unpacked_av_rows(
            rows = read_jsonl(path = fpath),
            dest = dest,
            rewritten_metas = rewritten_metas,
            av_files = av180_set,
            context = "eval_av_180/eval_av_180.jsonl",
        )
        _write_jsonl_atomic(path = fpath, rows = rewritten)
        av_files.update(av180_set)
        bundle_summaries["eval_av_180"] = {
            "extracted_files": extracted_counts["eval_av_180"],
            "total_rows": len(rewritten),
            "unique_av_files": len(av180_set),
        }

    views_info = _rebuild_unpacked_views(dest = dest)

    npy_candidates = list(video_files) + [p for p in av_files if p.name.endswith(".npy")]
    decode_report = _verify_media_samples(
        audio_paths = list(audio_files),
        image_paths = list(image_files),
        npy_paths = npy_candidates,
        max_samples = int(verify_decode_samples),
    )

    model_sync_report = None
    if sync_model_dir is not None:
        model_sync_report = sync_model_anchor_code(
            model_dir = sync_model_dir,
            repo_root = repo_root,
        )

    def _if_exists(p: Path) -> str | None:
        return str(p) if p.exists() else None

    ready_paths = {
        "replay_train": _if_exists(p = dest / "final_dataset" / "replay_train" / "rollout.jsonl"),
        "replay_eval": _if_exists(p = dest / "final_dataset" / "replay_eval" / "rollout.jsonl"),
        "dataset_summary": _if_exists(p = dest / "final_dataset" / "dataset_summary.json"),
        "pools_dir": _if_exists(p = dest / "pools"),
        "opd_all": _if_exists(p = dest / "opd_pools" / "opd_all_built.jsonl"),
        "opd_text": _if_exists(p = dest / "opd_pools" / "opd_text.jsonl"),
        "opd_image": _if_exists(p = dest / "opd_pools" / "opd_image.jsonl"),
        "opd_video": _if_exists(p = dest / "opd_pools" / "opd_video.jsonl"),
        "eval_av_180": _if_exists(p = dest / "benchmarks" / "eval_av_180.jsonl"),
        "t88_eval_42": _if_exists(p = dest / "benchmarks" / "t88_eval_42.jsonl"),
        "t88_probe_13_jsonl": _if_exists(p = dest / "benchmarks" / "t88_probe_13.jsonl"),
        "t88_probe_13_json": _if_exists(p = dest / "benchmarks" / "t88_probe_13.json"),
    }

    summary = {
        "src_dir": str(src_dir),
        "dest": str(dest),
        "verified_checksums": bool(verify_checksum),
        "checksum_report": checksum_report,
        "unpacked_bundles": list(tar_map.keys()),
        "bundles": bundle_summaries,
        "views": views_info,
        "decode_check": decode_report,
        "model_sync": model_sync_report,
        "ready_paths": ready_paths,
        "created_at": _utc_now_iso(),
    }
    _write_json_atomic(path = dest / "unpack_summary.json", data = summary)
    return summary


def _verify_processor_forward_smoke(
    dest: Path,
    model_dir: Path,
    audio_timestamp_interval: float = 1.0,
) -> dict:
    """加载融合 AutoProcessor（启用 1.0s 时间锚点）实测 6 种模态组合的前向张量构造。"""
    import torch
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(
        pretrained_model_name_or_path = str(Path(model_dir).resolve()),
        trust_remote_code = True,
    )
    apply_audio_timestamp_interval(
        processor = processor,
        audio_timestamp_interval = float(audio_timestamp_interval),
    )

    report: dict[str, dict] = {}
    train_p = dest / "final_dataset" / "replay_train" / "rollout.jsonl"
    train_rows = read_jsonl(path = train_p) if train_p.is_file() else []

    audio_chat = next(
        (
            r for r in train_rows
            if r.get("modality") == "audio"
            and str(r.get("prompt_format") or "chat") == "chat"
            and any(float(p.get("duration") or 0.0) >= 1.2 for p in r.get("student_content") or [] if p.get("type") == "audio")
        ),
        next(
            (r for r in train_rows if r.get("modality") == "audio" and str(r.get("prompt_format") or "chat") == "chat"),
            None,
        ),
    )
    if audio_chat is not None:
        s_in, p_len = build_student_inputs(
            processor = processor,
            content = audio_chat["student_content"],
            thinking = bool(audio_chat.get("thinking", False)),
            gen_ids = list(audio_chat["gen_ids"][:16]),
            system = audio_chat.get("system"),
            prompt_format = "chat",
        )
        if "input_features" not in s_in or int(s_in["input_ids"].shape[1]) <= p_len:
            raise RuntimeError("audio_chat 前向输入构造异常")
        prompt_decoded = processor.tokenizer.decode(
            token_ids = s_in["input_ids"][0, :p_len].tolist(),
        )
        dur = max(
            float(p.get("duration") or 0.0)
            for p in audio_chat["student_content"]
            if p.get("type") == "audio"
        )
        has_anchor = "seconds>" in prompt_decoded
        if dur >= float(audio_timestamp_interval) and not has_anchor:
            raise RuntimeError(f"audio_chat ({audio_chat['sample_id']}) 未注入 1.0s 时间锚点")
        report["audio_chat"] = {
            "sample_id": audio_chat["sample_id"],
            "prompt_len": p_len,
            "full_len": int(s_in["input_ids"].shape[1]),
            "has_anchor": has_anchor,
        }

    audio_cpt = next(
        (
            r for r in train_rows
            if r.get("modality") == "audio"
            and r.get("prompt_format") == "cpt"
            and any(float(p.get("duration") or 0.0) >= 1.2 for p in r.get("student_content") or [] if p.get("type") == "audio")
        ),
        next((r for r in train_rows if r.get("modality") == "audio" and r.get("prompt_format") == "cpt"), None),
    )
    if audio_cpt is not None:
        s_in, p_len = build_student_inputs(
            processor = processor,
            content = audio_cpt["student_content"],
            thinking = False,
            gen_ids = list(audio_cpt["gen_ids"][:16]),
            system = None,
            prompt_format = "cpt",
        )
        if "input_features" not in s_in or int(s_in["input_ids"].shape[1]) <= p_len:
            raise RuntimeError("audio_cpt 前向输入构造异常")
        prompt_decoded = processor.tokenizer.decode(
            token_ids = s_in["input_ids"][0, :p_len].tolist(),
        )
        dur = max(
            float(p.get("duration") or 0.0)
            for p in audio_cpt["student_content"]
            if p.get("type") == "audio"
        )
        has_anchor = "seconds>" in prompt_decoded
        if dur >= float(audio_timestamp_interval) and not has_anchor:
            raise RuntimeError(f"audio_cpt ({audio_cpt['sample_id']}) 未注入 1.0s 时间锚点")
        report["audio_cpt"] = {
            "sample_id": audio_cpt["sample_id"],
            "prompt_len": p_len,
            "full_len": int(s_in["input_ids"].shape[1]),
            "has_anchor": has_anchor,
        }

    av_row = next((r for r in train_rows if r.get("modality") == "av"), None)
    if av_row is None and (dest / "benchmarks" / "eval_av_180.jsonl").is_file():
        av180_rows = read_jsonl(path = dest / "benchmarks" / "eval_av_180.jsonl")
        av_row = av180_rows[0] if av180_rows else None
    if av_row is not None:
        if av_row.get("gen_ids"):
            av_in, p_len = build_student_inputs(
                processor = processor,
                content = av_row["student_content"],
                thinking = bool(av_row.get("thinking", False)),
                gen_ids = list(av_row["gen_ids"][:16]),
                system = av_row.get("system"),
                prompt_format = "chat",
            )
        else:
            av_in = build_prompt_inputs(
                processor = processor,
                content = av_row["student_content"],
                thinking = bool(av_row.get("thinking", False)),
                system = av_row.get("system"),
                prompt_format = "chat",
            )
            p_len = int(av_in["input_ids"].shape[1])
        for req_key in ("pixel_values_videos", "video_grid_thw", "input_features", "feature_attention_mask"):
            if req_key not in av_in:
                raise RuntimeError(f"av_chat 前向输入缺少 {req_key}")
        prompt_decoded = processor.tokenizer.decode(
            token_ids = av_in["input_ids"][0, :p_len].tolist(),
        )
        if "seconds>" not in prompt_decoded:
            raise RuntimeError(f"av_chat ({av_row['sample_id']}) 未找到时间标签")
        report["av_chat"] = {
            "sample_id": av_row["sample_id"],
            "prompt_len": p_len,
            "video_grid_thw": [int(x) for x in av_in["video_grid_thw"][0].tolist()],
            "has_anchor": True,
        }

    opd_p = dest / "opd_pools" / "opd_all_built.jsonl"
    opd_rows = read_jsonl(path = opd_p) if opd_p.is_file() else []
    dummy_gen = [151645]
    for mod, req_tensor in (("text", None), ("image", "pixel_values"), ("video", "pixel_values_videos")):
        sample = next((r for r in opd_rows if r.get("modality") == mod), None)
        if sample is None:
            continue
        s_in, s_plen = build_student_inputs(
            processor = processor,
            content = sample["student_content"],
            thinking = bool(sample.get("thinking", False)),
            gen_ids = dummy_gen,
            system = sample.get("system"),
            prompt_format = "chat",
        )
        t_in, t_plen, loss_idx, loss_tgt = build_teacher_inputs(
            processor = processor,
            content = sample["teacher_content"],
            thinking = bool(sample.get("thinking", False)),
            gen_ids = dummy_gen,
            system = sample.get("teacher_system"),
        )
        if s_plen != t_plen or not bool(torch.equal(input = s_in["input_ids"], other = t_in["input_ids"])):
            raise RuntimeError(f"opd_{mod} ({sample['sample_id']}) 学生与教师 input_ids 不一致")
        if req_tensor is not None and (req_tensor not in s_in or req_tensor not in t_in):
            raise RuntimeError(f"opd_{mod} ({sample['sample_id']}) 缺少视觉张量 {req_tensor}")
        if int(loss_idx.numel()) != len(dummy_gen) or int(loss_tgt.numel()) != len(dummy_gen):
            raise RuntimeError(f"opd_{mod} 教师损失掩码长度异常")
        report[f"opd_{mod}"] = {
            "sample_id": sample["sample_id"],
            "prompt_len": s_plen,
            "same_input_verified": True,
        }

    return report


def run_verify_local(
    dest: Path,
    model_dir: Path | None = None,
    verify_decode_samples: int = 8,
    audio_timestamp_interval: float = 1.0,
) -> dict:
    """对已解包的 #85 本地目录执行端到端完整性、零宿主路径残留与可选 AutoProcessor 前向核验。"""
    dest = Path(dest).resolve()
    if not dest.is_dir():
        raise FileNotFoundError(f"目标解包目录不存在：{dest}")

    # 1. 全目录扫描所有 .jsonl / .json 文件，禁止任何宿主路径残留（排除 unpack_summary.json 的 src_dir 字段外同样扫描）
    scanned_text_files = 0
    for sub_name in ("final_dataset", "pools", "opd_pools", "benchmarks", "manifests", "media"):
        sub_dir = dest / sub_name
        if not sub_dir.is_dir():
            continue
        for tpath in sorted(sub_dir.rglob(pattern = "*")):
            if not tpath.is_file() or tpath.suffix not in (".json", ".jsonl"):
                continue
            raw_text = tpath.read_text(encoding = "utf-8")
            _assert_no_forbidden_text(
                text = raw_text,
                context = str(tpath),
                prefixes = FORBIDDEN_HOST_PREFIXES,
                allow_root = dest,
            )
            scanned_text_files += 1

    audio_files: set[Path] = set()
    image_files: set[Path] = set()
    video_files: set[Path] = set()
    av_files: set[Path] = set()
    checked_sections: dict[str, dict] = {}

    def _verify_row_media(row: dict, ctx: str) -> None:
        for part in row.get("student_content") or []:
            kind = part.get("type")
            if kind == "audio":
                p = Path(str(part.get("path") or ""))
                if not p.is_absolute() or not p.is_file():
                    raise FileNotFoundError(f"{ctx} 音频路径不是有效的本地绝对文件：{p}")
                audio_files.add(p)
            elif kind == "image":
                p = Path(str(part.get("path") or ""))
                if not p.is_absolute() or not p.is_file():
                    raise FileNotFoundError(f"{ctx} 图像路径不是有效的本地绝对文件：{p}")
                image_files.add(p)
            elif kind == "video":
                p = Path(str(part.get("frames") or ""))
                if not p.is_absolute() or not p.is_file():
                    raise FileNotFoundError(f"{ctx} 视频帧路径不是有效的本地绝对文件：{p}")
                video_files.add(p)
            elif kind == "av":
                if "path" in part:
                    raise ValueError(f"{ctx} av 片段仍残留未清理的原始视频 path 字段")
                prep = part.get("prep") or {}
                for k in ("frames", "audio", "meta"):
                    p = Path(str(prep.get(k) or ""))
                    if not p.is_absolute() or not p.is_file():
                        raise FileNotFoundError(f"{ctx} av.prep.{k} 不是有效的本地绝对文件：{p}")
                    av_files.add(p)
                meta_obj = json.loads(s = Path(prep["meta"]).read_text(encoding = "utf-8"))
                for mk in ("frames", "audio"):
                    mp = Path(str(meta_obj.get(mk) or ""))
                    if not mp.is_absolute() or not mp.is_file():
                        raise FileNotFoundError(f"{ctx} meta.json 内 {mk} 不是有效的本地绝对文件：{mp}")

    # 2. 核验 final_dataset 与 pools
    train_p = dest / "final_dataset" / "replay_train" / "rollout.jsonl"
    eval_p = dest / "final_dataset" / "replay_eval" / "rollout.jsonl"
    if train_p.is_file() or eval_p.is_file():
        tr_rows = read_jsonl(path = train_p) if train_p.is_file() else []
        ev_rows = read_jsonl(path = eval_p) if eval_p.is_file() else []
        for row in tr_rows + ev_rows:
            sid = str(row.get("sample_id") or "")
            _assert_clean_ce_row(row = row, context = f"final_dataset ({sid})")
            _verify_row_media(row = row, ctx = f"final_dataset ({sid})")

        pools_dir = dest / "pools"
        pool_files = sorted(pools_dir.glob(pattern = "*.jsonl")) if pools_dir.is_dir() else []
        pool_row_sum = sum(len(read_jsonl(path = pf)) for pf in pool_files)
        if pool_row_sum != len(tr_rows) + len(ev_rows):
            raise ValueError(
                f"pools/*.jsonl 总行数 ({pool_row_sum}) 与 train+eval ({len(tr_rows) + len(ev_rows)}) 不一致",
            )
        checked_sections["final_dataset"] = {
            "train_rows": len(tr_rows),
            "eval_rows": len(ev_rows),
            "subpool_files": len(pool_files),
        }

    # 3. 核验 opd_pools
    opd_p = dest / "opd_pools" / "opd_all_built.jsonl"
    if opd_p.is_file():
        opd_rows = read_jsonl(path = opd_p)
        for row in opd_rows:
            sid = str(row.get("sample_id") or "")
            if row.get("student_content") != row.get("teacher_content"):
                raise ValueError(f"OPD ({sid}) student_content != teacher_content")
            if (row.get("system") or "") != (row.get("teacher_system") or ""):
                raise ValueError(f"OPD ({sid}) system != teacher_system")
            if "agent" in str(row.get("source_kind") or "").lower():
                raise ValueError(f"OPD ({sid}) 包含未授权的 Agent 样本")
            _verify_row_media(row = row, ctx = f"opd_pool ({sid})")
        checked_sections["opd_pools"] = {
            "total_rows": len(opd_rows),
            "by_modality": dict(sorted(Counter(r.get("modality") for r in opd_rows).items())),
        }

    # 4. 核验 benchmarks
    bench_dir = dest / "benchmarks"
    if bench_dir.is_dir():
        bench_stats: dict[str, int] = {}
        for bname, require_gen in (
            ("t88_eval_42.jsonl", True),
            ("t88_probe_13.jsonl", False),
            ("eval_av_180.jsonl", False),
        ):
            bp = bench_dir / bname
            if not bp.is_file():
                continue
            b_rows = read_jsonl(path = bp)
            for row in b_rows:
                sid = str(row.get("sample_id") or "")
                if require_gen:
                    _assert_clean_ce_row(row = row, context = f"{bname} ({sid})")
                _verify_row_media(row = row, ctx = f"{bname} ({sid})")
            bench_stats[bname] = len(b_rows)
        if bench_stats:
            checked_sections["benchmarks"] = bench_stats

    if not checked_sections:
        raise FileNotFoundError(f"{dest} 下未发现任何已解包的 #85 数据集目录")

    npy_candidates = list(video_files) + [p for p in av_files if p.name.endswith(".npy")]
    decode_report = _verify_media_samples(
        audio_paths = list(audio_files),
        image_paths = list(image_files),
        npy_paths = npy_candidates,
        max_samples = int(verify_decode_samples),
    )

    processor_smoke = None
    if model_dir is not None:
        processor_smoke = _verify_processor_forward_smoke(
            dest = dest,
            model_dir = Path(model_dir),
            audio_timestamp_interval = float(audio_timestamp_interval),
        )

    return {
        "dest": str(dest),
        "scanned_text_files": scanned_text_files,
        "checked_sections": checked_sections,
        "unique_media_counts": {
            "audio": len(audio_files),
            "image": len(image_files),
            "video_npy": len(video_files),
            "av_files": len(av_files),
        },
        "decode_check": decode_report,
        "processor_forward_smoke": processor_smoke,
        "all_ok": True,
    }


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description = __doc__,
        formatter_class = argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest = "cmd", required = True)

    p_pack = sub.add_parser(name = "pack", help = "本机打包 4 份独立 .tar.gz、checksums.json 与 bundle_summary.json")
    p_pack.add_argument("--out-dir", required = True, type = Path)
    p_pack.add_argument("--t85-root", default = DEFAULT_T85_ROOT, type = Path)
    p_pack.add_argument("--eval-av-180", default = DEFAULT_EVAL_AV_180, type = Path)
    p_pack.add_argument("--t88-eval-42", default = DEFAULT_T88_EVAL_42, type = Path)
    p_pack.add_argument("--t88-probe-13", default = DEFAULT_T88_PROBE_13, type = Path)
    p_pack.add_argument("--t88-probe-audio-dir", default = DEFAULT_T88_PROBE_AUDIO_DIR, type = Path)
    p_pack.add_argument(
        "--only",
        default = None,
        help = "可选逗号分隔打包项：ce_audio,ce_av,opd_pool,eval_av_180（默认全部）",
    )
    p_pack.add_argument("--pigz-threads", default = 16, type = int)
    p_pack.add_argument("--overwrite", action = "store_true")

    p_unpack = sub.add_parser(name = "unpack", help = "在 Colab 解包、改写全部清单与元数据路径并核验媒体可读")
    p_unpack.add_argument("--src-dir", required = True, type = Path)
    p_unpack.add_argument("--dest", required = True, type = Path)
    p_unpack.add_argument(
        "--only",
        default = None,
        help = "可选逗号分隔解包项：ce_audio,ce_av,opd_pool,eval_av_180（默认全部已存在压缩包）",
    )
    p_unpack.add_argument("--verify-checksum", action = "store_true")
    p_unpack.add_argument("--sync-model-dir", default = None, type = Path)
    p_unpack.add_argument("--verify-decode-samples", default = 8, type = int)
    p_unpack.add_argument("--overwrite", action = "store_true")
    p_unpack.add_argument("--skip-extract", action = "store_true")

    p_verify = sub.add_parser(name = "verify-local", help = "端到端核验已解包目录与可选 AutoProcessor 六模态前向输入构造")
    p_verify.add_argument("--dest", required = True, type = Path)
    p_verify.add_argument("--model-dir", default = None, type = Path)
    p_verify.add_argument("--verify-decode-samples", default = 8, type = int)
    p_verify.add_argument("--audio-timestamp-interval", default = 1.0, type = float)

    p_cs = sub.add_parser(name = "verify-checksums", help = "按 checksums.json 核验目录内 .tar.gz 完整性")
    p_cs.add_argument("--src-dir", required = True, type = Path)
    p_cs.add_argument("--only", default = None)

    return parser.parse_args(args = argv)


def main(argv: list | None = None) -> int:
    args = parse_args(argv = argv)
    if args.cmd == "pack":
        only = _parse_only(spec = args.only, default_all = True)
        report = run_pack(
            out_dir = args.out_dir,
            t85_root = args.t85_root,
            eval_av_180 = args.eval_av_180,
            t88_eval_42 = args.t88_eval_42,
            t88_probe_13 = args.t88_probe_13,
            t88_probe_audio_dir = args.t88_probe_audio_dir,
            only = only,
            overwrite = bool(args.overwrite),
            pigz_threads = int(args.pigz_threads),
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
            skip_extract = bool(args.skip_extract),
        )
        print(json.dumps(obj = summary, ensure_ascii = False, indent = 2), flush = True)
        return 0

    if args.cmd == "verify-local":
        report = run_verify_local(
            dest = args.dest,
            model_dir = args.model_dir,
            verify_decode_samples = int(args.verify_decode_samples),
            audio_timestamp_interval = float(args.audio_timestamp_interval),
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
