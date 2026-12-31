"""准备实验 v2c 的本机零下载存量数据（在 envs/mllm-eval 中运行）：

1. anchors：从 v2b 分片（加上 worldspeech-pt 未用余量）按固定种子抽取 en/es/it/pt 各 50 小时干净带标点录音；
2. surplus：从 audio-not-in-v2b 解出未进过 v2b 的人工核验余量（cv22-de、cv22-fr、magicdata-zh），将同说话人连续短句
   拼接为 10–20 秒片段，直接写出训练用 manifest.jsonl；
3. worldspeech-dual：从 audio-not-in-v2b 解出 worldspeech-ru/ko/tr 未进过 v2b 的音频余量，复用已跑完的 Qwen3-ASR
   主识别结果与 60% 虚拟切分记录，准备供第二模型（GigaAM-CTC / Fun-ASR / omniASR）双重交叉核对的输出目录；
4. refilter-subtitles：从 v2b 分片按顺序流式解出 ReazonSpeech（ja）与 MGB-2（ar）音频，去掉 human_verified 标记，
   准备供高精度 ASR 做 CER <= 10% 多人字幕漏标清洗的输出目录。
"""

import argparse
import io
import json
import random
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline.realspeech.join_short import join_transcripts
from pipeline.train.shards import ShardReader, load_locations, read_header

SAMPLING_RATE = 16000


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(file = tmp, mode = "w", encoding = "utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(obj = row, ensure_ascii = False) + "\n")
    tmp.replace(path)


def _encode_flac_bytes(wave: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(file = buf, data = wave, samplerate = SAMPLING_RATE, format = "FLAC")
    return buf.getvalue()


def _parallel_write_files(items: list[tuple[Path, bytes]]) -> None:
    """并发写入一批小文件，缓解 WSL /mnt/f（NTFS 9P）单线程建文件的元数据延迟。"""
    if not items:
        return

    def _one(pair: tuple[Path, bytes]) -> None:
        dst, data = pair
        if not dst.exists():
            dst.write_bytes(data = data)

    with ThreadPoolExecutor(max_workers = 16) as pool:
        list(pool.map(_one, items))


def extract_anchors(
    v2b_manifest: Path,
    shard_index: Path,
    shard_dir: Path,
    pt_surplus_tar: Path,
    pt_batch_dir: Path,
    out_root: Path,
    hours_per_lang: float = 50.0,
    seed: int = 20261221,
) -> dict:
    """抽取 en/es/it 各 hours_per_lang 小时，pt 抽一半 Common Voice + 一半未用 WorldSpeech 长片段。"""
    targets = {
        "en": (hours_per_lang, lambda r: "LibriSpeech" in r.get("source", "")),
        "es": (hours_per_lang, lambda r: "Common Voice" in r.get("source", "")),
        "it": (hours_per_lang, lambda r: "Common Voice" in r.get("source", "")),
        "pt": (hours_per_lang * 0.5, lambda r: "Common Voice" in r.get("source", "")),
    }
    candidates = defaultdict(list)
    with open(file = v2b_manifest, mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(s = line)
            lang = row.get("lang")
            if lang in targets and row.get("offset_s") is None and targets[lang][1](row):
                candidates[lang].append(row)

    selected = {}
    for lang, (target_h, _) in targets.items():
        pool = candidates[lang]
        random.Random(f"{seed}:anchor:{lang}").shuffle(pool)
        chosen, acc_s = [], 0.0
        limit_s = target_h * 3600.0
        for row in pool:
            dur = float(row.get("duration_s") or 0.0)
            if dur <= 0:
                continue
            if acc_s + dur > limit_s * 1.01 and acc_s >= limit_s * 0.99:
                break
            chosen.append(row)
            acc_s += dur
            if acc_s >= limit_s:
                break
        selected[lang] = chosen

    header = read_header(index_path = shard_index)
    locations = load_locations(header = header)
    reader = ShardReader(shards = header["shards"], dirs = [shard_dir])

    summary = {}
    try:
        for lang, rows in selected.items():
            lang_dir = out_root / f"anchor-{lang}"
            audio_dir = lang_dir / "audio"
            audio_dir.mkdir(parents = True, exist_ok = True)
            # 按分片与字节偏移升序流式读取，避免跨分片随机寻道
            with_loc = []
            for row in rows:
                loc = locations.get(row["audio_path"])
                if loc is not None:
                    with_loc.append((loc, row))
            with_loc.sort(key = lambda pair: (pair[0][0], pair[0][1]))
            out_rows = []
            batch_writes = []
            for loc, row in with_loc:
                fname = Path(row["audio_path"]).name
                dst = audio_dir / fname
                if not dst.exists():
                    batch_writes.append((dst, reader.read(location = loc)))
                    if len(batch_writes) >= 512:
                        _parallel_write_files(items = batch_writes)
                        batch_writes = []
                new_row = dict(row)
                new_row["audio_path"] = f"audio/{fname}"
                out_rows.append(new_row)
            if batch_writes:
                _parallel_write_files(items = batch_writes)
            if lang != "pt":
                _write_jsonl(path = lang_dir / "manifest.jsonl", rows = out_rows)
                hrs = sum(float(r["duration_s"]) for r in out_rows) / 3600
                summary[lang] = {"rows": len(out_rows), "hours": round(hrs, 2)}
            else:
                pt_cv_rows = out_rows
    finally:
        reader.close()
    del locations

    # pt 另一半从 worldspeech-pt 未进 v2b 的余量 tar 流式抽取（带自然 15–30s 长句）
    pt_dir = out_root / "anchor-pt"
    pt_audio_dir = pt_dir / "audio"
    pt_audio_dir.mkdir(parents = True, exist_ok = True)
    ws_by_file = defaultdict(list)
    with open(file = pt_batch_dir / "manifest.jsonl", mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if line.strip():
                r = json.loads(s = line)
                ws_by_file[Path(r["audio_path"]).name].append(r)

    ws_target_s = hours_per_lang * 0.5 * 3600.0
    ws_acc_s = 0.0
    pt_ws_rows = []
    with tarfile.open(name = pt_surplus_tar, mode = "r") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".flac"):
                continue
            fname = Path(member.name).name
            entries = ws_by_file.get(fname)
            if not entries:
                continue
            raw = tar.extractfile(member = member).read()
            (pt_audio_dir / fname).write_bytes(data = raw)
            for entry in entries:
                new_row = dict(entry)
                new_row["audio_path"] = f"audio/{fname}"
                pt_ws_rows.append(new_row)
                ws_acc_s += float(entry.get("duration_s") or 0.0)
            if ws_acc_s >= ws_target_s:
                break

    all_pt = pt_cv_rows + pt_ws_rows
    _write_jsonl(path = pt_dir / "manifest.jsonl", rows = all_pt)
    summary["pt"] = {
        "rows": len(all_pt),
        "cv_rows": len(pt_cv_rows),
        "ws_rows": len(pt_ws_rows),
        "hours": round(sum(float(r["duration_s"]) for r in all_pt) / 3600, 2),
    }
    return summary


def extract_human_surplus(
    batch_dir: Path,
    surplus_tar: Path,
    out_dir: Path,
    max_hours: float = 0.0,
    join_min_s: float = 10.0,
    join_max_s: float = 20.0,
    pause_s: float = 0.18,
    exclude_dirs: list[Path] | None = None,
) -> dict:
    """解出未进 v2b 的人工核验余量（cv22-de/fr、magicdata-zh），将同说话人短句合并至 10–20s 并写出 manifest.jsonl。"""
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents = True, exist_ok = True)
    by_file = {}
    with open(file = batch_dir / "manifest.jsonl", mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(s = line)
                by_file[Path(row["audio_path"]).name] = row

    seen_base_ids: set[str] = set()
    for ex_dir in exclude_dirs or []:
        mf = ex_dir / "manifest.jsonl"
        if mf.exists():
            with open(file = mf, mode = "r", encoding = "utf-8") as handle:
                for line in handle:
                    if line.strip():
                        sid = str(json.loads(s = line).get("sample_id") or "")
                        seen_base_ids.add(sid)
                        if "_j" in sid:
                            seen_base_ids.add(sid.rsplit(sep = "_j", maxsplit = 1)[0])

    skip_until_idx = -1
    if seen_base_ids:
        with tarfile.open(name = surplus_tar, mode = "r") as tar:
            for idx, member in enumerate(tar):
                if not member.isfile() or not member.name.endswith(".flac"):
                    continue
                row = by_file.get(Path(member.name).name)
                if row is not None and row["sample_id"] in seen_base_ids:
                    skip_until_idx = idx
        if skip_until_idx >= 0:
            # 额外跳过末尾可能残留在说话人缓冲区但未刷出的少量片段，确保零重叠
            skip_until_idx += 256

    pause_wave = np.zeros(shape = int(round(pause_s * SAMPLING_RATE)), dtype = np.float32)
    buffers = defaultdict(list)  # voice_id -> [(row, wave)]
    buf_durs = defaultdict(float)
    out_rows = []
    acc_s = 0.0
    limit_s = max_hours * 3600.0 if max_hours > 0 else None
    joined_count = 0
    write_queue: list[tuple[Path, bytes]] = []

    def queue_flac(dst: Path, wave: np.ndarray) -> None:
        if not dst.exists():
            write_queue.append((dst, _encode_flac_bytes(wave = wave)))
            if len(write_queue) >= 512:
                _parallel_write_files(items = write_queue)
                write_queue.clear()

    def flush_speaker(spk: str) -> None:
        nonlocal acc_s, joined_count
        items = buffers.pop(spk, [])
        buf_durs.pop(spk, None)
        if not items:
            return
        if len(items) == 1:
            row, wave = items[0]
            fname = Path(row["audio_path"]).name
            queue_flac(dst = audio_dir / fname, wave = wave)
            new_row = dict(row)
            new_row["audio_path"] = f"audio/{fname}"
            new_row["duration_s"] = round(len(wave) / SAMPLING_RATE, 3)
            out_rows.append(new_row)
            acc_s += new_row["duration_s"]
            return
        first_row = items[0][0]
        lang = first_row["lang"]
        parts = []
        for idx, (_, wave) in enumerate(items):
            if idx > 0 and len(pause_wave) > 0:
                parts.append(pause_wave)
            parts.append(wave)
        merged_wave = np.concatenate(parts)
        new_id = f"{first_row['sample_id']}_j{len(items):02d}"
        fname = f"{new_id}.flac"
        queue_flac(dst = audio_dir / fname, wave = merged_wave)
        joined_text = join_transcripts(texts = [r["original"] for r, _ in items], lang = lang)
        joined_script = join_transcripts(texts = [r.get("script") or r["original"] for r, _ in items], lang = lang)
        dur = round(len(merged_wave) / SAMPLING_RATE, 3)
        new_row = {
            **first_row,
            "sample_id": new_id,
            "entry_id": new_id,
            "audio_path": f"audio/{fname}",
            "duration_s": dur,
            "original": joined_text,
            "script": joined_script,
        }
        out_rows.append(new_row)
        acc_s += dur
        joined_count += 1

    with tarfile.open(name = surplus_tar, mode = "r") as tar:
        for idx, member in enumerate(tar):
            if idx <= skip_until_idx:
                continue
            if not member.isfile() or not member.name.endswith(".flac"):
                continue
            fname = Path(member.name).name
            row = by_file.get(fname)
            if row is None or row["sample_id"] in seen_base_ids:
                continue
            raw = tar.extractfile(member = member).read()
            wave, sr = sf.read(file = io.BytesIO(initial_bytes = raw), dtype = "float32", always_2d = True)
            wave = wave.mean(axis = 1)
            if sr != SAMPLING_RATE:
                import torch
                import torchaudio

                wave = torchaudio.functional.resample(
                    waveform = torch.from_numpy(wave).unsqueeze(0),
                    orig_freq = sr,
                    new_freq = SAMPLING_RATE,
                ).squeeze(0).numpy()
            dur = len(wave) / SAMPLING_RATE
            spk = str(row.get("voice_id") or "")
            if not spk or dur >= join_min_s:
                out_fname = fname
                queue_flac(dst = audio_dir / out_fname, wave = wave)
                new_row = dict(row)
                new_row["audio_path"] = f"audio/{out_fname}"
                new_row["duration_s"] = round(dur, 3)
                out_rows.append(new_row)
                acc_s += new_row["duration_s"]
            else:
                cur_dur = buf_durs[spk]
                next_dur = (cur_dur + pause_s + dur) if cur_dur > 0 else dur
                if cur_dur > 0 and next_dur > join_max_s:
                    flush_speaker(spk = spk)
                    next_dur = dur
                buffers[spk].append((row, wave))
                buf_durs[spk] = next_dur
                if next_dur >= join_min_s:
                    flush_speaker(spk = spk)
            if limit_s is not None and acc_s >= limit_s:
                break

    for spk in list(buffers.keys()):
        if limit_s is not None and acc_s >= limit_s:
            break
        flush_speaker(spk = spk)
    if write_queue:
        _parallel_write_files(items = write_queue)
        write_queue.clear()

    _write_jsonl(path = out_dir / "manifest.jsonl", rows = out_rows)
    return {
        "out_dir": str(out_dir),
        "rows": len(out_rows),
        "joined_rows": joined_count,
        "hours": round(acc_s / 3600, 2),
    }


def stage_worldspeech_dual(
    batch_dir: Path,
    surplus_tar: Path,
    out_dir: Path,
    max_hours: float,
    exclude_dirs: list[Path] | None = None,
) -> dict:
    """解出未进 v2b 的 WorldSpeech 音频并复用已有 Qwen3-ASR 主识别结果，供交叉 ASR 双核对。"""
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents = True, exist_ok = True)

    excluded_ids: set[str] = set()
    excluded_fnames: set[str] = set()
    for ex_dir in exclude_dirs or []:
        for jf in ("tasks.jsonl", "synth_results.jsonl", "manifest.jsonl"):
            p = ex_dir / jf
            if p.exists():
                with open(file = p, mode = "r", encoding = "utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            r = json.loads(s = line)
                            if r.get("sample_id"):
                                excluded_ids.add(r["sample_id"])
                            if r.get("audio_path"):
                                excluded_fnames.add(Path(r["audio_path"]).name)

    synth_by_file = defaultdict(list)
    with open(file = batch_dir / "synth_results.jsonl", mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(s = line)
                fname = Path(row["audio_path"]).name
                if fname in excluded_fnames or row.get("sample_id") in excluded_ids:
                    continue
                synth_by_file[fname].append(row)

    extracted_files = set()
    wanted_ids = set()
    acc_s = 0.0
    limit_s = max_hours * 3600.0
    batch_writes = []
    with tarfile.open(name = surplus_tar, mode = "r") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".flac"):
                continue
            fname = Path(member.name).name
            srows = synth_by_file.get(fname)
            if not srows:
                continue
            dst = audio_dir / fname
            if not dst.exists():
                batch_writes.append((dst, tar.extractfile(member = member).read()))
                if len(batch_writes) >= 512:
                    _parallel_write_files(items = batch_writes)
                    batch_writes = []
            extracted_files.add(fname)
            for srow in srows:
                wanted_ids.add(srow["sample_id"])
                acc_s += float(srow.get("duration_s") or 0.0)
            if acc_s >= limit_s:
                break
    if batch_writes:
        _parallel_write_files(items = batch_writes)

    prim_hyps = {}
    with open(file = batch_dir / "asr_primary.jsonl", mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(s = line)
            if row["sample_id"] in wanted_ids:
                prim_hyps[row["sample_id"]] = row

    tasks, synths, lengths, primaries = [], [], [], []
    with open(file = batch_dir / "tasks.jsonl", mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            task = json.loads(s = line)
            sid = task["sample_id"]
            if sid not in wanted_ids or sid not in prim_hyps:
                continue
            hyp = " ".join((prim_hyps[sid].get("hypothesis") or "").split())
            task["retranscribe"] = True
            task["source_transcript"] = task.get("original", "")
            task["text"] = hyp
            task["original"] = hyp
            task["target_from"] = "transcript"
            tasks.append(task)

    valid_ids = {t["sample_id"] for t in tasks}
    for fname in sorted(extracted_files):
        for srow in synth_by_file[fname]:
            if srow["sample_id"] in valid_ids:
                new_s = dict(srow)
                new_s["audio_path"] = f"audio/{fname}"
                synths.append(new_s)
                lengths.append({
                    "sample_id": srow["sample_id"],
                    "lang": tasks[0]["lang"] if tasks else "",
                    "duration_s": srow["duration_s"],
                    "chars": 1,
                    "sec_per_char": None,
                    "ok": bool(srow.get("duration_s")),
                    "reason": "" if srow.get("duration_s") else "length_zero_duration",
                })
                primaries.append(prim_hyps[srow["sample_id"]])

    tasks.sort(key = lambda r: r["sample_id"])
    synths.sort(key = lambda r: r["sample_id"])
    lengths.sort(key = lambda r: r["sample_id"])
    primaries.sort(key = lambda r: r["sample_id"])
    lang_by_id = {t["sample_id"]: t["lang"] for t in tasks}
    for lrow in lengths:
        lrow["lang"] = lang_by_id[lrow["sample_id"]]

    _write_jsonl(path = out_dir / "tasks.jsonl", rows = tasks)
    _write_jsonl(path = out_dir / "synth_results.jsonl", rows = synths)
    _write_jsonl(path = out_dir / "length_check.jsonl", rows = lengths)
    _write_jsonl(path = out_dir / "asr_primary.jsonl", rows = primaries)
    # 同步写入 state/asr_primary/qwen3_asr 以便 runner 识别已完成的块
    state_dir = out_dir / "state" / "asr_primary" / "qwen3_asr"
    state_dir.mkdir(parents = True, exist_ok = True)
    _write_jsonl(path = state_dir / "reused_all.jsonl", rows = primaries)

    return {
        "out_dir": str(out_dir),
        "files": len(extracted_files),
        "samples": len(tasks),
        "hours": round(sum(float(s["duration_s"]) for s in synths) / 3600, 2),
    }


def stage_refilter_subtitles(
    batch_dirs: list[Path],
    shard_index: Path,
    shard_dir: Path,
    out_dir: Path,
    max_wmer: float = 100.0,
) -> dict:
    """从 v2b 分片流式解出 ReazonSpeech 或 MGB-2 全量音频并去掉 human_verified，供 CER <= 10% 重筛。"""
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents = True, exist_ok = True)
    header = read_header(index_path = shard_index)
    locations = load_locations(header = header)

    tasks_by_id = {}
    synths_by_id = {}
    to_extract = []  # (loc, fname, sid)
    for bdir in batch_dirs:
        bdir_resolved = bdir.resolve()
        with open(file = bdir / "tasks.jsonl", mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                if line.strip():
                    t = json.loads(s = line)
                    if t.get("mgb2_wmer") is not None and float(t["mgb2_wmer"]) > max_wmer:
                        continue
                    t.pop("human_verified", None)
                    t["target_from"] = "transcript"
                    tasks_by_id[t["sample_id"]] = t
        with open(file = bdir / "synth_results.jsonl", mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                if line.strip():
                    s = json.loads(s = line)
                    sid = s["sample_id"]
                    if sid not in tasks_by_id or s.get("status") != "ok":
                        continue
                    abs_path = str(bdir_resolved / s["audio_path"])
                    loc = locations.get(abs_path)
                    if loc is None:
                        continue
                    fname = Path(s["audio_path"]).name
                    new_s = dict(s)
                    new_s["audio_path"] = f"audio/{fname}"
                    synths_by_id[sid] = new_s
                    to_extract.append((loc, fname, sid))

    del locations
    to_extract.sort(key = lambda item: (item[0][0], item[0][1]))
    reader = ShardReader(shards = header["shards"], dirs = [shard_dir])
    extracted = 0
    batch_writes = []
    try:
        for done, (loc, fname, _) in enumerate(to_extract, start = 1):
            dst = audio_dir / fname
            if not dst.exists():
                batch_writes.append((dst, reader.read(location = loc)))
                if len(batch_writes) >= 512:
                    _parallel_write_files(items = batch_writes)
                    batch_writes = []
            extracted += 1
            if done % 25000 == 0:
                print(f"[refilter-extract] {out_dir.name}: {done}/{len(to_extract)}", flush = True)
        if batch_writes:
            _parallel_write_files(items = batch_writes)
    finally:
        reader.close()

    valid_ids = sorted(synths_by_id.keys())
    tasks = [tasks_by_id[sid] for sid in valid_ids]
    synths = [synths_by_id[sid] for sid in valid_ids]
    lengths = [
        {
            "sample_id": sid,
            "lang": tasks_by_id[sid]["lang"],
            "duration_s": synths_by_id[sid]["duration_s"],
            "chars": max(1, len("".join(tasks_by_id[sid]["text"].split()))),
            "sec_per_char": None,
            "ok": bool(synths_by_id[sid].get("duration_s")),
            "reason": "" if synths_by_id[sid].get("duration_s") else "length_zero_duration",
        }
        for sid in valid_ids
    ]
    _write_jsonl(path = out_dir / "tasks.jsonl", rows = tasks)
    _write_jsonl(path = out_dir / "synth_results.jsonl", rows = synths)
    _write_jsonl(path = out_dir / "length_check.jsonl", rows = lengths)
    return {
        "out_dir": str(out_dir),
        "samples": len(tasks),
        "extracted": extracted,
        "hours": round(sum(float(s["duration_s"]) for s in synths) / 3600, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description = "准备 v2c 本机存量数据与字幕重筛输入")
    sub = parser.add_subparsers(dest = "cmd", required = True)

    p_anc = sub.add_parser("anchors")
    p_anc.add_argument("--v2b-manifest", required = True, type = Path)
    p_anc.add_argument("--shard-index", required = True, type = Path)
    p_anc.add_argument("--shard-dir", required = True, type = Path)
    p_anc.add_argument("--pt-surplus-tar", required = True, type = Path)
    p_anc.add_argument("--pt-batch-dir", required = True, type = Path)
    p_anc.add_argument("--out-root", required = True, type = Path)
    p_anc.add_argument("--hours-per-lang", type = float, default = 50.0)
    p_anc.add_argument("--seed", type = int, default = 20261221)

    p_sur = sub.add_parser("surplus")
    p_sur.add_argument("--batch-dir", required = True, type = Path)
    p_sur.add_argument("--surplus-tar", required = True, type = Path)
    p_sur.add_argument("--out-dir", required = True, type = Path)
    p_sur.add_argument("--max-hours", type = float, default = 0.0)
    p_sur.add_argument("--join-min-s", type = float, default = 10.0)
    p_sur.add_argument("--join-max-s", type = float, default = 20.0)
    p_sur.add_argument("--exclude-dirs", nargs = "*", type = Path, default = [])

    p_ws = sub.add_parser("worldspeech-dual")
    p_ws.add_argument("--batch-dir", required = True, type = Path)
    p_ws.add_argument("--surplus-tar", required = True, type = Path)
    p_ws.add_argument("--out-dir", required = True, type = Path)
    p_ws.add_argument("--max-hours", required = True, type = float)
    p_ws.add_argument("--exclude-dirs", nargs = "*", type = Path, default = [])

    p_ref = sub.add_parser("refilter-subtitles")
    p_ref.add_argument("--batch-dirs", required = True, nargs = "+", type = Path)
    p_ref.add_argument("--shard-index", required = True, type = Path)
    p_ref.add_argument("--shard-dir", required = True, type = Path)
    p_ref.add_argument("--out-dir", required = True, type = Path)
    p_ref.add_argument("--max-wmer", type = float, default = 100.0)

    args = parser.parse_args()
    if args.cmd == "anchors":
        res = extract_anchors(
            v2b_manifest = args.v2b_manifest,
            shard_index = args.shard_index,
            shard_dir = args.shard_dir,
            pt_surplus_tar = args.pt_surplus_tar,
            pt_batch_dir = args.pt_batch_dir,
            out_root = args.out_root,
            hours_per_lang = args.hours_per_lang,
            seed = args.seed,
        )
    elif args.cmd == "surplus":
        res = extract_human_surplus(
            batch_dir = args.batch_dir,
            surplus_tar = args.surplus_tar,
            out_dir = args.out_dir,
            max_hours = args.max_hours,
            join_min_s = args.join_min_s,
            join_max_s = args.join_max_s,
            exclude_dirs = args.exclude_dirs,
        )
    elif args.cmd == "worldspeech-dual":
        res = stage_worldspeech_dual(
            batch_dir = args.batch_dir,
            surplus_tar = args.surplus_tar,
            out_dir = args.out_dir,
            max_hours = args.max_hours,
            exclude_dirs = args.exclude_dirs,
        )
    else:
        res = stage_refilter_subtitles(
            batch_dirs = args.batch_dirs,
            shard_index = args.shard_index,
            shard_dir = args.shard_dir,
            out_dir = args.out_dir,
            max_wmer = args.max_wmer,
        )
    print(json.dumps(obj = res, ensure_ascii = False, indent = 2))


if __name__ == "__main__":
    main()
