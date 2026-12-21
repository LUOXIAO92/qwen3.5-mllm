"""从 F 盘 #75 多语言有声视频集提取 16 kHz 单声道音频，严格排除评测视频并按 60/40 规则虚拟切分（在 envs/mllm-eval 中运行）。

支持的数据集目录（均含 manifest.jsonl）：
- BAAI__Chinese-LiPS（人工转写普通话讲座，保留原转写与主/交叉 ASR 比对）
- Mutonix__Vript_Multilingual、ProgramComputer__avspeech-visual-audio、hltcoe__MultiVENT2.0、youtube（重新识别模式）

处理规则：
1. 评测集 100% 物理隔离：加载 T85/exclusions/master_exclusions.json、T84/eval_av_180.jsonl（含 reserve）以及
   T85/final_dataset/replay_eval/*.jsonl，命中 clip_id、youtube_id 或文件主名的视频一律跳过；
2. 长度控制：长于 30 秒的原始视频先在自然停顿处切成 <= 28 秒的基础片段（跳过纯静音段），不超过 30 秒的保持原段；
   随后对所有 > 15 秒的基础片段随机抽 60% 在停顿处记录虚拟切点（virtual_split.jsonl，<= 15 秒），40% 保持 15–28 秒整段。
"""

import argparse
import io
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline.realspeech.materialize import (
    SAMPLING_RATE,
    decode,
    plan_virtual_split,
    split_points,
)
from pipeline.realspeech.select import clean_transcript, safe_id

SOURCE_LICENSES = {
    "BAAI/Chinese-LiPS": "CC-BY-NC-4.0",
    "Mutonix/Vript_Multilingual": "CC-BY-NC-4.0",
    "ProgramComputer/avspeech-visual-audio": "CC-BY-4.0",
    "hltcoe/MultiVENT2.0": "CC-BY-4.0",
    "YouTube via YouTube-Commons": "CC-BY-4.0",
}

MIN_DURATION_S = 1.5
MAX_CLIP_S = 30.0
BASE_SLICE_MAX_S = 28.0
MIN_RMS_DB = -45.0


def load_video_blocklist(work_dir: Path) -> set[str]:
    """汇总所有多模态/有声视频评测集的 clip_id、youtube_id 与文件主名。"""
    blocked = set()
    master = work_dir / "data" / "T85" / "exclusions" / "master_exclusions.json"
    if master.exists():
        data = json.loads(s = master.read_text(encoding = "utf-8"))
        for key in ("eval_av_clips", "eval_av_keys", "t72_uids", "replay_ids", "probe_13_ids"):
            for item in data.get(key) or []:
                blocked.add(str(item))
                blocked.add(Path(str(item)).stem)

    eval_files = [
        work_dir / "data" / "T84" / "eval_av_180.jsonl",
        work_dir / "data" / "T84" / "raw" / "eval_av_180_reserve.jsonl",
    ]
    replay_eval_dir = work_dir / "data" / "T85" / "final_dataset" / "replay_eval"
    if replay_eval_dir.exists():
        eval_files.extend(sorted(replay_eval_dir.glob(pattern = "*.jsonl")))

    for path in eval_files:
        if not path.exists():
            continue
        with open(file = path, mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(s = line)
                for field in ("clip_id", "youtube_id", "sample_id", "av_source_path", "audio_path", "video_path"):
                    val = row.get(field)
                    if val:
                        blocked.add(str(val))
                        blocked.add(Path(str(val)).stem)
    blocked.discard("")
    return blocked


def is_video_blocked(row: dict, blocked: set[str]) -> bool:
    candidates = set()
    for field in ("clip_id", "youtube_id", "video_path", "audio_path"):
        val = row.get(field)
        if val:
            s = str(val)
            candidates.add(s)
            stem = Path(s).stem
            candidates.add(stem)
            # 处理 .audio.mp4 / .video.mp4 双后缀
            if stem.endswith(".audio") or stem.endswith(".video"):
                candidates.add(Path(stem).stem)
    src = row.get("source")
    cid = row.get("clip_id")
    if src and cid:
        candidates.add(f"{src}:{cid}")
    return bool(candidates & blocked)


def rms_db(wave: np.ndarray) -> float:
    if len(wave) == 0:
        return -100.0
    return float(10.0 * np.log10(np.mean(wave.astype(np.float64) ** 2) + 1e-12))


def _extract_one(job: tuple) -> tuple:
    """解码单个视频/音轨，写出不超过 30 秒的 16 kHz 单声道 FLAC（长视频在自然停顿处切至 <= 28s）。"""
    sample_base, media_path, audio_dir_str, slice_long = job
    audio_dir = Path(audio_dir_str)
    existing = sorted(audio_dir.glob(pattern = f"{sample_base}-s[0-9][0-9][0-9].flac"))
    whole = audio_dir / f"{sample_base}.flac"
    if existing:
        return sample_base, [(p.stem, round(sf.info(file = str(p)).duration, 3)) for p in existing], None
    if not slice_long and whole.exists():
        return sample_base, [(whole.stem, round(sf.info(file = str(whole)).duration, 3))], None

    try:
        wave = decode(source = media_path)
    except Exception as error:
        return sample_base, [], f"{type(error).__name__}: {error}"[:200]

    total_s = len(wave) / SAMPLING_RATE
    if total_s < MIN_DURATION_S:
        return sample_base, [], None

    try:
        if total_s <= MAX_CLIP_S and not slice_long:
            if rms_db(wave = wave) < MIN_RMS_DB:
                return sample_base, [], None
            tmp = whole.with_suffix(".tmp.flac")
            buf = io.BytesIO()
            sf.write(file = buf, data = wave, samplerate = SAMPLING_RATE, format = "FLAC")
            tmp.write_bytes(data = buf.getvalue())
            tmp.replace(whole)
            return sample_base, [(sample_base, round(total_s, 3))], None

        spans = split_points(wave = wave, max_seconds = BASE_SLICE_MAX_S)
        pieces = []
        for index, (begin, end) in enumerate(spans):
            seg = wave[begin:end]
            seg_s = len(seg) / SAMPLING_RATE
            if seg_s < MIN_DURATION_S or rms_db(wave = seg) < MIN_RMS_DB:
                continue
            name = f"{sample_base}-s{index:03d}" if len(spans) > 1 else sample_base
            target = audio_dir / f"{name}.flac"
            tmp = target.with_suffix(".tmp.flac")
            buf = io.BytesIO()
            sf.write(file = buf, data = seg, samplerate = SAMPLING_RATE, format = "FLAC")
            tmp.write_bytes(data = buf.getvalue())
            tmp.replace(target)
            pieces.append((name, round(seg_s, 3)))
        return sample_base, pieces, None
    except Exception as error:
        return sample_base, [], f"{type(error).__name__}: {error}"[:200]


def main() -> None:
    parser = argparse.ArgumentParser(description = "从 F 盘 #75 有声视频提取并虚拟切分音频")
    parser.add_argument("--video-dirs", required = True, nargs = "+", type = Path)
    parser.add_argument("--lang", required = True)
    parser.add_argument("--out-dir", required = True, type = Path)
    parser.add_argument("--work-dir", required = True, type = Path)
    parser.add_argument("--max-hours", type = float, default = 0.0, help = "按原始时长累计选够这么多小时即停，0 为全部")
    parser.add_argument("--human-transcript", action = "store_true", help = "保留数据集自带人工转写（如 Chinese-LiPS）")
    parser.add_argument("--virtual-split-share", type = float, default = 0.6)
    parser.add_argument("--virtual-split-seed", type = int, default = 20261221)
    parser.add_argument("--workers", type = int, default = 12)
    args = parser.parse_args()

    blocked = load_video_blocklist(work_dir = args.work_dir)
    audio_dir = args.out_dir / "audio"
    audio_dir.mkdir(parents = True, exist_ok = True)

    candidates = []
    stats = Counter()
    raw_seconds = 0.0
    limit_s = args.max_hours * 3600.0 if args.max_hours > 0 else None
    seen_bases = set()

    for vdir in args.video_dirs:
        vdir = vdir.resolve()
        dataset_tag = re.sub(pattern = r"[^A-Za-z0-9]+", repl = "_", string = vdir.name).strip("_").lower()
        mf = vdir / "manifest.jsonl"
        with open(file = mf, mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(s = line)
                lang = row.get("lang")
                if lang != args.lang:
                    continue
                # Vript 同时给出了 clip_asr_lang，与视频主语言不一致的片段跳过
                if row.get("clip_asr_lang") and row["clip_asr_lang"] != args.lang:
                    stats["clip_lang_mismatch"] += 1
                    continue
                if is_video_blocked(row = row, blocked = blocked):
                    stats["excluded_eval_video"] += 1
                    continue
                rel_media = row.get("audio_path") or row.get("video_path")
                if not rel_media:
                    stats["no_media_path"] += 1
                    continue
                media_path = vdir / rel_media
                if not media_path.exists():
                    stats["missing_file"] += 1
                    continue
                dur = float(row.get("duration") or row.get("duration_s") or 0.0)
                if dur < MIN_DURATION_S:
                    stats["too_short"] += 1
                    continue
                uid = safe_id(text = str(row.get("clip_id") or Path(rel_media).stem))
                sample_base = f"real-v75_{dataset_tag}-{args.lang}-{uid}"
                if sample_base in seen_bases:
                    stats["duplicate_id"] += 1
                    continue
                seen_bases.add(sample_base)
                transcript = clean_transcript(text = str(row.get("transcript") or ""), lang = args.lang)
                if args.human_transcript and (not transcript or dur > MAX_CLIP_S):
                    stats["human_invalid"] += 1
                    continue
                candidates.append({
                    "sample_base": sample_base,
                    "media_path": str(media_path),
                    "duration_s": dur,
                    "transcript": transcript if args.human_transcript else "",
                    "source": row.get("source") or vdir.name,
                    "source_license": SOURCE_LICENSES.get(row.get("source", ""), "CC-BY-4.0"),
                    "source_ref": f"{vdir.name}:{rel_media}",
                    "slice_long": (not args.human_transcript) and (dur > MAX_CLIP_S),
                })
                raw_seconds += dur
                if limit_s is not None and raw_seconds >= limit_s:
                    break
        if limit_s is not None and raw_seconds >= limit_s:
            break

    jobs = [
        (item["sample_base"], item["media_path"], str(audio_dir), item["slice_long"])
        for item in candidates
    ]
    pieces = {}
    errors = {}
    with ProcessPoolExecutor(max_workers = args.workers) as pool:
        for done, (base, item_pieces, err) in enumerate(pool.map(_extract_one, jobs, chunksize = 16), start = 1):
            if err:
                errors[base] = err
            elif item_pieces:
                pieces[base] = item_pieces
            if done % 500 == 0 or done == len(jobs):
                print(
                    f"[video75-{args.lang}] {done}/{len(jobs)} 视频，有效 {len(pieces)}，错误 {len(errors)}",
                    flush = True,
                )

    durations = {
        f"audio/{name}.flac": duration
        for item_pieces in pieces.values()
        for name, duration in item_pieces
    }
    mapping = {}
    if args.virtual_split_share > 0 and not args.human_transcript:
        mapping = plan_virtual_split(
            out_dir = args.out_dir,
            durations = durations,
            share = args.virtual_split_share,
            max_seconds = 15.0,
            seed = args.virtual_split_seed,
            workers = args.workers,
        )

    by_base = {item["sample_base"]: item for item in candidates}
    tasks, synths = [], []
    for base in sorted(pieces):
        meta = by_base[base]
        tts_model = base.split("-")[1]
        for name, duration in pieces[base]:
            relative = f"audio/{name}.flac"
            cuts = mapping.get(relative)
            if cuts:
                bounds = [0.0, *cuts, duration]
                for idx in range(len(bounds) - 1):
                    sid = f"{name}-p{idx:02d}"
                    tasks.append({
                        "sample_id": sid,
                        "entry_id": base,
                        "lang": args.lang,
                        "text": "",
                        "original": "",
                        "source": meta["source"],
                        "source_license": meta["source_license"],
                        "source_ref": meta["source_ref"],
                        "tts_model": tts_model,
                        "mode": "real",
                        "voice_id": meta["source"],
                        "ref_lang": args.lang,
                        "cross_lingual": False,
                        "holdout": False,
                        "split": "train",
                        "seed": 0,
                        "target_from": "transcript",
                        "text_unknown": True,
                        "retranscribe": True,
                    })
                    synths.append({
                        "sample_id": sid,
                        "tts_model": tts_model,
                        "mode": "real",
                        "audio_path": relative,
                        "offset_s": bounds[idx],
                        "duration_s": round(bounds[idx + 1] - bounds[idx], 4),
                        "status": "ok",
                        "error": None,
                    })
            else:
                tasks.append({
                    "sample_id": name,
                    "entry_id": base,
                    "lang": args.lang,
                    "text": meta["transcript"],
                    "original": meta["transcript"],
                    "source": meta["source"],
                    "source_license": meta["source_license"],
                    "source_ref": meta["source_ref"],
                    "tts_model": tts_model,
                    "mode": "real",
                    "voice_id": meta["source"],
                    "ref_lang": args.lang,
                    "cross_lingual": False,
                    "holdout": False,
                    "split": "train",
                    "seed": 0,
                    "target_from": "transcript",
                    **({"text_unknown": True, "retranscribe": True} if not args.human_transcript else {}),
                })
                synths.append({
                    "sample_id": name,
                    "tts_model": tts_model,
                    "mode": "real",
                    "audio_path": relative,
                    "duration_s": duration,
                    "status": "ok",
                    "error": None,
                })

    for fname, rows in (("tasks.jsonl", tasks), ("synth_results.jsonl", synths)):
        tmp = (args.out_dir / fname).with_suffix(".jsonl.tmp")
        with open(file = tmp, mode = "w", encoding = "utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(obj = row, ensure_ascii = False) + "\n")
        tmp.replace(args.out_dir / fname)

    if errors:
        (args.out_dir / "extract_errors.json").write_text(
            data = json.dumps(obj = errors, ensure_ascii = False, indent = 1),
            encoding = "utf-8",
        )
    summary = {
        "lang": args.lang,
        "candidates": len(candidates),
        "extracted_sources": len(pieces),
        "samples": len(tasks),
        "virtual_pieces": sum(1 for s in synths if s.get("offset_s") is not None),
        "audio_hours": round(sum(durations.values()) / 3600, 2),
        "dropped": dict(stats),
        "errors": len(errors),
    }
    (args.out_dir / "extract_stats.json").write_text(
        data = json.dumps(obj = summary, ensure_ascii = False, indent = 2),
        encoding = "utf-8",
    )
    print(json.dumps(obj = summary, ensure_ascii = False))


if __name__ == "__main__":
    main()
