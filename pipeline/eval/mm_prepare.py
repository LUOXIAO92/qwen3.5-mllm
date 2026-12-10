"""多模态评测（任务 #72）的数据准备：从评测集镜像（Hugging Face 仓库的原样镜像，只读）读出题目，把图片、视频、
音频整理成推理用的文件（pipeline/eval/mm_media.py），每个评测集写一份 items.jsonl。只用 CPU，两个模型共用。

    python -m pipeline.eval.mm_prepare --data-root <评测集镜像目录> --prep-root <准备目录> --raw-root <解压目录> \\
        --benches mmmu,mmbench_v11,... [--workers 12]

每个评测集的输出在 <准备目录>/<评测集>/：items.jsonl（每行一道题：id、媒体文件、题目字段、答案、分类）、媒体文件、
done.json（写完的标记，有它时跳过）。压缩包（视频、MMAR 的音频）解压到 <解压目录>/<评测集>/，用完删除。

items.jsonl 每行的字段：id（题目编号）、media（{"images": [{path, height, width, tokens}]}、{"video": 元数据 + frames}、
{"audio": {path, duration}}、{"av": 视频文件路径, "av_prep": {frames, audio, meta}, "av_tokens": 交错后的 token 数} 之一）、
q（题目的原始字段，按评测集不同）、answer、meta（分类等）。音视频的 av_prep 由 mm_media.prepare_av 按融合模型的解码规则
写出（--model-dir 为融合模型目录）；融合 processor 不接受的视频（音轨时间不连续等）对应的题目不评测，原因写进
<准备目录>/<评测集>/arrays/failed.json。
题目的提示与打分见 pipeline/eval/mm_bench.py。
"""

from __future__ import annotations

import argparse
import ast
import base64
import csv
import io
import json
import os
import shutil
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from pipeline.eval import mm_media

DONE = "done.json"
MODEL_DIR = Path(__file__).resolve().parents[2] / "qwen3.5-2b-mllm"

# 评测集镜像中的目录名（<组织>__<名称>）
SOURCES = {
    "mmmu": "MMMU__MMMU",
    # VLMEvalKit 的 MMBench_DEV_EN_V11.tsv（URL 与 md5 见 prepare_mmbench）
    "mmbench_v11": "opencompass__MMBench_DEV_EN_V11",
    "ocrbench": "echo840__OCRBench",
    "mathvista": "AI4Math__MathVista",
    "videomme": "lmms-lab__Video-MME",
    "mmau": "gamma-lab-umd__MMAU-test-mini",
    "mmar": "BoJack__MMAR",
    "mmsu": "ddwang2000__MMSU",
    "voicebench": "hlt-lab__voicebench",
    "belebele": "facebook__2M-Belebele",
    "dailyomni": "liarliar__Daily-Omni",
    "worldsense": "honglyhly__WorldSense",
}
# 2M-Belebele 中与项目语言对应的 16 种（没有马来语；阿拉伯语只有埃及方言 arz_Arab，不取）
BELEBELE_LANGS = {
    "zho_Hans": "zh",
    "eng_Latn": "en",
    "jpn_Jpan": "ja",
    "kor_Hang": "ko",
    "deu_Latn": "de",
    "fra_Latn": "fr",
    "rus_Cyrl": "ru",
    "por_Latn": "pt",
    "spa_Latn": "es",
    "ita_Latn": "it",
    "ind_Latn": "id",
    "tha_Thai": "th",
    "vie_Latn": "vi",
    "tgl_Latn": "fil",
    "tur_Latn": "tr",
    "pes_Arab": "fa",
}
VOICEBENCH_SUBSETS = ("openbookqa", "mmsu", "ifeval", "sd-qa")
# 准备时按 limit 只取一部分的评测集（其余评测集总是全部准备，体积小）
LIMITED = ("videomme", "belebele", "dailyomni", "worldsense")


def write_items(out_dir: Path, items: list, extra: dict | None = None) -> None:
    out_dir.mkdir(parents = True, exist_ok = True)
    lines = [json.dumps(obj = item, ensure_ascii = False) for item in items]
    temporary = out_dir / "items.jsonl.tmp"
    temporary.write_text(data = "\n".join(lines) + "\n", encoding = "utf-8")
    temporary.replace(target = out_dir / "items.jsonl")
    mm_media.write_json(path = out_dir / DONE, data = {"items": len(items), "at": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})})


def read_items(prep_dir: Path) -> list:
    with open(file = Path(prep_dir) / "items.jsonl", encoding = "utf-8") as handle:
        return [json.loads(s = line) for line in handle if line.strip()]


def is_done(prep_dir: Path) -> bool:
    return (Path(prep_dir) / DONE).exists() and (Path(prep_dir) / "items.jsonl").exists()


def parquet_rows(path: Path, columns: list | None = None):
    """逐个 row group 读 parquet，逐行产出字典（只读需要的列）。"""
    import pyarrow.parquet as pq

    handle = pq.ParquetFile(source = str(path))
    for group in range(handle.metadata.num_row_groups):
        table = handle.read_row_group(i = group, columns = columns)
        for row in table.to_pylist():
            yield row


def open_image(data: dict):
    from PIL import Image

    image = Image.open(fp = io.BytesIO(initial_bytes = data["bytes"]))
    image.load()
    return image


# ---------------------------------------------------------------- 识图


def prepare_mmmu(source: Path, out_dir: Path, **_) -> list:
    """MMMU validation（900 题，30 个学科）。图片 image_1 … image_7 按题号存成 PNG。"""
    items = []
    for subject_dir in sorted(path for path in source.iterdir() if path.is_dir() and not path.name.startswith(".")):
        files = sorted(subject_dir.glob(pattern = "validation-*.parquet"))
        for path in files:
            for row in parquet_rows(path = path):
                images = {}
                for number in range(1, 8):
                    data = row.get(f"image_{number}")
                    if data and data.get("bytes"):
                        images[str(number)] = mm_media.prepare_image(
                            image = open_image(data = data),
                            out_path = out_dir / "img" / f"{row['id']}_{number}.png",
                        )
                items.append({
                    "id": row["id"],
                    "media": {"images_by_number": images},
                    "q": {
                        "question": row["question"],
                        "options": ast.literal_eval(node_or_string = row["options"]) if row["options"] else [],
                        "question_type": row["question_type"],
                    },
                    "answer": row["answer"],
                    "meta": {"subject": subject_dir.name, "subfield": row["subfield"], "difficulty": row["topic_difficulty"]},
                })
    return items


MMBENCH_TSV = "MMBench_DEV_EN_V11.tsv"
# VLMEvalKit vlmeval/dataset/image_mcq.py 中登记的 MMBench_DEV_EN_V11 的 md5（URL 为
# https://opencompass.openxlab.space/utils/benchmarks/MMBench/MMBench_DEV_EN_V11.tsv）
MMBENCH_MD5 = "30c05be8f2f347a50be25aa067248184"
CIRCULAR_STRIDE = 1_000_000


def tsv_rows(path: Path) -> list:
    """读 VLMEvalKit 的 TSV，每行一个字典（值都是字符串）。VLMEvalKit 用 pandas 读（keep_default_na = False、
    na_values = [""]），只有空字符串算缺失，这里同样只把空字符串当作缺失。"""
    csv.field_size_limit(sys.maxsize)
    with open(file = path, newline = "", encoding = "utf-8") as handle:
        return list(csv.DictReader(handle, delimiter = "\t"))


def prepare_mmbench(source: Path, out_dir: Path, **_) -> list:
    """MMBench 英文 dev v1.1（VLMEvalKit 的 MMBench_DEV_EN_V11.tsv，4,876 行，模型卡所用的版本）。

    TSV 已经含有 CircularEval 的各个轮换版本：index 小于 1,000,000 的 1,292 行是原题，index 为「原题 index + k × 1,000,000」
    的行是同一题选项轮换后的版本（答案字母随之改变），这些行的 image 字段只写原题的 index（VLMEvalKit 载入时按 index 换成
    那一行的图片）。这里每道原题写一条，它和各个轮换版本按 index 排序放进 q.circular（每个版本的题目、提示、选项与答案），
    VLMEvalKit 的 CircularEval 同样按 index % 1,000,000 分组。选项 A–D 只把空字符串当作缺失（与 VLMEvalKit 的读法相同）。"""
    import hashlib

    path = Path(source) / MMBENCH_TSV
    digest = hashlib.md5(data = path.read_bytes(), usedforsecurity = False).hexdigest()
    if digest != MMBENCH_MD5:
        raise ValueError(f"{path} 的 md5 为 {digest}，与 VLMEvalKit 登记的 {MMBENCH_MD5} 不同")
    rows = tsv_rows(path = path)
    images = {row["index"]: row["image"] for row in rows}
    groups = {}
    for row in rows:
        groups.setdefault(int(row["index"]) % CIRCULAR_STRIDE, []).append(row)
    items = []
    for base in sorted(groups):
        variants = sorted(groups[base], key = lambda row: int(row["index"]))
        if int(variants[0]["index"]) != base:
            raise ValueError(f"MMBench 第 {base} 组没有原题（index < {CIRCULAR_STRIDE}）")
        encoded = {}
        for row in variants:
            image = row["image"]
            # 与 VLMEvalKit ImageBaseDataset 相同：不超过 64 个字符的 image 是另一行的 index
            if len(image) <= 64:
                image = images[image]
            encoded[image] = row["index"]
        if len(encoded) != 1:
            raise ValueError(f"MMBench 第 {base} 组的轮换版本用了不同的图片：{sorted(encoded.values())}")
        data = {"bytes": base64.b64decode(s = next(iter(encoded)))}
        image = mm_media.prepare_image(image = open_image(data = data), out_path = out_dir / "img" / f"{base}.png")
        circular = []
        for row in variants:
            options = {letter: row[letter] for letter in "ABCD" if row.get(letter, "") != ""}
            if row["answer"] not in options:
                raise ValueError(f"MMBench index {row['index']} 的答案 {row['answer']} 不在选项 {sorted(options)} 中")
            circular.append({
                "index": row["index"],
                "question": row["question"],
                "hint": row["hint"] if row.get("hint", "") != "" else None,
                "options": options,
                "answer": row["answer"],
            })
        first = variants[0]
        items.append({
            "id": str(base),
            "media": {"images": [image]},
            "q": {"question": first["question"], "circular": circular},
            "answer": first["answer"],
            "meta": {"category": first["category"], "l2_category": first["l2-category"], "versions": len(circular)},
        })
    return items


def prepare_ocrbench(source: Path, out_dir: Path, **_) -> list:
    items = []
    for number, row in enumerate(parquet_rows(path = source / "data" / "test-00000-of-00001.parquet")):
        image = mm_media.prepare_image(image = open_image(data = row["image"]), out_path = out_dir / "img" / f"{number:04d}.png")
        items.append({
            "id": f"{number:04d}",
            "media": {"images": [image]},
            "q": {"question": row["question"]},
            "answer": list(row["answer"]),
            "meta": {"dataset": row["dataset"], "question_type": row["question_type"]},
        })
    return items


def prepare_mathvista(source: Path, out_dir: Path, **_) -> list:
    path = next((source / "data").glob(pattern = "testmini-*.parquet"))
    items = []
    for row in parquet_rows(path = path):
        image = mm_media.prepare_image(image = open_image(data = row["decoded_image"]), out_path = out_dir / "img" / f"{row['pid']}.png")
        meta = row["metadata"] or {}
        items.append({
            "id": row["pid"],
            "media": {"images": [image]},
            "q": {
                "query": row["query"],
                "question": row["question"],
                "choices": list(row["choices"]) if row["choices"] is not None else None,
                "unit": row["unit"],
                "precision": row["precision"],
                "question_type": row["question_type"],
                "answer_type": row["answer_type"],
            },
            "answer": row["answer"],
            "meta": {key: meta.get(key) for key in ("category", "task", "context", "grade", "source", "skills")},
        })
    return items


# ---------------------------------------------------------------- 视频


def _video_job(video_path: str, out_stem: str) -> tuple:
    import torch

    torch.set_num_threads(2)
    try:
        return out_stem, mm_media.prepare_video(video_path = Path(video_path), out_stem = Path(out_stem)), None
    except Exception as error:  # 单个视频失败时记下原因，不中断其他视频
        return out_stem, None, f"{type(error).__name__}: {error}"


def prepare_videomme(source: Path, out_dir: Path, raw_dir: Path, workers: int, log, limit: int | None = None, **_) -> list:
    """Video-MME（2,700 题，900 段视频，不带字幕）。逐个压缩包解压到 raw_dir、取帧缩放（mm_media.prepare_video）、
    删掉解压出的视频。limit 给出时只准备前 limit 题用到的视频（冒烟测试）。"""
    rows = list(parquet_rows(path = source / "videomme" / "test-00000-of-00001.parquet"))
    if limit is not None:
        rows = rows[:limit]
    wanted = {row["videoID"] for row in rows}
    frames_dir = out_dir / "frames"
    done = {path.stem for path in frames_dir.glob(pattern = "*.json")} if frames_dir.exists() else set()
    failed = {}
    for archive in sorted(source.glob(pattern = "videos_chunked_*.zip")):
        if wanted <= done:
            break
        with zipfile.ZipFile(file = archive) as handle:
            members = [name for name in handle.namelist() if name.endswith(".mp4") and Path(name).stem in wanted - done]
            if not members:
                continue
            target = raw_dir / archive.stem
            target.mkdir(parents = True, exist_ok = True)
            log(f"{archive.name}：解压 {len(members)} 段视频")
            for name in members:
                handle.extract(member = name, path = target)
        jobs = {str(target / name): str(frames_dir / Path(name).stem) for name in members}
        with ProcessPoolExecutor(max_workers = workers) as pool:
            futures = [pool.submit(_video_job, path, stem) for path, stem in jobs.items()]
            for future in as_completed(futures):
                stem, meta, error = future.result()
                if error is None:
                    done.add(Path(stem).name)
                else:
                    failed[Path(stem).name] = error
                    log(f"视频 {Path(stem).name} 失败：{error}")
        shutil.rmtree(path = target)
        log(f"{archive.name}：完成，累计 {len(done)} / {len(wanted)} 段")
    items = []
    for row in rows:
        stem = row["videoID"]
        meta_path = frames_dir / f"{stem}.json"
        if not meta_path.exists():
            continue
        meta = json.loads(s = meta_path.read_text(encoding = "utf-8"))
        items.append({
            "id": row["question_id"],
            "media": {"video": {"frames": str(frames_dir / f"{stem}.npy"), "meta": meta}},
            "q": {"question": row["question"], "options": list(row["options"])},
            "answer": row["answer"],
            "meta": {
                "video_id": row["video_id"],
                "duration": row["duration"],
                "domain": row["domain"],
                "sub_category": row["sub_category"],
                "task_type": row["task_type"],
            },
        })
    missing = sorted(wanted - done)
    if missing:
        log(f"Video-MME：{len(missing)} 段视频没有准备好（{missing[:5]}），对应的题目不评测")
    return items


# ---------------------------------------------------------------- 音频


def _audio_job(source, out_path: str) -> tuple:
    try:
        return out_path, mm_media.convert_audio(source = source, out_path = Path(out_path)), None
    except Exception as error:
        return out_path, None, f"{type(error).__name__}: {error}"


def convert_many(jobs: list, workers: int, log) -> dict:
    """[(音频字节或路径, 输出路径)] 并行转成 16 kHz FLAC，返回 {输出路径: 时长或 None}（已存在的跳过）。"""
    import soundfile as sf

    durations = {}
    todo = []
    for source, out_path in jobs:
        if Path(out_path).exists():
            durations[str(out_path)] = float(sf.info(file = str(out_path)).duration)
        else:
            todo.append((source, str(out_path)))
    with ProcessPoolExecutor(max_workers = workers) as pool:
        for future in as_completed([pool.submit(_audio_job, source, out_path) for source, out_path in todo]):
            out_path, duration, error = future.result()
            durations[out_path] = duration
            if error is not None:
                log(f"音频 {out_path} 转换失败：{error}")
    return durations


def prepare_mmau(source: Path, out_dir: Path, workers: int, log, **_) -> list:
    rows = list(parquet_rows(path = source / "test_mini.parquet"))
    jobs = []
    for row in rows:
        attributes = json.loads(s = row["other_attributes"])
        row["_attributes"] = attributes
        jobs.append((row["context"]["bytes"], out_dir / "audio" / f"{attributes['id']}.flac"))
    durations = convert_many(jobs = jobs, workers = workers, log = log)
    items = []
    for row, (_, path) in zip(rows, jobs):
        attributes = row["_attributes"]
        items.append({
            "id": attributes["id"],
            "media": {"audio": {"path": str(path), "duration": durations.get(str(path))}},
            "q": {"question": row["instruction"], "choices": list(row["choices"])},
            "answer": row["answer"],
            "meta": {key: attributes.get(key) for key in ("task", "category", "sub-category", "difficulty", "dataset")},
        })
    return items


def prepare_mmar(source: Path, out_dir: Path, raw_dir: Path, workers: int, log, **_) -> list:
    meta = json.loads(s = (source / "MMAR-meta.json").read_text(encoding = "utf-8"))
    wanted = {Path(row["audio_path"]).name for row in meta}
    have = {path.stem + ".wav" for path in (out_dir / "audio").glob(pattern = "*.flac")} if (out_dir / "audio").exists() else set()
    if not wanted <= have:
        raw_dir.mkdir(parents = True, exist_ok = True)
        log("MMAR：解压 mmar-audio.tar.gz")
        with tarfile.open(name = str(source / "mmar-audio.tar.gz")) as handle:
            handle.extractall(path = raw_dir, filter = "data")
    jobs = [(str(raw_dir / "audio" / Path(row["audio_path"]).name), out_dir / "audio" / f"{Path(row['audio_path']).stem}.flac") for row in meta]
    durations = convert_many(jobs = jobs, workers = workers, log = log)
    if raw_dir.exists():
        shutil.rmtree(path = raw_dir)
    items = []
    for row, (_, path) in zip(meta, jobs):
        items.append({
            "id": row["id"],
            "media": {"audio": {"path": str(path), "duration": durations.get(str(path))}},
            "q": {"question": row["question"], "choices": list(row["choices"])},
            "answer": row["answer"],
            "meta": {key: row.get(key) for key in ("modality", "category", "sub-category", "language")},
        })
    return items


def prepare_mmsu(source: Path, out_dir: Path, workers: int, log, **_) -> list:
    rows = []
    jobs = []
    for path in sorted((source / "data").glob(pattern = "train-*.parquet")):
        for row in parquet_rows(path = path):
            out_path = out_dir / "audio" / f"{row['id']}.flac"
            jobs.append((row["audio"]["bytes"], out_path))
            row.pop("audio")
            rows.append(row)
    durations = convert_many(jobs = jobs, workers = workers, log = log)
    items = []
    for row, (_, path) in zip(rows, jobs):
        items.append({
            "id": row["id"],
            "media": {"audio": {"path": str(path), "duration": durations.get(str(path))}},
            "q": {"question": row["question"], "choices": [row["choice_a"], row["choice_b"], row["choice_c"], row["choice_d"]]},
            "answer": row["answer_gt"],
            "meta": {
                "task_name": row["task_name"],
                "category": row["category"],
                "sub_category": row["sub-category"],
                "sub_sub_category": row["sub-sub-category"],
            },
        })
    return items


def prepare_voicebench(source: Path, out_dir: Path, workers: int, log, **_) -> list:
    """VoiceBench 的 openbookqa、mmsu、ifeval、sd-qa 四个子集（输入只有语音，题目文字只用于打分）。"""
    rows = []
    jobs = []
    for subset in VOICEBENCH_SUBSETS:
        for path in sorted((source / subset).glob(pattern = "*.parquet")):
            part = path.name.split("-")[0]
            for number, row in enumerate(parquet_rows(path = path)):
                ident = f"{subset}/{part}/{number:04d}"
                out_path = out_dir / "audio" / subset / part / f"{number:04d}.flac"
                jobs.append((row["audio"]["bytes"], out_path))
                row.pop("audio")
                row["_id"] = ident
                row["_subset"] = subset
                row["_part"] = part
                rows.append(row)
    durations = convert_many(jobs = jobs, workers = workers, log = log)
    items = []
    for row, (_, path) in zip(rows, jobs):
        item = {
            "id": row["_id"],
            "media": {"audio": {"path": str(path), "duration": durations.get(str(path))}},
            "q": {"prompt": row["prompt"]},
            "answer": row.get("reference"),
            "meta": {"subset": row["_subset"], "part": row["_part"]},
        }
        if row["_subset"] == "ifeval":
            item["q"]["key"] = row["key"]
            item["q"]["instruction_id_list"] = list(row["instruction_id_list"])
            item["q"]["kwargs"] = [
                {key: value for key, value in kwargs.items() if value is not None}
                for kwargs in row["kwargs"]
            ]
        if row["_subset"] == "mmsu":
            item["meta"]["category"] = row.get("category")
        items.append(item)
    return items


def _belebele_language(source: str, lang_code: str, out_dir: str, limit: int | None = None) -> tuple:
    """一种语言：每段文章取每句的第一段录音首尾相接写成一个 FLAC；有句子没有录音的文章不用。"""
    import numpy as np

    path = Path(source) / "data" / f"lang={lang_code}" / f"{lang_code}.parquet"
    columns = [
        "link", "question_number", "question", "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4",
        "correct_answer_num", "flores", "audio_segments", "unmatched_audio",
    ]
    items = []
    skipped = 0
    for row in parquet_rows(path = path, columns = columns):
        if limit is not None and len(items) >= limit:
            break
        ids = [str(entry["id"]) for entry in (row["flores"] or {}).get("flores_ids") or []]
        segments = row["audio_segments"] or []
        if row["unmatched_audio"] or not ids or len(segments) != len(ids) or any(not group for group in segments):
            skipped += 1
            continue
        passage = "-".join(ids)
        out_path = Path(out_dir) / "audio" / lang_code / f"{passage}.flac"
        if not out_path.exists():
            rates = {int(group[0]["audio"]["sampling_rate"]) for group in segments}
            pieces = [np.asarray(a = group[0]["audio"]["wav"], dtype = np.float32) for group in segments]
            if len(rates) == 1:
                rate = rates.pop()
            else:
                # 少数文章各句的录音采样率不同（例如 16 kHz 与 48 kHz 混在一起）：每句先用 ffmpeg 转成 16 kHz 再拼接
                pieces = [
                    mm_media.resample(wave = piece, sample_rate = int(group[0]["audio"]["sampling_rate"]))
                    for piece, group in zip(pieces, segments)
                ]
                rate = mm_media.SAMPLING_RATE
            duration = mm_media.write_waveform(wave = np.concatenate(pieces), sample_rate = rate, out_path = out_path)
        else:
            import soundfile as sf

            duration = float(sf.info(file = str(out_path)).duration)
        items.append({
            "id": f"{lang_code}/{passage}/{row['question_number']}",
            "media": {"audio": {"path": str(out_path), "duration": duration}},
            "q": {
                "question": row["question"],
                "choices": [row["mc_answer1"], row["mc_answer2"], row["mc_answer3"], row["mc_answer4"]],
            },
            "answer": int(row["correct_answer_num"]),
            "meta": {"lang": BELEBELE_LANGS[lang_code], "flores_lang": lang_code, "passage": passage},
        })
    return lang_code, items, skipped


def prepare_belebele(source: Path, out_dir: Path, workers: int, log, langs: list | None = None, limit: int | None = None, **_) -> list:
    """2M-Belebele 的 16 种项目语言：语音的文章 + 文字的题目和选项。limit 给出时每种语言只取前 limit 题。"""
    codes = [code for code in BELEBELE_LANGS if langs is None or BELEBELE_LANGS[code] in langs or code in langs]
    items = []
    with ProcessPoolExecutor(max_workers = min(workers, 4)) as pool:
        futures = [pool.submit(_belebele_language, str(source), code, str(out_dir), limit) for code in codes]
        for future in as_completed(futures):
            code, part, skipped = future.result()
            log(f"2M-Belebele {code}：{len(part)} 题（{skipped} 题的文章有句子没有录音，不用）")
            items.extend(part)
    items.sort(key = lambda item: item["id"])
    return items


# ---------------------------------------------------------------- 音视频混合


def _av_job(video_path: str, out_stem: str, model_dir: str) -> tuple:
    import torch

    torch.set_num_threads(2)
    try:
        return out_stem, mm_media.prepare_av(video_path = Path(video_path), out_stem = Path(out_stem), model_dir = Path(model_dir)), None
    except Exception as error:  # 单个视频失败（例如音轨时间不连续，融合 processor 不接受）时记下原因，不中断其他视频
        return out_stem, None, f"{type(error).__name__}: {error}"


def attach_av(items: list, arrays_dir: Path, workers: int, log, model_dir: Path, name: str) -> list:
    """每段视频用 mm_media.prepare_av 写出帧、音频与元数据（已有的跳过），题目中加上这三个文件与交错后的 token 数。
    融合 processor 不接受的视频（音轨时间不连续等）对应的题目不评测，原因写进 arrays/failed.json。"""
    arrays_dir.mkdir(parents = True, exist_ok = True)
    videos = {}
    for item in items:
        videos.setdefault(item["video_id"], item["media"]["av"])
    todo = {video_id: path for video_id, path in videos.items() if not (arrays_dir / f"{video_id}.json").exists()}
    failed_path = arrays_dir / "failed.json"
    failed = json.loads(s = failed_path.read_text(encoding = "utf-8")) if failed_path.exists() else {}
    todo = {video_id: path for video_id, path in todo.items() if video_id not in failed}
    if todo:
        log(f"{name}：{len(todo)} 段视频解码、取帧、缩放（{workers} 个进程）")
        start = time.perf_counter()
        with ProcessPoolExecutor(max_workers = workers) as pool:
            futures = [pool.submit(_av_job, path, str(arrays_dir / video_id), str(model_dir)) for video_id, path in todo.items()]
            for count, future in enumerate(as_completed(futures), start = 1):
                stem, meta, error = future.result()
                if error is not None:
                    log(f"{name}：{Path(stem).name} 失败：{error[:200]}")
                    # 只记下视频本身的问题（融合 processor 抛的 ValueError），其他错误下次重试
                    if error.startswith("ValueError"):
                        failed[Path(stem).name] = error
                if count % 100 == 0:
                    log(f"{name}：{count} / {len(todo)} 段，{time.perf_counter() - start:.0f} 秒")
        mm_media.write_json(path = failed_path, data = failed)
    out = []
    for item in items:
        meta_path = arrays_dir / f"{item['video_id']}.json"
        if not meta_path.exists():
            continue
        meta = json.loads(s = meta_path.read_text(encoding = "utf-8"))
        item["media"]["av_prep"] = {"frames": meta["frames"], "audio": meta["audio"], "meta": str(meta_path)}
        item["media"]["av_tokens"] = meta["av_tokens"]
        item["media"]["duration"] = meta["audio_samples"] / mm_media.SAMPLING_RATE
        out.append(item)
    if len(out) < len(items):
        log(f"{name}：{len(items) - len(out)} 题的视频没有准备好，不评测（融合 processor 不接受的 {len(failed)} 段，原因见 {failed_path}）")
    return out


def mux_av(video: Path, audio: Path, out_path: Path) -> None:
    """视频轨与单独的音频文件合成一个文件（视频流原样复制，音频转成 FLAC），供 use_audio_in_video 读取。"""
    import subprocess

    out_path.parent.mkdir(parents = True, exist_ok = True)
    temporary = out_path.with_name(out_path.stem + ".tmp" + out_path.suffix)
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-i", str(video), "-i", str(audio),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "flac",
        str(temporary),
    ]
    result = subprocess.run(args = command, capture_output = True, check = False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 合成失败：{result.stderr.decode(errors = 'replace')[:300]}")
    temporary.replace(target = out_path)


def has_audio_stream(path: Path) -> bool:
    import subprocess

    result = subprocess.run(
        args = ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output = True,
        text = True,
        check = False,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def prepare_dailyomni(source: Path, out_dir: Path, raw_dir: Path, workers: int, log, model_dir: Path, limit: int | None = None, **_) -> list:
    """Daily-Omni（1,197 题，684 段视频）。视频文件不带音轨时与同目录的 _audio.wav 合成一个 mkv。"""
    qa = json.loads(s = (source / "qa.json").read_text(encoding = "utf-8"))
    if limit is not None:
        qa = qa[:limit]
    wanted = {row["video_id"] for row in qa}
    videos_dir = out_dir / "videos"
    have = {path.stem for path in videos_dir.glob(pattern = "*.mkv")} if videos_dir.exists() else set()
    if not wanted <= have:
        raw_dir.mkdir(parents = True, exist_ok = True)
        log("Daily-Omni：解压 Videos.tar 中用到的视频与音频")
        with tarfile.open(name = str(source / "Videos.tar")) as handle:
            members = [
                member for member in handle
                if member.isfile() and member.name.split("/")[1] in wanted - have
                and (member.name.endswith("_video.mp4") or member.name.endswith("_audio.wav"))
            ]
            handle.extractall(path = raw_dir, members = members, filter = "data")
        for video_id in sorted(wanted - have):
            folder = raw_dir / "Videos" / video_id
            video = folder / f"{video_id}_video.mp4"
            audio = folder / f"{video_id}_audio.wav"
            if not video.exists():
                log(f"Daily-Omni：{video_id} 没有视频文件")
                continue
            if audio.exists():
                mux_av(video = video, audio = audio, out_path = videos_dir / f"{video_id}.mkv")
            elif has_audio_stream(path = video):
                mux_av(video = video, audio = video, out_path = videos_dir / f"{video_id}.mkv")
            else:
                log(f"Daily-Omni：{video_id} 没有音轨也没有音频文件")
        shutil.rmtree(path = raw_dir)
    items = []
    for number, row in enumerate(qa):
        path = videos_dir / f"{row['video_id']}.mkv"
        if not path.exists():
            continue
        items.append({
            "id": f"{row['video_id']}/{number:04d}",
            "media": {"av": str(path)},
            "video_id": row["video_id"],
            "q": {"question": row["Question"], "choices": list(row["Choice"])},
            "answer": row["Answer"],
            "meta": {"type": row.get("Type"), "duration": row.get("video_duration"), "category": row.get("video_category")},
        })
    return attach_av(items = items, arrays_dir = out_dir / "arrays", workers = workers, log = log, model_dir = model_dir, name = "Daily-Omni")


def prepare_worldsense(source: Path, out_dir: Path, raw_dir: Path, workers: int, log, model_dir: Path, limit: int | None = None, **_) -> list:
    """WorldSense（3,172 题，1,662 段视频）。视频从 11 个压缩包中解压到准备目录（视频自带音轨，直接用）。"""
    qa = json.loads(s = (source / "worldsense_qa.json").read_text(encoding = "utf-8"))
    rows = []
    for video_id, entry in qa.items():
        tasks = sorted((key for key in entry if key.startswith("task")), key = lambda key: int(key[4:]))
        for key in tasks:
            rows.append((video_id, key, entry, entry[key]))
    if limit is not None:
        rows = rows[:limit]
    wanted = {video_id for video_id, _, _, _ in rows}
    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents = True, exist_ok = True)
    have = {path.stem for path in videos_dir.glob(pattern = "*.mp4")}
    for archive in sorted(source.glob(pattern = "worldsense_videos_*.zip"), key = lambda path: int(path.stem.split("_")[-1])):
        if wanted <= have:
            break
        with zipfile.ZipFile(file = archive) as handle:
            for name in handle.namelist():
                stem = Path(name).stem
                if name.endswith(".mp4") and stem in wanted - have:
                    with handle.open(name = name) as reader, open(file = videos_dir / f"{stem}.mp4", mode = "wb") as writer:
                        shutil.copyfileobj(fsrc = reader, fdst = writer)
                    have.add(stem)
        log(f"WorldSense：{archive.name} 完成，累计 {len(have & wanted)} / {len(wanted)} 段")
    items = []
    for video_id, key, entry, task in rows:
        path = videos_dir / f"{video_id}.mp4"
        if not path.exists():
            continue
        items.append({
            "id": f"{video_id}/{key}",
            "media": {"av": str(path)},
            "video_id": video_id,
            "q": {"question": task["question"], "choices": list(task["candidates"])},
            "answer": task["answer"],
            "meta": {
                "duration": entry.get("duration"),
                "domain": entry.get("domain"),
                "task_domain": task.get("task_domain"),
                "task_type": task.get("task_type"),
                "audio_class": entry.get("audio_class"),
            },
        })
    return attach_av(items = items, arrays_dir = out_dir / "arrays", workers = workers, log = log, model_dir = model_dir, name = "WorldSense")


PREPARERS = {
    "mmmu": prepare_mmmu,
    "mmbench_v11": prepare_mmbench,
    "ocrbench": prepare_ocrbench,
    "mathvista": prepare_mathvista,
    "videomme": prepare_videomme,
    "mmau": prepare_mmau,
    "mmar": prepare_mmar,
    "mmsu": prepare_mmsu,
    "voicebench": prepare_voicebench,
    "belebele": prepare_belebele,
    "dailyomni": prepare_dailyomni,
    "worldsense": prepare_worldsense,
}


def prepare(
    name: str,
    data_root: Path,
    prep_root: Path,
    raw_root: Path,
    workers: int,
    log,
    limit: int | None = None,
    force: bool = False,
    model_dir: Path = MODEL_DIR,
) -> Path:
    """准备一个评测集（已有 done.json 时跳过），返回它的准备目录。"""
    out_dir = Path(prep_root) / name
    if is_done(prep_dir = out_dir) and not force:
        done = json.loads(s = (out_dir / DONE).read_text(encoding = "utf-8"))
        # 完整准备过的可以用于任何 limit；只准备过一部分时，要求的范围更大就重新准备（已有的媒体文件沿用）
        if done.get("limit") is None or (limit is not None and limit <= done["limit"]):
            return out_dir
    start = time.perf_counter()
    items = PREPARERS[name](
        source = Path(data_root) / SOURCES[name],
        out_dir = out_dir,
        raw_dir = Path(raw_root) / name,
        workers = workers,
        log = log,
        limit = limit,
        model_dir = Path(model_dir),
    )
    recorded = limit if name in LIMITED else None
    write_items(out_dir = out_dir, items = items, extra = {"limit": recorded, "seconds": round(number = time.perf_counter() - start, ndigits = 1)})
    log(f"{name}：{len(items)} 题，{time.perf_counter() - start:.0f} 秒，{out_dir}")
    return out_dir


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required = True, type = Path)
    parser.add_argument("--prep-root", required = True, type = Path)
    parser.add_argument("--raw-root", required = True, type = Path)
    parser.add_argument("--benches", required = True, help = "逗号分隔：" + ",".join(PREPARERS))
    parser.add_argument("--workers", default = max(1, (os.cpu_count() or 4) // 2), type = int)
    parser.add_argument("--limit", default = None, type = int, help = "只准备前这么多题（冒烟测试；视频类只准备这些题用到的视频）")
    parser.add_argument("--force", action = "store_true")
    parser.add_argument("--model-dir", default = MODEL_DIR, type = Path, help = "融合模型目录（音视频混合的解码与 token 数用它的 processor）")
    args = parser.parse_args(args = argv)

    def log(message):
        print(f"{time.strftime('%H:%M:%S')} {message}", flush = True)

    for name in args.benches.split(","):
        prepare(
            name = name,
            data_root = args.data_root,
            prep_root = args.prep_root,
            raw_root = args.raw_root,
            workers = args.workers,
            log = log,
            limit = args.limit,
            force = args.force,
            model_dir = args.model_dir,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
