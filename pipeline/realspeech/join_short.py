"""把同一说话人或同一章节相邻的短语音合并成 10–22 秒的中长片段（在 envs/mllm-eval 中运行）。

有声书和分句朗读数据集（如 PhoAudiobook、Zeroth-Korean、VoxPopuli、AISHELL-3）单条录音往往只有 3–6 秒。
本模块在 select 之后、materialize 之前读取 selected.jsonl，测量每条录音的真实时长（parquet 内嵌字节头或本地文件头），
将同一个分片/目录中属于同一说话人（或同一章节 group_key）、行号连续或紧邻的短片段合并到 [target_min_s, target_max_s]
区间（绝不超过 max_duration_s），写出合并后的 selected.jsonl（原文件备份为 selected_unjoined.jsonl）。

合并后的条目 audio.kind 为 "joined"，由 materialize.py 一次性解码并在句间插入 pause_s 秒静音拼接写出 FLAC。
"""

import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import soundfile as sf

_NO_SPACE_LANGS = {"zh", "ja", "th"}


def join_transcripts(texts: list[str], lang: str) -> str:
    """按语言拼接多句转写：中、日、泰直接相连（若句尾无标点则中文补逗号、日语补顿号、泰语留空格），其余语言空格连接。"""
    cleaned = [t.strip() for t in texts if t.strip()]
    if not cleaned:
        return ""
    if lang not in _NO_SPACE_LANGS:
        return " ".join(cleaned)
    if lang == "th":
        return " ".join(cleaned)
    closing = set("，。？！；：、,.?!;:")
    out = [cleaned[0]]
    sep = "，" if lang == "zh" else "、"
    for piece in cleaned[1:]:
        if out[-1] and out[-1][-1] not in closing:
            out.append(sep)
        out.append(piece)
    return "".join(out)


def fill_durations(items: list[dict]) -> None:
    """为缺少 duration_s 的条目从音频文件头或 parquet 音频字节头补齐精确时长。"""
    by_parquet = defaultdict(list)
    for item in items:
        if item.get("duration_s") is not None:
            continue
        audio = item["audio"]
        if audio["kind"] == "parquet":
            by_parquet[audio["path"]].append(item)
        elif audio["kind"] == "file":
            try:
                item["duration_s"] = round(sf.info(file = audio["path"]).duration, 3)
            except Exception:
                item["duration_s"] = None

    if by_parquet:
        import pyarrow.parquet as pq

        for parquet_path, group in by_parquet.items():
            wanted = defaultdict(list)
            for item in group:
                wanted[int(item["audio"]["row"])].append(item)
            pf = pq.ParquetFile(source = parquet_path)
            audio_col = group[0]["audio"].get("column", "audio")
            offset = 0
            for batch in pf.iter_batches(batch_size = 256, columns = [audio_col]):
                cells = batch.column(0).to_pylist()
                for local_idx, cell in enumerate(cells):
                    targets = wanted.pop(offset + local_idx, None)
                    if targets is None:
                        continue
                    try:
                        dur = round(sf.info(file = io.BytesIO(initial_bytes = cell["bytes"])).duration, 3)
                    except Exception:
                        dur = None
                    for item in targets:
                        item["duration_s"] = dur
                offset += len(cells)
                if not wanted:
                    break


def group_key_of(item: dict) -> tuple:
    """返回可合并分组键：(存储分片路径, 说话人或会话编号)。没有说话人编号时不跨条合并。"""
    audio = item["audio"]
    if audio["kind"] not in ("parquet", "file"):
        return ("__singleton__", item["sample_id"])
    extra = item.get("extra") or {}
    group = extra.get("join_group") or item.get("speaker") or ""
    if not group:
        return ("__singleton__", item["sample_id"])
    storage = audio["path"] if audio["kind"] == "parquet" else str(Path(audio["path"]).parent)
    return (storage, str(group))


def coalesce_items(
    items: list[dict],
    target_min_s: float = 10.0,
    target_max_s: float = 22.0,
    max_duration_s: float = 28.0,
    pause_s: float = 0.18,
    max_row_gap: int = 3,
) -> list[dict]:
    """合并同一分组键下紧邻的短条目，返回新条目列表。"""
    merged = []
    buf = []
    buf_dur = 0.0
    buf_key = None
    last_row = None

    def flush() -> None:
        nonlocal buf, buf_dur, buf_key, last_row
        if not buf:
            return
        if len(buf) == 1:
            merged.append(buf[0])
        else:
            first = buf[0]
            lang = first["lang"]
            storage_path = first["audio"]["path"] if first["audio"]["kind"] == "parquet" else ""
            joined_id = f"{first['sample_id']}_j{len(buf):02d}"
            merged.append({
                **first,
                "uid": f"{first['uid']}_j{len(buf):02d}",
                "sample_id": joined_id,
                "transcript": join_transcripts(texts = [x["transcript"] for x in buf], lang = lang),
                "duration_s": round(buf_dur, 3),
                "source_ref": f"{first['source_ref']}..{buf[-1]['source_ref']}",
                "audio": {
                    "kind": "joined",
                    "path": storage_path,
                    "pause_s": pause_s,
                    "items": [x["audio"] for x in buf],
                },
                "extra": {**(first.get("extra") or {}), "joined_count": len(buf)},
            })
        buf = []
        buf_dur = 0.0
        buf_key = None
        last_row = None

    for item in items:
        dur = item.get("duration_s")
        key = group_key_of(item = item)
        row_idx = item["audio"].get("row")
        if dur is None or key[0] == "__singleton__" or dur >= target_min_s:
            flush()
            merged.append(item)
            continue
        if not buf:
            buf = [item]
            buf_dur = dur
            buf_key = key
            last_row = row_idx
            continue
        adjacent = (
            key == buf_key
            and (row_idx is None or last_row is None or 0 < row_idx - last_row <= max_row_gap)
        )
        next_dur = buf_dur + pause_s + dur
        if adjacent and next_dur <= min(target_max_s, max_duration_s):
            buf.append(item)
            buf_dur = next_dur
            last_row = row_idx
            if buf_dur >= target_min_s:
                flush()
        else:
            flush()
            buf = [item]
            buf_dur = dur
            buf_key = key
            last_row = row_idx
    flush()
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description = "拼接相邻的同说话人短语音片段")
    parser.add_argument("--out-dir", required = True, type = Path)
    parser.add_argument("--target-min-s", type = float, default = 10.0)
    parser.add_argument("--target-max-s", type = float, default = 22.0)
    parser.add_argument("--max-duration-s", type = float, default = 28.0)
    parser.add_argument("--pause-s", type = float, default = 0.18)
    parser.add_argument("--max-row-gap", type = int, default = 3)
    args = parser.parse_args()

    selected_path = args.out_dir / "selected.jsonl"
    backup_path = args.out_dir / "selected_unjoined.jsonl"
    source_path = backup_path if backup_path.exists() else selected_path
    with open(file = source_path, mode = "r", encoding = "utf-8") as handle:
        items = [json.loads(s = line) for line in handle if line.strip()]

    fill_durations(items = items)
    merged = coalesce_items(
        items = items,
        target_min_s = args.target_min_s,
        target_max_s = args.target_max_s,
        max_duration_s = args.max_duration_s,
        pause_s = args.pause_s,
        max_row_gap = args.max_row_gap,
    )
    if not backup_path.exists():
        selected_path.replace(backup_path)
    tmp = selected_path.with_suffix(".jsonl.tmp")
    with open(file = tmp, mode = "w", encoding = "utf-8") as handle:
        for row in merged:
            handle.write(json.dumps(obj = row, ensure_ascii = False) + "\n")
    tmp.replace(selected_path)

    joined_items = sum(1 for row in merged if row["audio"]["kind"] == "joined")
    total_hours = sum(float(row.get("duration_s") or 0.0) for row in merged) / 3600
    print(json.dumps(
        obj = {
            "before": len(items),
            "after": len(merged),
            "joined_entries": joined_items,
            "hours": round(total_hours, 2),
        },
        ensure_ascii = False,
    ))


if __name__ == "__main__":
    main()
