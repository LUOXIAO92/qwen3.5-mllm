"""各真人语音数据集的读取方式。

每个函数逐条产出候选条目（字典），字段：

- uid：数据集内的编号
- lang：目标语言代码（pipeline.text.langs.LANGS 中的写法）
- transcript：数据集提供的转写
- source、source_license、source_ref：来源数据集、许可、定位信息
- speaker：说话人编号（没有时为空字符串）
- duration_s：时长（秒，数据集给出时）
- audio：音频位置，{"kind": "tar", "path", "member"}、{"kind": "file", "path"}、{"kind": "parquet", "path", "row"}
  或 {"kind": "segment", "path", "start", "end"}（长录音中的一段，单位秒）
- extra：数据集自带的其他信息（质量分、子来源等），原样写入任务
"""

import csv
import json
import re
import tarfile
from pathlib import Path

# Emilia 的语言代码与本项目相同（小写），这里列出本项目会用到的六种
EMILIA_LANGS = {"zh", "en", "ja", "ko", "de", "fr"}
EMILIA_LICENSES = {"Emilia": "CC-BY-NC-4.0", "Emilia-YODAS": "CC-BY-4.0"}


def emilia_tar(paths: list, lang: str):
    """Hugging Face 上 amphion/Emilia-Dataset 的 tar 分片：每条一个 .json（含 text、duration、speaker、dnsmos）和一个 .mp3。"""
    for path in map(Path, paths):
        subset = path.parent.parent.name
        with tarfile.open(name = path) as tar:
            members = {member.name: member for member in tar if member.isfile()}
            for name in sorted(members):
                if not name.endswith(".json"):
                    continue
                stem = name[: -len(".json")]
                audio_name = next((stem + ext for ext in (".mp3", ".wav", ".flac") if stem + ext in members), None)
                if audio_name is None:
                    continue
                meta = json.load(tar.extractfile(member = members[name]))
                yield {
                    "uid": meta.get("_id") or stem,
                    "lang": lang,
                    "transcript": meta.get("text", ""),
                    "source": subset,
                    "source_license": EMILIA_LICENSES.get(subset, "CC-BY-NC-4.0"),
                    "source_ref": f"{path.name}:{audio_name}",
                    "speaker": meta.get("speaker", ""),
                    "duration_s": meta.get("duration"),
                    "audio": {"kind": "tar", "path": str(path.resolve()), "member": audio_name},
                    "extra": {"dnsmos": meta.get("dnsmos"), "emilia_language": meta.get("language")},
                }


def makesense_emilia(root: str, lang: str, audio_roots: tuple = ()):
    """MakeSense 项目整理的 Emilia 子集：metadata/、transcription/、audio/ 按大写语言代码分目录，转写由 Qwen3-ASR 重新生成。

    一部分音频可能放在另一个同样结构的目录里（MakeSense 先下载的一批），audio_roots 给出这些目录，按顺序查找。
    """
    root = Path(root)
    code = lang.upper()
    search = [root / "audio" / code] + [Path(extra) / "audio" / code for extra in audio_roots]
    texts = {}
    for path in sorted((root / "transcription" / code).glob(pattern = "*.jsonl")):
        with open(file = path, mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                row = json.loads(s = line)
                texts[row["uid"]] = row["text"]
    for path in sorted((root / "metadata" / code).glob(pattern = "*.jsonl")):
        with open(file = path, mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                meta = json.loads(s = line)
                if meta["uid"] not in texts:
                    continue
                audio_path = next((folder / meta["file_name"] for folder in search if (folder / meta["file_name"]).exists()), None)
                if audio_path is None:
                    continue
                subset = meta.get("subset", "Emilia").split("/")[0]
                yield {
                    "uid": meta["uid"],
                    "lang": lang,
                    "transcript": texts[meta["uid"]],
                    "source": f"{subset} (MakeSense Qwen3-ASR)",
                    "source_license": EMILIA_LICENSES.get(subset, "CC-BY-NC-4.0"),
                    "source_ref": meta["file_name"],
                    "speaker": "",
                    "duration_s": meta.get("duration"),
                    "audio": {"kind": "file", "path": str(audio_path.resolve())},
                    "extra": {"dnsmos": meta.get("quality")},
                }


def worldspeech(paths: list, lang: str, max_cer: float = 1.0):
    """disco-eth/WorldSpeech 的 parquet 文件：human_transcript 是对齐到片段上的官方记录，asr_transcript 与 cer 由数据集提供。

    max_cer 先按数据集自带的 cer（官方记录与其 ASR 结果的差异）粗筛，减少后续要核对的条数。
    """
    import pyarrow.parquet as pq

    columns = ["human_transcript", "cer", "duration", "source", "source_url", "segment_id", "session_date"]
    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = columns)
        for row_index, row in enumerate(table.to_pylist()):
            if row["cer"] is not None and row["cer"] > max_cer:
                continue
            yield {
                "uid": row["segment_id"],
                "lang": lang,
                "transcript": row["human_transcript"] or "",
                "source": f"WorldSpeech/{row['source']}",
                "source_license": "CC-BY-NC-4.0",
                "source_ref": row["source_url"],
                "speaker": "",
                "duration_s": row["duration"],
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {"worldspeech_cer": row["cer"], "session_date": row["session_date"]},
            }


def _read_tsv(path: Path) -> list:
    """读取 Common Voice 等的制表符分隔文件（不按引号解析，句子里的引号原样保留）。"""
    csv.field_size_limit(1 << 24)
    with open(file = path, mode = "r", encoding = "utf-8", newline = "") as handle:
        return list(csv.DictReader(handle, delimiter = "\t", quoting = csv.QUOTE_NONE))


def _common_voice_row(row: dict, lang: str, source: str, audio: dict, duration) -> dict:
    return {
        "uid": Path(row["path"]).stem,
        "lang": lang,
        "transcript": row["sentence"],
        "source": source,
        "source_license": "CC0-1.0",
        "source_ref": row["path"],
        "speaker": row.get("client_id", ""),
        "duration_s": duration,
        "audio": audio,
        "extra": {
            "cv_locale": row.get("locale"),
            "cv_up_votes": int(row["up_votes"]) if row.get("up_votes") else None,
            "cv_down_votes": int(row["down_votes"]) if row.get("down_votes") else None,
        },
    }


def common_voice(paths: list, lang: str):
    """Common Voice 的已验证录音（至少两人投票确认朗读与句子一致）。paths 中每一项可以是：

    - Mozilla Data Collective 下载、只保留已验证录音的语言目录：validated.tsv、clip_durations.tsv、clips/*.mp3
    - Hugging Face 镜像 fsicoli/common_voice_22_0 的音频 tar：<根>/audio/<语言>/<划分>/<语言>_<划分>_<n>.tar，
      句子在 <根>/transcript/<语言>/<划分>.tsv；镜像没有给时长
    台湾普通话（zh-TW）的录音同样归入 zh，清单阶段转成简体。
    """
    for path in map(Path, paths):
        if path.is_dir():
            durations = {}
            if (path / "clip_durations.tsv").exists():
                for row in _read_tsv(path = path / "clip_durations.tsv"):
                    durations[row["clip"]] = int(row["duration[ms]"]) / 1000
            for row in _read_tsv(path = path / "validated.tsv"):
                clip = path / "clips" / row["path"]
                if clip.exists():
                    yield _common_voice_row(
                        row = row,
                        lang = lang,
                        source = "Common Voice 27.0",
                        audio = {"kind": "file", "path": str(clip.resolve())},
                        duration = durations.get(row["path"]),
                    )
            continue
        split, locale, root = path.parent.name, path.parent.parent.name, path.parents[3]
        rows = {row["path"]: row for row in _read_tsv(path = root / "transcript" / locale / f"{split}.tsv")}
        with tarfile.open(name = path) as tar:
            members = [member.name for member in tar if member.isfile() and member.name.endswith(".mp3")]
        for member in members:
            row = rows.get(Path(member).name)
            if row is not None:
                yield _common_voice_row(
                    row = row,
                    lang = lang,
                    source = "Common Voice 22.0",
                    audio = {"kind": "tar", "path": str(path.resolve()), "member": member},
                    duration = None,
                )


def gigaspeech2(paths: list, lang: str):
    """speechcolab/gigaspeech2 的训练分片 data/<语言>/train/<n>.tar.gz，转写取 data/<语言>/train_refined.tsv。

    转写是模型迭代生成的伪标注（小写、无标点），用重新识别模式。tsv 的编号 a-b-c 对应分片 a.tar.gz 中的 a/b/a-b-c.wav，
    不在 train_refined.tsv 里的片段（精选时被去掉）不用。
    """
    paths = [Path(path) for path in paths]
    wanted = {path.name[: -len(".tar.gz")]: path for path in paths}
    tsv = paths[0].parent.parent / "train_refined.tsv"
    with open(file = tsv, mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            uid, _, text = line.rstrip("\n").partition("\t")
            parts = uid.split("-")
            if len(parts) != 3 or parts[0] not in wanted:
                continue
            path = wanted[parts[0]]
            yield {
                "uid": uid,
                "lang": lang,
                "transcript": text,
                "source": "GigaSpeech 2",
                "source_license": "Apache-2.0 (non-commercial research terms)",
                "source_ref": f"{path.name}:{parts[0]}/{parts[1]}/{uid}.wav",
                "speaker": "",
                "duration_s": None,
                "audio": {"kind": "tar", "path": str(path.resolve()), "member": f"{parts[0]}/{parts[1]}/{uid}.wav"},
                "extra": {},
            }


def parsvoice(paths: list, lang: str):
    """MohammadJRanjbar/ParsVoice 的 data/*.parquet（segment_id、audio、transcript、speaker_id）。

    同名的 metadata/*.parquet 存在时读出时长和质量信息，跳过 is_clean 为假的片段。转写是伪标注、没有标点，用重新识别模式。
    """
    import pyarrow.parquet as pq

    for path in map(Path, paths):
        meta = {}
        meta_path = path.parent.parent / "metadata" / path.name
        if meta_path.exists():
            columns = ["segment_id", "duration_sec", "is_clean", "snr_db", "audio_quality_score", "has_background_music"]
            for row in pq.read_table(source = meta_path, columns = columns).to_pylist():
                meta[row["segment_id"]] = row
        table = pq.read_table(source = path, columns = ["segment_id", "transcript", "speaker_id"])
        for row_index, row in enumerate(table.to_pylist()):
            info = meta.get(row["segment_id"], {})
            if info and not info.get("is_clean", True):
                continue
            yield {
                "uid": row["segment_id"],
                "lang": lang,
                "transcript": row["transcript"] or "",
                "source": "ParsVoice",
                "source_license": "CC-BY-NC-4.0",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": row["speaker_id"] or "",
                "duration_s": info.get("duration_sec"),
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {
                    "snr_db": info.get("snr_db"),
                    "audio_quality_score": info.get("audio_quality_score"),
                    "has_background_music": info.get("has_background_music"),
                },
            }


def phoaudiobook(paths: list, lang: str):
    """thivux/phoaudiobook 的 data/*.parquet（audio、text、speaker）：越南语有声书，转写带标点但句首不大写。"""
    import pyarrow.parquet as pq

    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = ["text", "speaker"])
        for row_index, row in enumerate(table.to_pylist()):
            yield {
                "uid": f"{path.stem}-{row_index:05d}",
                "lang": lang,
                "transcript": row["text"] or "",
                "source": "PhoAudiobook",
                "source_license": "unspecified (no redistribution)",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": row["speaker"] or "",
                "duration_s": None,
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {},
            }


def wenetspeech4tts(paths: list, lang: str):
    """Wenetspeech4TTS/WenetSpeech4TTS 的 Premium 分片（.tar.gz，wavs/ 与 txts/ 一一对应；txt 第一行为「编号\t带标点的文本」）。

    需要先读完一遍压缩包取出全部 txt；DNSMOS 分数（DNSMOS_P808Scores/Premium_DNSMOS.lst）存在时一并记录。
    """
    paths = [Path(path) for path in paths]
    dnsmos = {}
    scores = paths[0].parent.parent / "DNSMOS_P808Scores" / "Premium_DNSMOS.lst"
    if scores.exists():
        with open(file = scores, mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                key, _, value = line.strip().partition("\t")
                dnsmos[key] = float(value) if value else None
    for path in paths:
        texts, wavs = {}, {}
        with tarfile.open(name = path, mode = "r|gz") as tar:
            for member in tar:
                stem = Path(member.name).stem
                if member.name.endswith(".txt"):
                    first = tar.extractfile(member = member).read().decode(encoding = "utf-8").split("\n", 1)[0]
                    texts[stem] = first.partition("\t")[2]
                elif member.name.endswith(".wav"):
                    wavs[stem] = member.name
        for stem in sorted(set(texts) & set(wavs)):
            yield {
                "uid": stem,
                "lang": lang,
                "transcript": texts[stem],
                "source": "WenetSpeech4TTS Premium",
                "source_license": "CC-BY-4.0",
                "source_ref": f"{path.name}:{wavs[stem]}",
                "speaker": stem.rsplit("_", 1)[0],
                "duration_s": None,
                "audio": {"kind": "tar", "path": str(path.resolve()), "member": wavs[stem]},
                "extra": {"dnsmos": dnsmos.get(stem)},
            }


# MAGICDATA 转写里的非语音标记：[FIL] 填充音（嗯、啊），[SPK] 说话人发出的杂音
_MAGICDATA_MARK = re.compile(pattern = r"\s*\[(?:FIL|SPK)\]\s*")


def _magicdata_gap(match) -> str:
    """去掉标记后，两侧都是拉丁字母或数字时留一个空格（英文词之间），否则直接相连（汉字之间不加空格）。"""
    text = match.string
    before = text[match.start() - 1] if match.start() > 0 else ""
    after = text[match.end()] if match.end() < len(text) else ""
    return " " if before.isascii() and before.isalnum() and after.isascii() and after.isalnum() else ""


def magicdata(paths: list, lang: str):
    """MAGICDATA Mandarin Chinese Read Speech（OpenSLR 68）的训练集 train_set.tar.gz（内含 train/<说话人>/<编号>.wav）。

    转写取 TRANS.txt（制表符分隔：UtteranceID、SpeakerID、Transcription，第一行是表头），可以放在 paths 中，
    否则在压缩包同级的 train/TRANS.txt 查找（它在压缩包末尾，要先单独解出）。转写由人工完成，没有标点，
    数字写成汉字；[FIL]、[SPK] 两种非语音标记从文本中去掉，去掉后为空的条目跳过。TRANS.txt 中有、压缩包里
    没有音频的条目在转出音频时记为失败。
    """
    paths = [Path(path) for path in paths]
    archives = [path for path in paths if path.name.endswith(".tar.gz")]
    trans = next((path for path in paths if path.name == "TRANS.txt"), None)
    if trans is None:
        trans = archives[0].parent / "train" / "TRANS.txt"
    archive = archives[0].resolve()
    with open(file = trans, mode = "r", encoding = "utf-8") as handle:
        next(handle)
        for line in handle:
            utterance, speaker, text = line.rstrip("\n").split("\t")
            text = _MAGICDATA_MARK.sub(_magicdata_gap, text).strip()
            if not text:
                continue
            member = f"train/{speaker}/{utterance}"
            yield {
                "uid": Path(utterance).stem,
                "lang": lang,
                "transcript": text,
                "source": "MAGICDATA Mandarin Chinese Read Speech",
                "source_license": "CC-BY-NC-ND-4.0",
                "source_ref": f"{archive.name}:{member}",
                "speaker": speaker,
                "duration_s": None,
                "audio": {"kind": "tar", "path": str(archive), "member": member},
                "extra": {},
            }


# ReazonSpeech 的电视字幕里，［拍手］（笑）之类说明声音的注记不是说出的话
_REAZON_NOTE = re.compile(pattern = r"[［\[（(【♪]")


def reazonspeech(paths: list, lang: str):
    """reazon-research/reazonspeech（v2）的音频 tar（<前缀>.tar，内含 <前缀>/<编号>.flac），转写取同级 tsv/all.tsv。

    转写来自电视字幕对齐，带「。」「、」；含声音注记（括号、♪）的字幕跳过。
    """
    paths = [Path(path) for path in paths]
    wanted = {path.stem: path for path in paths}
    tsv = paths[0].parent.parent / "tsv" / "all.tsv"
    with open(file = tsv, mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            member, _, text = line.rstrip("\n").partition("\t")
            prefix = member.split("/", 1)[0]
            if prefix not in wanted or _REAZON_NOTE.search(text):
                continue
            yield {
                "uid": Path(member).stem,
                "lang": lang,
                "transcript": text,
                "source": "ReazonSpeech v2",
                "source_license": "CDLA-Sharing-1.0 (Japanese Copyright Act Art. 30-4)",
                "source_ref": member,
                "speaker": "",
                "duration_s": None,
                "audio": {"kind": "tar", "path": str(wanted[prefix].resolve()), "member": member},
                "extra": {},
            }


_ARABIC_MARK_SPACE = re.compile(pattern = r"\s+([،؛؟.!:,])")


def mgb2(paths: list, lang: str, max_wmer: float = 100.0):
    """QCRI/mgb2 训练集：wav/<编号>.wav 是整期节目，xml/utf8/<编号>.xml 给出人工转写对齐后的片段。

    每个片段带 WMER（人工转写与轻监督解码结果的词错误率，%），先按 max_wmer 粗筛。转写中的标点是独立的词，
    拼回时贴到前一个词后面。
    """
    from xml.etree import ElementTree

    for path in map(Path, paths):
        xml = path.parent.parent / "xml" / "utf8" / f"{path.stem}.xml"
        if not xml.exists():
            continue
        root = ElementTree.parse(source = xml).getroot()
        for segment in root.iter(tag = "segment"):
            wmer = float(segment.get("WMER", "100"))
            if wmer > max_wmer:
                continue
            words = [element.text or "" for element in segment.iter(tag = "element")]
            text = _ARABIC_MARK_SPACE.sub(repl = r"\1", string = " ".join(word for word in words if word))
            start, end = float(segment.get("starttime")), float(segment.get("endtime"))
            yield {
                "uid": segment.get("id"),
                "lang": lang,
                "transcript": text,
                "source": "MGB-2",
                "source_license": "research only",
                "source_ref": f"{path.name}:{start:.2f}-{end:.2f}",
                "speaker": segment.get("who", ""),
                "duration_s": round(end - start, 3),
                "audio": {"kind": "segment", "path": str(path.resolve()), "start": start, "end": end},
                "extra": {"mgb2_wmer": wmer, "mgb2_pmer": float(segment.get("PMER", "nan")), "mgb2_awd": float(segment.get("AWD", "nan"))},
            }


def _librispeech_ids(subset_dir: Path) -> set:
    """LibriSpeech 子集目录（<说话人>/<章节>/<说话人>-<章节>.trans.txt）里所有语句编号。"""
    ids = set()
    for trans in subset_dir.glob(pattern = "*/*/*.trans.txt"):
        with open(file = trans, mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                if line.strip():
                    ids.add(line.split(maxsplit = 1)[0])
    return ids


def _librispeech_pc_rows(subset_dir: Path) -> list:
    """读取 <LibriSpeech 根>/pc/<子集>.json（LibriSpeech-PC 的 manifest，每行一个 json）。"""
    manifest = subset_dir.parent.parent / "pc" / f"{subset_dir.name}.json"
    with open(file = manifest, mode = "r", encoding = "utf-8") as handle:
        return [json.loads(s = line) for line in handle if line.strip()]


def librispeech_coverage(paths: list) -> dict:
    """各子集中：LibriSpeech 原有的语句数、有 LibriSpeech-PC 转写的语句数、没有 PC 转写（会被跳过）的语句数。"""
    result = {}
    for path in map(Path, paths):
        original = _librispeech_ids(subset_dir = path)
        covered = {Path(row["audio_filepath"]).stem for row in _librispeech_pc_rows(subset_dir = path)}
        result[path.name] = {"original": len(original), "with_pc": len(original & covered), "without_pc": len(original - covered)}
    return result


def librispeech(paths: list, lang: str):
    """LibriSpeech 训练集（OpenSLR SLR12，CC BY 4.0）配 LibriSpeech-PC（SLR145，CC BY 4.0）的带大小写、标点的转写。

    paths 中每一项是一个解压后的子集目录 <根>/LibriSpeech/train-clean-100（或 train-clean-360、train-other-500）；
    LibriSpeech-PC 的 manifests 解压到 <根>/pc/<子集>.json。按语句编号（audio_filepath 的文件名）把 PC 的 text
    （NVIDIA 说明为「可直接用于 ASR 训练」的版本，无引号、分号等符号）对上音频，text_raw 记在 extra 中。
    PC 没有收录的语句（约 9%）和找不到音频的语句跳过，数量见 librispeech_coverage。转写来自有声书原文，按人工转写处理。
    """
    for path in map(Path, paths):
        for row in _librispeech_pc_rows(subset_dir = path):
            relative = Path(row["audio_filepath"])
            audio = path.parent / relative
            if not audio.exists():
                continue
            speaker = relative.stem.split("-")[0]
            yield {
                "uid": relative.stem,
                "lang": lang,
                "transcript": row["text"],
                "source": f"LibriSpeech + LibriSpeech-PC ({path.name})",
                "source_license": "CC-BY-4.0",
                "source_ref": row["audio_filepath"],
                "speaker": speaker,
                "duration_s": row.get("duration"),
                "audio": {"kind": "file", "path": str(audio.resolve())},
                "extra": {"text_raw": row.get("text_raw")},
            }


def vimd(paths: list, lang: str):
    """nguyendv02/ViMD_Dataset 的 data/train-*.parquet：越南 63 省地方口音人工转写语音。"""
    import pyarrow.parquet as pq

    columns = ["filename", "text", "speakerID", "province_name", "region"]
    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = columns)
        for row_index, row in enumerate(table.to_pylist()):
            uid = row.get("filename") or f"{path.stem}-{row_index:05d}"
            yield {
                "uid": f"{path.stem}-{Path(str(uid)).stem}-{row_index:05d}",
                "lang": lang,
                "transcript": row.get("text") or "",
                "source": "ViMD",
                "source_license": "CC-BY-NC-SA-4.0",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": str(row.get("speakerID") or ""),
                "duration_s": None,
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {"province": row.get("province_name"), "region": row.get("region")},
            }


def viet_bud500(paths: list, lang: str):
    """linhtran92/viet_bud500 的 data/train-*.parquet：越南语北中南口音人工转写语音（Apache-2.0）。"""
    import pyarrow.parquet as pq

    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = ["transcription"])
        for row_index, row in enumerate(table.to_pylist()):
            yield {
                "uid": f"{path.stem}-{row_index:05d}",
                "lang": lang,
                "transcript": row.get("transcription") or "",
                "source": "Viet_Bud500",
                "source_license": "Apache-2.0",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": "",
                "duration_s": None,
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {},
            }


def vietmed(paths: list, lang: str):
    """leduckhai/VietMed 的 data/train-*.parquet：越南语医疗口语人工转写数据。"""
    import pyarrow.parquet as pq

    columns = ["text", "duration", "utterance_id", "speaker_name", "accent"]
    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = columns)
        for row_index, row in enumerate(table.to_pylist()):
            dur = float(row["duration"]) if row.get("duration") is not None else None
            uid = row.get("utterance_id") or f"{path.stem}-{row_index:05d}"
            yield {
                "uid": str(uid),
                "lang": lang,
                "transcript": row.get("text") or "",
                "source": "VietMed",
                "source_license": "CC-BY-NC-4.0",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": str(row.get("speaker_name") or ""),
                "duration_s": dur,
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {"accent": row.get("accent")},
            }


def vivos(paths: list, lang: str):
    """AILAB-VNUHCM/vivos 的 vivos.tar.gz（内含 vivos/train/prompts.txt 与 vivos/train/waves/<说话人>/<编号>.wav）。"""
    for path in map(Path, paths):
        prompts = {}
        wav_members = {}
        with tarfile.open(name = path, mode = "r:gz") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                if member.name.endswith("train/prompts.txt"):
                    content = tar.extractfile(member = member).read().decode(encoding = "utf-8")
                    for line in content.splitlines():
                        utt_id, _, text = line.strip().partition(" ")
                        if utt_id and text:
                            prompts[utt_id] = text
                elif "/train/waves/" in member.name and member.name.endswith(".wav"):
                    wav_members[Path(member.name).stem] = member.name
        for utt_id in sorted(set(prompts) & set(wav_members)):
            spk = utt_id.split("_", 1)[0]
            yield {
                "uid": utt_id,
                "lang": lang,
                "transcript": prompts[utt_id],
                "source": "VIVOS",
                "source_license": "CC-BY-NC-SA-4.0",
                "source_ref": f"{path.name}:{wav_members[utt_id]}",
                "speaker": spk,
                "duration_s": None,
                "audio": {"kind": "tar", "path": str(path.resolve()), "member": wav_members[utt_id]},
                "extra": {},
            }


def neyshekar(paths: list, lang: str):
    """shekar-ai/Neyshekar 的 data/train-*.parquet：CC0 波斯语众包人工朗读数据集。"""
    import pyarrow.parquet as pq

    columns = ["id", "text", "duration", "speaker_id"]
    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = columns)
        for row_index, row in enumerate(table.to_pylist()):
            dur = float(row["duration"]) if row.get("duration") is not None else None
            yield {
                "uid": str(row.get("id") or f"{path.stem}-{row_index:05d}"),
                "lang": lang,
                "transcript": row.get("text") or "",
                "source": "Neyshekar",
                "source_license": "CC0-1.0",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": str(row.get("speaker_id") or ""),
                "duration_s": dur,
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {},
            }


def manatts_fa(paths: list, lang: str):
    """mmahdi-sz/mana-tts-v2-persian 的 audio/audio_part_*.tar，转写取上级目录 train_manatts_v2.jsonl（保留 ZWNJ）。"""
    paths = [Path(path) for path in paths]
    jsonl_path = paths[0].parent.parent / "train_manatts_v2.jsonl"
    meta_by_name = {}
    with open(file = jsonl_path, mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(s = line)
                meta_by_name[Path(row["audio_filepath"]).name] = row
    for path in paths:
        with tarfile.open(name = path, mode = "r") as tar:
            members = [m.name for m in tar if m.isfile() and m.name.endswith((".flac", ".wav"))]
        for member in sorted(members):
            meta = meta_by_name.get(Path(member).name)
            if meta is None:
                continue
            yield {
                "uid": str(meta.get("id") or Path(member).stem),
                "lang": lang,
                "transcript": meta.get("text") or "",
                "source": "Mana-TTS v2 Persian",
                "source_license": "public domain / open radio",
                "source_ref": f"{path.name}:{member}",
                "speaker": Path(member).stem.split("-", 1)[0],
                "duration_s": float(meta["duration"]) if meta.get("duration") is not None else None,
                "audio": {"kind": "tar", "path": str(path.resolve()), "member": member},
                "extra": {},
            }


def sada22(paths: list, lang: str):
    """MohamedRashad/SADA22 的 data/train-*.parquet：阿拉伯语多方言与标准语人工转写数据集。"""
    import pyarrow.parquet as pq

    columns = ["text", "cleaned_text", "speaker_dialect"]
    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = columns)
        for row_index, row in enumerate(table.to_pylist()):
            text = row.get("text") or row.get("cleaned_text") or ""
            yield {
                "uid": f"{path.stem}-{row_index:05d}",
                "lang": lang,
                "transcript": text,
                "source": "SADA22",
                "source_license": "SADA22 research license",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": "",
                "duration_s": None,
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {"dialect": row.get("speaker_dialect")},
            }


def voxpopuli(paths: list, lang: str):
    """facebook/voxpopuli 的 <语言>/train-*.parquet：欧洲议会人工速记演讲（CC0），保留 raw_text 标点与大小写。"""
    import pyarrow.parquet as pq

    columns = ["audio_id", "raw_text", "normalized_text", "speaker_id", "is_gold_transcript"]
    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = columns)
        for row_index, row in enumerate(table.to_pylist()):
            text = (row.get("raw_text") or "").strip() or (row.get("normalized_text") or "").strip()
            spk = str(row.get("speaker_id") or "")
            audio_id = str(row.get("audio_id") or f"{path.stem}-{row_index:05d}")
            session = audio_id.rsplit("-", 1)[0] if "-" in audio_id else spk
            yield {
                "uid": f"{path.stem}-{audio_id}-{row_index:05d}",
                "lang": lang,
                "transcript": text,
                "source": "VoxPopuli",
                "source_license": "CC0-1.0",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": spk,
                "duration_s": None,
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {
                    "is_gold_transcript": row.get("is_gold_transcript"),
                    "join_group": f"{session}:{spk}" if spk else "",
                },
            }


def zeroth_korean(paths: list, lang: str):
    """kresnik/zeroth_korean 的 data/train-*.parquet：韩语新闻朗读数据集（CC-BY-4.0）。"""
    import pyarrow.parquet as pq

    columns = ["id", "speaker_id", "chapter_id", "text"]
    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = columns)
        for row_index, row in enumerate(table.to_pylist()):
            spk = str(row.get("speaker_id") or "")
            chap = str(row.get("chapter_id") or "")
            yield {
                "uid": str(row.get("id") or f"{path.stem}-{row_index:05d}"),
                "lang": lang,
                "transcript": row.get("text") or "",
                "source": "Zeroth-Korean",
                "source_license": "CC-BY-4.0",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": spk,
                "duration_s": None,
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {"join_group": f"{spk}:{chap}" if spk else ""},
            }


def porjai_th(paths: list, lang: str):
    """CMKL/Porjai-Thai-voice-dataset-central 的 data/train-*.parquet：泰语中部标准口音人工转写语音（CC-BY-SA-4.0）。"""
    import pyarrow.parquet as pq

    columns = ["sentence"]
    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = columns)
        for row_index, row in enumerate(table.to_pylist()):
            yield {
                "uid": f"{path.stem}-{row_index:06d}",
                "lang": lang,
                "transcript": row.get("sentence") or "",
                "source": "Porjai-Thai-Central",
                "source_license": "CC-BY-SA-4.0",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": "",
                "duration_s": None,
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {},
            }


def fsc_fil(paths: list, lang: str):
    """sapinsapin/filipinospeechcorpus 的 data/train-*.parquet：仅选取词数 >= 4、时长 >= 2.5 秒的菲律宾语完整句。"""
    import pyarrow.parquet as pq

    columns = ["sentence", "duration", "num_words", "speaker_id", "speech_type", "source_file"]
    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = columns)
        for row_index, row in enumerate(table.to_pylist()):
            dur = float(row["duration"]) if row.get("duration") is not None else 0.0
            words = int(row["num_words"]) if row.get("num_words") is not None else len((row.get("sentence") or "").split())
            if dur < 2.5 or words < 4:
                continue
            spk = str(row.get("speaker_id") or "")
            src_file = str(row.get("source_file") or "")
            yield {
                "uid": f"{path.stem}-{row_index:06d}",
                "lang": lang,
                "transcript": row.get("sentence") or "",
                "source": "Filipino Speech Corpus",
                "source_license": "academic research",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": spk,
                "duration_s": dur,
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {
                    "speech_type": row.get("speech_type"),
                    "join_group": f"{spk}:{src_file}" if spk else "",
                },
            }


def tsc_tr(paths: list, lang: str):
    """KaanAydinli/tsc-tr-filtered-94h-clean 的 data/train-*.parquet：土耳其语清洗版人工转写数据集。"""
    import pyarrow.parquet as pq

    columns = ["text", "source"]
    for path in map(Path, paths):
        table = pq.read_table(source = path, columns = columns)
        for row_index, row in enumerate(table.to_pylist()):
            yield {
                "uid": f"{path.stem}-{row_index:06d}",
                "lang": lang,
                "transcript": row.get("text") or "",
                "source": f"TSC-TR-94h ({row.get('source') or 'clean'})",
                "source_license": "CC-BY-4.0",
                "source_ref": f"{path.name}:{row_index}",
                "speaker": "",
                "duration_s": None,
                "audio": {"kind": "parquet", "path": str(path.resolve()), "row": row_index},
                "extra": {},
            }


_YODAS_NONSPEECH = re.compile(
    pattern = r"^\s*(?:music(?:\s+playing)?|applause|laughter|silence|\[[^\]]+\]|\([^\)]+\))[\s.!…]*$",
    flags = re.IGNORECASE,
)


def yodas2(paths: list, lang: str):
    """espnet/yodas2 的 data/<子集>/audio/*.tar.gz（CC-BY-3.0）。

    每个压缩包成员是整段视频音轨 ``./<audio_id>.wav``，同级 ``text/<分片>.json`` 记录各条字幕与起止厘秒；
    这里先排除评测集视频 ID，再把同一视频紧邻的短字幕合并为 10–25 秒（上限 28 秒）连续时间窗，交由 materialize
    对每段视频只解码一次并按 start/end 切出。
    """
    from pipeline.realspeech.join_short import join_transcripts

    blocked: set[str] = set()
    default_work = Path("/home/luoxiao/workspace/qwen3.5-asr-work")
    if default_work.is_dir():
        try:
            from pipeline.realspeech.video75_extract import load_blocked_video_ids

            blocked = load_blocked_video_ids(work_dir = default_work)
        except Exception:
            blocked = set()

    for path in map(Path, paths):
        shard_id = path.name.split(".", 1)[0]
        text_json = path.parent.parent / "text" / f"{shard_id}.json"
        if not text_json.exists():
            continue
        resolved_tar = str(path.resolve())
        entries = json.loads(s = text_json.read_text(encoding = "utf-8"))
        for video in entries:
            audio_id = str(video.get("audio_id") or "").strip()
            if not audio_id:
                continue
            if blocked and (audio_id in blocked or audio_id[1:] in blocked):
                continue
            segs = []
            for seg_id, raw_text in (video.get("text") or {}).items():
                text = (raw_text or "").strip()
                if not text or _REAZON_NOTE.search(string = text) or _YODAS_NONSPEECH.match(string = text):
                    continue
                parts = seg_id.rsplit("-", 3)
                if len(parts) != 4 or not (parts[2].isdigit() and parts[3].isdigit()):
                    continue
                start_s = int(parts[2]) / 100.0
                end_s = int(parts[3]) / 100.0
                if end_s - start_s < 0.6 or end_s - start_s > 28.0:
                    continue
                segs.append((start_s, end_s, text))
            segs.sort(key = lambda x: (x[0], x[1]))

            grouped = []
            for start_s, end_s, text in segs:
                if (
                    grouped
                    and 0.0 <= start_s - grouped[-1][1] <= 1.2
                    and end_s - grouped[-1][0] <= 25.0
                    and (grouped[-1][1] - grouped[-1][0]) < 14.0
                ):
                    g_start, _, g_texts = grouped[-1]
                    grouped[-1] = (g_start, end_s, g_texts + [text])
                else:
                    grouped.append((start_s, end_s, [text]))

            for seg_idx, (start_s, end_s, texts) in enumerate(grouped):
                dur = round(end_s - start_s, 2)
                if not 1.5 <= dur <= 28.0:
                    continue
                yield {
                    "uid": f"{audio_id}-{seg_idx:04d}-{int(round(start_s * 100)):08d}",
                    "lang": lang,
                    "transcript": join_transcripts(texts = texts, lang = lang),
                    "source": "YODAS2",
                    "source_license": "CC-BY-3.0",
                    "source_ref": f"{path.name}:{audio_id}.wav:{start_s:.2f}-{end_s:.2f}",
                    "speaker": audio_id,
                    "duration_s": dur,
                    "audio": {
                        "kind": "tar",
                        "path": resolved_tar,
                        "member": f"{audio_id}.wav",
                        "start": round(start_s, 3),
                        "end": round(end_s, 3),
                    },
                    "extra": {},
                }


def jsut(paths: list, lang: str):
    """JSUT v1.1 解压目录：各子集下的 transcript_utf8.txt（编号:转写）与 wav/<编号>.wav（CC-BY-SA-4.0）。"""
    for root in map(Path, paths):
        for trans in sorted(root.rglob(pattern = "transcript_utf8.txt")):
            wav_dir = trans.parent / "wav"
            subset = trans.parent.name
            with open(file = trans, mode = "r", encoding = "utf-8") as handle:
                for line in handle:
                    utt_id, sep, text = line.strip().partition(":")
                    if not sep or not utt_id or not text:
                        continue
                    wav = wav_dir / f"{utt_id}.wav"
                    if not wav.exists():
                        continue
                    yield {
                        "uid": f"{subset}-{utt_id}",
                        "lang": lang,
                        "transcript": text,
                        "source": f"JSUT v1.1 ({subset})",
                        "source_license": "CC-BY-SA-4.0",
                        "source_ref": f"{subset}/wav/{utt_id}.wav",
                        "speaker": "jsut_female_01",
                        "duration_s": None,
                        "audio": {"kind": "file", "path": str(wav.resolve())},
                        "extra": {"join_group": subset},
                    }


def aishell3(paths: list, lang: str):
    """AISHELL-3 的 train 目录（含 content.txt 与 wav/<说话人>/<编号>.wav，Apache-2.0）：去掉拼音只留汉字。"""
    for train_dir in map(Path, paths):
        content_file = train_dir / "content.txt" if (train_dir / "content.txt").exists() else train_dir / "train" / "content.txt"
        base_dir = content_file.parent
        with open(file = content_file, mode = "r", encoding = "utf-8") as handle:
            for line in handle:
                wav_name, sep, annotated = line.strip().partition("\t")
                if not sep or not wav_name:
                    continue
                tokens = annotated.split()
                hanzi = "".join(tokens[0::2])
                if not hanzi:
                    continue
                spk = wav_name[:7]
                wav_path = base_dir / "wav" / spk / wav_name
                if not wav_path.exists():
                    continue
                yield {
                    "uid": Path(wav_name).stem,
                    "lang": lang,
                    "transcript": hanzi,
                    "source": "AISHELL-3",
                    "source_license": "Apache-2.0",
                    "source_ref": f"train/wav/{spk}/{wav_name}",
                    "speaker": spk,
                    "duration_s": None,
                    "audio": {"kind": "file", "path": str(wav_path.resolve())},
                    "extra": {"join_group": spk},
                }


_RAMC_TURN = re.compile(pattern = r"^\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]\t([^\t]+)\t([^\t]+)\t(.*)$")
_RAMC_NOISE = re.compile(pattern = r"\[\*\]|\[[A-Za-z]+\]")


def magicdata_ramc(paths: list, lang: str):
    """MagicData-RAMC（OpenSLR 123）解压目录：按对话时间轴提取无重叠、无噪声标记的单人轮次，相邻同说话人合并至 10–24 秒。"""
    for root in map(Path, paths):
        txt_files = sorted(root.rglob(pattern = "CTS-CN-F2F-*.txt"))
        wav_by_stem = {w.stem: w for w in root.rglob(pattern = "CTS-CN-F2F-*.wav")}
        for txt_path in txt_files:
            wav_path = wav_by_stem.get(txt_path.stem)
            if wav_path is None:
                continue
            raw_turns = []
            with open(file = txt_path, mode = "r", encoding = "utf-8") as handle:
                for line in handle:
                    m = _RAMC_TURN.match(line.rstrip("\n"))
                    if not m:
                        continue
                    start, end = float(m.group(1)), float(m.group(2))
                    spk, text = m.group(3).strip(), m.group(5).strip()
                    raw_turns.append((start, end, spk, text))
            # 找出与他人时间轴重叠的轮次并跳过，避免双人同时抢话污染单句目标
            clean_turns = []
            for idx, (s1, e1, spk1, text1) in enumerate(raw_turns):
                if e1 - s1 < 0.8 or _RAMC_NOISE.search(string = text1) or not text1:
                    continue
                overlapped = False
                for jdx in range(max(0, idx - 5), min(len(raw_turns), idx + 6)):
                    if idx == jdx:
                        continue
                    s2, e2, spk2, _ = raw_turns[jdx]
                    if spk2 != spk1 and min(e1, e2) - max(s1, s2) > 0.15:
                        overlapped = True
                        break
                if not overlapped:
                    clean_turns.append((s1, e1, spk1, text1))

            # 同说话人且间隔 <= 0.8s 的相邻短句合并成一个连续时间窗（上限 24s）
            grouped = []
            for start, end, spk, text in clean_turns:
                if (
                    grouped
                    and grouped[-1][2] == spk
                    and 0.0 <= start - grouped[-1][1] <= 0.8
                    and end - grouped[-1][0] <= 24.0
                    and (grouped[-1][1] - grouped[-1][0]) < 12.0
                ):
                    prev_s, _, _, prev_texts = grouped[-1]
                    grouped[-1] = (prev_s, end, spk, prev_texts + [text])
                else:
                    grouped.append((start, end, spk, [text]))

            resolved_wav = str(wav_path.resolve())
            for seg_idx, (start, end, spk, texts) in enumerate(grouped):
                dur = round(end - start, 3)
                if not 1.2 <= dur <= 28.0:
                    continue
                yield {
                    "uid": f"{txt_path.stem}-{seg_idx:04d}",
                    "lang": lang,
                    "transcript": "，".join(t.strip("，。？！,.?!") for t in texts if t.strip()),
                    "source": "MagicData-RAMC",
                    "source_license": "CC-BY-NC-ND-4.0",
                    "source_ref": f"{wav_path.name}:{start:.2f}-{end:.2f}",
                    "speaker": spk,
                    "duration_s": dur,
                    "audio": {"kind": "segment", "path": resolved_wav, "start": start, "end": end},
                    "extra": {},
                }


_MS_INDONESIAN_LEX = re.compile(
    pattern = (
        r"\b(karena|tidak\s+bisa|enggak|nggak|banget|gimana|kayak|udah|sama\s+sekali|"
        r"pemerintah\s+indonesia|jakarta|rupiah|bapak\s+presiden|ibu\s+kota\s+nusantara|"
        r"kementerian\s+keuangan\s+republik|kabupaten|provinsi|kelurahan|kecamatan|"
        r"rumah\s+sakit|sepeda\s+motor|kantor\s+polisi)\b"
    ),
    flags = re.IGNORECASE,
)


def malaya_stt(paths: list, lang: str):
    """mesolitica/malaya-speech-malay-stt 的 data/train-*.parquet：马来西亚本土马来语语音（音频列 filename，文本列 Y）。"""
    import pyarrow.parquet as pq

    for path in map(Path, paths):
        resolved = str(path.resolve())
        pf = pq.ParquetFile(source = path)
        offset = 0
        for batch in pf.iter_batches(batch_size = 4096, columns = ["Y"]):
            texts = batch.column(0).to_pylist()
            for local_idx, raw_text in enumerate(texts):
                row_index = offset + local_idx
                text = (raw_text or "").strip()
                if len(text) < 36 or len(text.split()) < 6:
                    continue
                if _MS_INDONESIAN_LEX.search(string = text):
                    continue
                yield {
                    "uid": f"{path.stem[:18]}-{row_index:06d}",
                    "lang": lang,
                    "transcript": text,
                    "source": "Malaya-Speech-Malay-STT",
                    "source_license": "MIT (Malaya-Speech)",
                    "source_ref": f"{path.name}:{row_index}",
                    "speaker": "",
                    "duration_s": None,
                    "audio": {
                        "kind": "parquet",
                        "path": resolved,
                        "row": row_index,
                        "column": "filename",
                    },
                    "extra": {},
                }
            offset += len(texts)


SOURCES = {
    "emilia": emilia_tar,
    "makesense_emilia": makesense_emilia,
    "worldspeech": worldspeech,
    "common_voice": common_voice,
    "gigaspeech2": gigaspeech2,
    "parsvoice": parsvoice,
    "phoaudiobook": phoaudiobook,
    "wenetspeech4tts": wenetspeech4tts,
    "reazonspeech": reazonspeech,
    "magicdata": magicdata,
    "mgb2": mgb2,
    "librispeech": librispeech,
    "vimd": vimd,
    "viet_bud500": viet_bud500,
    "vietmed": vietmed,
    "vivos": vivos,
    "neyshekar": neyshekar,
    "manatts_fa": manatts_fa,
    "sada22": sada22,
    "voxpopuli": voxpopuli,
    "zeroth_korean": zeroth_korean,
    "porjai_th": porjai_th,
    "fsc_fil": fsc_fil,
    "tsc_tr": tsc_tr,
    "yodas2": yodas2,
    "jsut": jsut,
    "aishell3": aishell3,
    "magicdata_ramc": magicdata_ramc,
    "malaya_stt": malaya_stt,
}
