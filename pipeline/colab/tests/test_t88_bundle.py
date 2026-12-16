"""任务 #88 纯 CPU 打包、Colab 解包路径重写与完整性核验单元测试：
CUDA_VISIBLE_DEVICES="" python -m unittest pipeline.colab.tests.test_t88_bundle

覆盖：
1. AudioPoolBundleTest：合成含 audio/av/text/image 的混模态 T84 轮次与真实 16 kHz FLAC/WAV，执行 pack -> 删除源目录 ->
   unpack 到新目录 -> 校验零旧路径残留与 100% 文件存在 -> 调用 prepare_t88.prepare_prompts(..., add_5a_nothink = True)
   并逐条解码验证音频；
2. CptPoolAndShardFixTest：合成多语种 v2b 清单（含 holdout、nonspeech、空转写、T84/T82/T86/T81/makesense_ts 排除样本、
   散装文件与迷你分片 + offset_s 虚拟切分），测试均衡抽样、排除过滤、pack -> 删源 -> unpack -> prepare_t88._load_cpt_audio_rows
   零配置直读与分片读取修复；
3. EvalBundlesAndVerifyLocalTest：合成 makesense_ts/speech_ifeval/mmau/ifeval（含本机路径的 done.json 与 meta.audio_source）
   及 18 语种 FLEURS 测试集，测试 pack -> 删源 -> unpack -> mm_prepare.read_items 与 run_eval.read_manifest 读取，以及
   verify-local 全链路试跑；
4. ChecksumSyncModelAndRunT88Test：测试 checksums.json 校验通过与篡改报错、--sync-model-dir 同步 #87 音频锚点代码且不污染
   processor_config.json、tar 路径穿越防护、以及 run_t88 --prep-root / --eval-plan-out 透传；
5. SetupT88ScriptTest：验证 pipeline/colab/setup_t88.sh 存在、具备可执行权限、通过 bash -n 语法检查、缺失 DRIVE_DIR
   立即报错退出、在 CPU 节点跳过 GPU 专用 packing wheels，且不引用 DATASET / noise-v2.tar / replay-noloop。
"""

from __future__ import annotations

import contextlib
import gzip
import io
import json
import os
import shutil
import stat
import subprocess
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from pipeline.colab import t88_bundle
from pipeline.eval import mm_media, mm_prepare, run_eval
from pipeline.opd import run_t88, selfplay
from pipeline.opd.selfplay import prepare_t88
from pipeline.opd.store import read_jsonl, write_jsonl
from pipeline.train.data import SAMPLING_RATE, load_audio
from pipeline.train.tests.test_offload import MODEL_DIR


def _sine_wave(seconds: float = 1.5, freq: float = 320.0) -> np.ndarray:
    samples = int(round(number = seconds * SAMPLING_RATE))
    t = np.arange(samples, dtype = np.float32) / float(SAMPLING_RATE)
    return (0.15 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _write_flac(path: Path, seconds: float = 1.5, freq: float = 320.0) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    mm_media.write_waveform(
        wave = _sine_wave(seconds = seconds, freq = freq),
        sample_rate = SAMPLING_RATE,
        out_path = path,
    )
    return path


def _write_wav(path: Path, seconds: float = 1.5, freq: float = 260.0) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    pcm = (_sine_wave(seconds = seconds, freq = freq) * 32767.0).astype(np.int16)
    with wave.open(f = str(path), mode = "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLING_RATE)
        wf.writeframes(pcm.tobytes())
    return path


def _build_mini_v2b_shard(shard_dir: Path, files: list[tuple[str, Path]]) -> None:
    """用真实音频文件构造与 v2b-e0 格式一致的迷你 tar 分片、index.json 与 index.tsv.gz。"""
    shard_dir.mkdir(parents = True, exist_ok = True)
    tar_name = "pool-00000.tar"
    tar_path = shard_dir / tar_name
    entries: list[tuple[str, int, int, int]] = []

    with tarfile.open(name = tar_path, mode = "w") as archive:
        for idx, (virtual_key, src_file) in enumerate(files):
            raw = src_file.read_bytes()
            info = tarfile.TarInfo(name = f"member_{idx:03d}{src_file.suffix}")
            info.size = len(raw)
            info.mode = 0o644
            info.mtime = 1700000000
            archive.addfile(tarinfo = info, fileobj = io.BytesIO(initial_bytes = raw))

    with tarfile.open(name = tar_path, mode = "r") as archive:
        members = archive.getmembers()
        for (virtual_key, _), member in zip(files, members):
            entries.append((virtual_key, 0, int(member.offset_data), int(member.size)))

    (shard_dir / "index.json").write_text(
        data = json.dumps(
            obj = {
                "shards": [
                    {
                        "name": tar_name,
                        "kind": "pool",
                        "files": len(entries),
                        "bytes": tar_path.stat().st_size,
                    },
                ],
            },
            ensure_ascii = False,
            indent = 2,
        ),
        encoding = "utf-8",
    )
    with gzip.open(filename = shard_dir / "index.tsv.gz", mode = "wt", encoding = "utf-8") as handle:
        for key, shard_idx, offset, size in entries:
            handle.write(f"{key}\t{shard_idx}\t{offset}\t{size}\n")


def _build_synthetic_t84_rounds(src_root: Path) -> tuple[Path, dict[str, bytes]]:
    """构造含 audio/av/text/image 混模态的两轮 T84 数据，返回 (rounds_dir, 原始音频字节字典)。"""
    rounds_dir = src_root / "rounds"
    r1 = rounds_dir / "round_01"
    r2 = rounds_dir / "round_02"
    r1.mkdir(parents = True, exist_ok = True)
    r2.mkdir(parents = True, exist_ok = True)

    f_tts = _write_flac(path = src_root / "build" / "tts" / "t84-p2-ttschat-001.flac", seconds = 1.6, freq = 220.0)
    f_v2b = _write_flac(path = src_root / "media" / "pool2_v2b" / "t84-p2-v2b-001.flac", seconds = 1.8, freq = 280.0)
    f_5a = _write_flac(path = src_root / "media" / "pool5" / "5a_audio" / "t84-5a-aud-001.flac", seconds = 2.4, freq = 340.0)
    f_5b = _write_wav(path = src_root / "media" / "pool5" / "5b_audio" / "t84-5b-aud-001.wav", seconds = 3.0, freq = 400.0)

    orig_bytes = {
        "media/pool2_tts/t84-p2-ttschat-001.flac": f_tts.read_bytes(),
        "media/pool2_v2b/t84-p2-v2b-001.flac": f_v2b.read_bytes(),
        "media/5a_audio/t84-5a-aud-001.flac": f_5a.read_bytes(),
        "media/5b_audio/t84-5b-aud-001.wav": f_5b.read_bytes(),
    }

    q_5a = {
        "first": 1,
        "last": 2,
        "start": 0.5,
        "end": 1.8,
        "proper": True,
        "window_text": "quick brown",
        "duration": 2.4,
        "tokens": [
            {"word": "The", "start": 0.1, "end": 0.4},
            {"word": "quick", "start": 0.6, "end": 1.1},
            {"word": "brown", "start": 1.2, "end": 1.7},
            {"word": "fox", "start": 1.9, "end": 2.3},
        ],
    }

    r1_rows = [
        {
            "sample_id": "t84-p1-txt-001",
            "pool": 1,
            "modality": "text",
            "lang": "en",
            "thinking": False,
            "student_content": [{"type": "text", "text": "Compute 3 * 7."}],
            "teacher_content": [{"type": "text", "text": "Compute 3 * 7."}],
        },
        {
            "sample_id": "t84-p3-img-001",
            "pool": 3,
            "modality": "image",
            "lang": "en",
            "thinking": True,
            "student_content": [{"type": "image", "path": "/mnt/virtualDisk/data/T84/img.png"}, {"type": "text", "text": "Describe."}],
            "teacher_content": [{"type": "image", "path": "/mnt/virtualDisk/data/T84/img.png"}, {"type": "text", "text": "Describe."}],
        },
        {
            "sample_id": "t84-p4-av-001",
            "pool": 4,
            "task_group": "4",
            "modality": "av",
            "lang": "zh",
            "thinking": True,
            "student_content": [{"type": "av", "path": "/mnt/f/video/a.mp4"}, {"type": "text", "text": "发生了什么？"}],
            "teacher_content": [{"type": "text", "text": "发生了什么？"}],
        },
        {
            "sample_id": "t84-p2-ttschat-001",
            "pool": 2,
            "source_kind": "tts_free_chat",
            "lang": "zh",
            "modality": "audio",
            "thinking": False,
            "duration_s": 1.6,
            "audio_path": str(f_tts),
            "raw_source_path": "/mnt/virtualDisk/tmp/stray_tts_cache.wav",
            "user_text": "请简要介绍一下太阳系。",
            "question": "请简要介绍一下太阳系。",
            "student_content": [{"type": "audio", "path": str(f_tts)}],
            "teacher_content": [{"type": "text", "text": "请简要介绍一下太阳系。"}],
        },
        {
            "sample_id": "t84-p2-v2b-001",
            "pool": 2,
            "source_kind": "v2b_real",
            "v2b_sample_id": "v2b-used-in-t84",
            "lang": "en",
            "modality": "audio",
            "thinking": True,
            "duration_s": 1.8,
            "audio_path": str(f_v2b),
            "transcript": "Morning rain cools the valley.",
            "question": "What cools the valley?",
            "student_content": [
                {"type": "audio", "path": str(f_v2b)},
                {"type": "text", "text": "What cools the valley?"},
            ],
            "teacher_content": [{"type": "text", "text": "Morning rain cools the valley.\n\nWhat cools the valley?"}],
        },
    ]

    r2_rows = [
        {
            "sample_id": "t84-5a-aud-001",
            "pool": 5,
            "task_group": "5A",
            "v2b_sample_id": "v2b-used-in-5a",
            "modality": "audio",
            "lang": "en",
            "thinking": True,
            "duration_s": 2.4,
            "audio_path": str(f_5a),
            "source_transcript": "The quick brown fox.",
            "question": "Repeat word for word between 0.5 and 1.8 seconds.",
            "tx": 0.5,
            "ty": 1.8,
            "window_text": "quick brown",
            "raw_window_text": "quick brown",
            "q": q_5a,
            "causal_table_text": "1. [0.0, 0.5): The\n2. [0.5, 1.8): quick brown\n3. [1.8, 2.4): fox.",
            "student_content": [
                {"type": "audio", "path": str(f_5a), "duration": 2.4},
                {"type": "text", "text": "Repeat word for word between 0.5 and 1.8 seconds."},
            ],
            "teacher_content": [{"type": "text", "text": "old"}],
            "teacher_system": "old",
        },
        {
            "sample_id": "t84-5b-aud-001",
            "pool": 5,
            "task_group": "5B",
            "modality": "audio",
            "lang": "en",
            "thinking": True,
            "duration_s": 3.0,
            "audio_path": str(f_5b),
            "source_transcript": "Solar power works well. Batteries store extra energy.",
            "question": "Summarize what is discussed between 1.0 and 2.5 seconds.",
            "query_start": 1.0,
            "query_end": 2.5,
            "t_a": 0.8,
            "t_b": 2.8,
            "envelope_text": "Batteries store extra energy.",
            "causal_table_text": "1. [0.0, 0.8): Solar power works well.\n2. [0.8, 2.8): Batteries store extra energy.",
            "student_content": [
                {"type": "audio", "path": str(f_5b), "duration": 3.0},
                {"type": "text", "text": "Summarize what is discussed between 1.0 and 2.5 seconds."},
            ],
            "teacher_content": [{"type": "text", "text": "old 5b"}],
            "teacher_system": "old 5b",
        },
    ]

    write_jsonl(path = r1 / "manifest.jsonl", rows = r1_rows)
    write_jsonl(path = r2 / "manifest.jsonl", rows = r2_rows)
    return rounds_dir, orig_bytes


class AudioPoolBundleTest(unittest.TestCase):
    """验证 audio_pool 打包、删源模拟 Colab、解包路径重写与 prepare_t88 端到端加载。"""

    @unittest.skipUnless((MODEL_DIR / "tokenizer_config.json").exists(), "需要阶段 1 模型分词器配置")
    def test_pack_delete_source_unpack_and_prepare_t88(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_root = root / "host_t84"
            bundle_dir = root / "bundles"
            colab_dest = root / "colab_t88"

            rounds_dir, orig_bytes = _build_synthetic_t84_rounds(src_root = src_root)

            pack_res = t88_bundle.run_pack(
                out_dir = bundle_dir,
                t84_rounds = rounds_dir,
                only = ["audio_pool"],
            )
            self.assertEqual(pack_res["packed_bundles"], ["audio_pool"])
            tar_path = bundle_dir / "t88-audio-pool.tar"
            self.assertTrue(tar_path.is_file())
            self.assertTrue((bundle_dir / "checksums.json").is_file())

            # 检查 tar 内成员路径、零宿主绝对路径残留、且原始音频逐字节一致未重编码
            with tarfile.open(name = tar_path, mode = "r") as archive:
                names = set(archive.getnames())
                self.assertIn("audio_pool/bundle_meta.json", names)
                self.assertIn("audio_pool/rounds/round_01/manifest.jsonl", names)
                self.assertIn("audio_pool/rounds/round_02/manifest.jsonl", names)
                for rel, expected_bytes in orig_bytes.items():
                    member = f"audio_pool/{rel}"
                    self.assertIn(member, names)
                    extracted = archive.extractfile(member = member)
                    self.assertIsNotNone(extracted)
                    self.assertEqual(extracted.read(), expected_bytes)

                for rname in ("round_01", "round_02"):
                    txt = archive.extractfile(member = f"audio_pool/rounds/{rname}/manifest.jsonl").read().decode(encoding = "utf-8")
                    self.assertNotIn(str(src_root), txt)
                    self.assertNotIn("/mnt/virtualDisk", txt)
                    self.assertNotIn("/mnt/f", txt)
                    self.assertNotIn("raw_source_path", txt)

            # 彻底删除原始源目录，完全模拟 Colab 无本机目录环境
            shutil.rmtree(path = src_root)
            self.assertFalse(src_root.exists())

            unpack_res = t88_bundle.run_unpack(
                src_dir = bundle_dir,
                dest = colab_dest,
                verify_checksum = True,
                verify_decode_samples = 8,
            )
            self.assertEqual(unpack_res["unpacked_bundles"], ["audio_pool"])
            self.assertEqual(unpack_res["decode_check"]["checked"], 4)
            self.assertEqual(unpack_res["decode_check"]["passed"], 4)
            self.assertEqual(unpack_res["ready_paths"]["t84_rounds"], str((colab_dest / "audio_pool" / "rounds").resolve()))
            self.assertTrue((colab_dest / "unpack_summary.json").is_file())

            # 校验所有清单路径已指向 colab_dest 且无旧路径残留
            for rname in ("round_01", "round_02"):
                mpath = colab_dest / "audio_pool" / "rounds" / rname / "manifest.jsonl"
                raw_txt = mpath.read_text(encoding = "utf-8")
                self.assertNotIn(str(src_root), raw_txt)
                self.assertNotIn("/mnt/virtualDisk", raw_txt)
                for row in read_jsonl(path = mpath):
                    self.assertEqual(row["modality"], "audio")
                    self.assertTrue(row["audio_path"].startswith(str((colab_dest / "audio_pool").resolve())))
                    self.assertTrue(Path(row["audio_path"]).is_file())
                    for part in row["student_content"]:
                        if part["type"] == "audio":
                            self.assertTrue(part["path"].startswith(str((colab_dest / "audio_pool").resolve())))
                            self.assertTrue(Path(part["path"]).is_file())

            # 实际运行 prepare_t88.prepare_prompts(..., add_5a_nothink = True) 并逐条解码音频
            prompts_dir = root / "colab_prompts"
            prep_summary = prepare_t88.prepare_prompts(
                reuse_t84_rounds = Path(unpack_res["ready_paths"]["t84_rounds"]),
                out_dir = prompts_dir,
                add_5a_nothink = True,
                model_dir = MODEL_DIR,
            )
            # 4 条纯音频 + 1 条新增 5A nothink = 5 条
            self.assertEqual(prep_summary["chat_prompts"], 5)
            self.assertEqual(prep_summary["total_prompts"], 5)
            self.assertEqual(prep_summary["skipped_non_audio"], {})

            prompt_rows = read_jsonl(path = prompts_dir / "prompts.jsonl")
            for row in prompt_rows:
                for part in row["student_content"]:
                    if part["type"] == "audio":
                        wave_arr = load_audio(path = Path(part["path"]))
                        self.assertGreater(wave_arr.size, SAMPLING_RATE)
                        self.assertTrue(bool(np.isfinite(wave_arr).all()))


class CptPoolAndShardFixTest(unittest.TestCase):
    """验证 cpt_pool 均衡抽样、排除过滤、分片与虚拟切分解包，以及 prepare_t88._load_cpt_audio_rows 修复。"""

    @unittest.skipUnless((MODEL_DIR / "tokenizer_config.json").exists(), "需要阶段 1 模型分词器配置")
    def test_cpt_pack_exclusions_shards_offset_and_prepare_t88_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_root = root / "host_v2b"
            shard_dir = src_root / "shards"
            loose_dir = src_root / "loose"
            excl_dir = src_root / "exclusions"
            bundle_dir = root / "bundles"
            colab_dest = root / "colab_t88"

            # 准备散装音频与放入迷你分片中的音频（含 4.0s 长音频供 offset_s 虚拟切分）
            shard_sources: list[tuple[str, Path]] = []
            v2b_rows: list[dict] = []

            # 3 种目标语言各 3 条有效样本（其中 en-2 存在分片中且带 offset_s 虚拟切分；zh-2 / ja-2 在分片中）
            langs = ("zh", "en", "ja")
            for lang_idx, lang in enumerate(langs):
                for j in range(3):
                    sid = f"v2b-{lang}-{j}"
                    in_shard = (j == 2)
                    if in_shard:
                        # 虚拟切分测试：en-2 源音频 4.0s，切 [1.0, 2.5) = 1.5s
                        dur_full = 4.0 if lang == "en" else 1.7
                        tmp_src = _write_flac(
                            path = src_root / "tmp_for_shard" / f"{sid}.flac",
                            seconds = dur_full,
                            freq = 250.0 + 40.0 * lang_idx + 15.0 * j,
                        )
                        virtual_key = f"/mnt/virtualDisk/dataset/audio/qwen3.5-asr/v2/{lang}/{sid}.flac"
                        shard_sources.append((virtual_key, tmp_src))
                        row = {
                            "sample_id": sid,
                            "audio_path": virtual_key,
                            "lang": lang,
                            "mode": "real",
                            "holdout": False,
                            "duration_s": 1.5 if lang == "en" else 1.7,
                            "original": f"Sample transcript {lang} number {j}.",
                            "script": f"Sample transcript {lang} number {j}.",
                            "source": "UnitTestShard",
                            "source_license": "CC0-1.0",
                        }
                        if lang == "en":
                            row["offset_s"] = 1.0
                        v2b_rows.append(row)
                    else:
                        loose_path = _write_flac(
                            path = loose_dir / f"{sid}.flac",
                            seconds = 1.6,
                            freq = 220.0 + 30.0 * lang_idx + 10.0 * j,
                        )
                        v2b_rows.append({
                            "sample_id": sid,
                            "audio_path": str(loose_path),
                            "lang": lang,
                            "mode": "real",
                            "holdout": False,
                            "duration_s": 1.6,
                            "original": f"Loose transcript {lang} number {j}.",
                            "script": f"Loose transcript {lang} number {j}.",
                            "source": "UnitTestLoose",
                            "source_license": "CC-BY-4.0",
                        })

            # 加入各种必须被过滤掉的样本
            bad_audio = _write_flac(path = loose_dir / "bad.flac", seconds = 1.5, freq = 300.0)
            v2b_rows.extend([
                {
                    "sample_id": "v2b-holdout-skip",
                    "audio_path": str(bad_audio),
                    "lang": "en",
                    "mode": "real",
                    "holdout": True,
                    "duration_s": 1.5,
                    "original": "Should skip holdout.",
                },
                {
                    "sample_id": "v2b-nonspeech-skip",
                    "audio_path": str(bad_audio),
                    "lang": "zxx",
                    "mode": "nonspeech",
                    "holdout": False,
                    "duration_s": 1.5,
                    "original": "",
                },
                {
                    "sample_id": "v2b-empty-orig-skip",
                    "audio_path": str(bad_audio),
                    "lang": "zh",
                    "mode": "real",
                    "holdout": False,
                    "duration_s": 1.5,
                    "original": "   ",
                },
                {
                    "sample_id": "v2b-excl-t84",
                    "audio_path": str(bad_audio),
                    "lang": "zh",
                    "mode": "real",
                    "holdout": False,
                    "duration_s": 1.5,
                    "original": "Excluded by T84.",
                },
                {
                    "sample_id": "v2b-excl-t82",
                    "audio_path": str(bad_audio),
                    "lang": "en",
                    "mode": "real",
                    "holdout": False,
                    "duration_s": 1.5,
                    "original": "Excluded by T82.",
                },
                {
                    "sample_id": "v2b-excl-t86",
                    "audio_path": str(bad_audio),
                    "lang": "ja",
                    "mode": "real",
                    "holdout": False,
                    "duration_s": 1.5,
                    "original": "Excluded by T86.",
                },
                {
                    "sample_id": "real-makesense_emilia-en-EN_B00001_S00001_W000001",
                    "audio_path": str(bad_audio),
                    "lang": "en",
                    "mode": "real",
                    "holdout": False,
                    "duration_s": 1.5,
                    "original": "Excluded by makesense_ts.",
                },
            ])

            _build_mini_v2b_shard(shard_dir = shard_dir, files = shard_sources)
            shutil.rmtree(path = src_root / "tmp_for_shard")

            v2b_manifest = src_root / "manifest-v2b.jsonl"
            write_jsonl(path = v2b_manifest, rows = v2b_rows)

            # 构造各来源排除表
            t84_rounds = excl_dir / "t84_rounds"
            write_jsonl(
                path = t84_rounds / "round_01" / "manifest.jsonl",
                rows = [{"sample_id": "r1", "v2b_sample_id": "v2b-excl-t84", "modality": "audio"}],
            )
            t82_path = excl_dir / "t82.jsonl"
            write_jsonl(path = t82_path, rows = [{"sample_id": "s1", "v2b_sample_id": "v2b-excl-t82"}])
            t86_path = excl_dir / "t86.jsonl"
            write_jsonl(path = t86_path, rows = [{"sample_id": "s2", "v2b_sample_id": "v2b-excl-t86"}])
            t72_path = excl_dir / "makesense_items.jsonl"
            write_jsonl(path = t72_path, rows = [{"id": "en/EN_B00001_S00001_W000001", "q": {"uid": "EN_B00001_S00001_W000001"}}])

            # 先单独验证 prepare_t88._load_cpt_audio_rows 对分片 + offset_s 的修复
            shard_only_manifest = src_root / "shard_only.jsonl"
            write_jsonl(
                path = shard_only_manifest,
                rows = [r for r in v2b_rows if r["sample_id"] == "v2b-en-2"],
            )
            shard_loaded = prepare_t88._load_cpt_audio_rows(
                cpt_manifest = shard_only_manifest,
                cpt_count = 1,
                cpt_target = "original",
                model_dir = MODEL_DIR,
                out_dir = root / "direct_shard_out",
                excluded_ids = set(),
                seed = 88,
                v2b_shard_dir = shard_dir,
            )
            self.assertEqual(len(shard_loaded), 1)
            self.assertEqual(shard_loaded[0]["v2b_sample_id"], "v2b-en-2")
            self.assertAlmostEqual(shard_loaded[0]["duration_s"], 1.5, delta = 0.08)
            self.assertTrue(Path(shard_loaded[0]["student_content"][0]["path"]).is_file())

            # 打包 cpt_pool（9 条全部有效样本，3 种语言各 3 条均衡）
            pack_res = t88_bundle.run_pack(
                out_dir = bundle_dir,
                t84_rounds = t84_rounds,
                v2b_manifest = v2b_manifest,
                v2b_shard_dir = shard_dir,
                cpt_count = 9,
                only = ["cpt_pool"],
                seed = 88,
                t72_path = t72_path,
                t81_110_path = None,
                t81_55_path = None,
                t82_pools_path = t82_path,
                t86_pools_path = t86_path,
                t86_400_pools_path = None,
            )
            tar_path = bundle_dir / "t88-cpt-pool-9.tar"
            self.assertTrue(tar_path.is_file())
            self.assertEqual(pack_res["bundles"]["cpt_pool"]["meta"]["by_lang"], {"en": 3, "ja": 3, "zh": 3})

            # 校验 tar 内清单：相对路径、无 offset_s、无排除样本、虚拟切分 en-2 时长约 1.5s
            with tarfile.open(name = tar_path, mode = "r") as archive:
                mtxt = archive.extractfile(member = "cpt_pool/manifest.jsonl").read().decode(encoding = "utf-8")
                self.assertNotIn("/mnt/virtualDisk", mtxt)
                self.assertNotIn(str(src_root), mtxt)
                packed_rows = [json.loads(s = line) for line in mtxt.splitlines() if line.strip()]
                sids = {r["sample_id"] for r in packed_rows}
                self.assertEqual(len(sids), 9)
                self.assertTrue(sids.isdisjoint({
                    "v2b-holdout-skip",
                    "v2b-nonspeech-skip",
                    "v2b-empty-orig-skip",
                    "v2b-excl-t84",
                    "v2b-excl-t82",
                    "v2b-excl-t86",
                    "real-makesense_emilia-en-EN_B00001_S00001_W000001",
                }))
                by_sid = {r["sample_id"]: r for r in packed_rows}
                for r in packed_rows:
                    self.assertTrue(r["audio_path"].startswith("audio/"))
                    self.assertNotIn("offset_s", r)
                self.assertAlmostEqual(by_sid["v2b-en-2"]["duration_s"], 1.5, delta = 0.08)

            # 彻底删除源目录（清单、散装音频、分片全部消失）
            shutil.rmtree(path = src_root)
            self.assertFalse(src_root.exists())

            # Colab 解包并用 prepare_t88._load_cpt_audio_rows 零配置直读
            unpack_res = t88_bundle.run_unpack(
                src_dir = bundle_dir,
                dest = colab_dest,
                verify_checksum = True,
                verify_decode_samples = 9,
            )
            cpt_manifest_unpacked = Path(unpack_res["ready_paths"]["cpt_manifest"])
            self.assertTrue(cpt_manifest_unpacked.is_file())
            self.assertEqual(unpack_res["decode_check"]["passed"], 9)

            loaded_abs = prepare_t88._load_cpt_audio_rows(
                cpt_manifest = cpt_manifest_unpacked,
                cpt_count = 6,
                cpt_target = "original",
                model_dir = MODEL_DIR,
                out_dir = root / "cpt_loaded_abs",
                excluded_ids = set(),
                seed = 88,
            )
            self.assertEqual(len(loaded_abs), 6)
            for r in loaded_abs:
                p = Path(r["student_content"][0]["path"])
                self.assertTrue(p.is_file())
                self.assertTrue(str(p).startswith(str((colab_dest / "cpt_pool").resolve())))

            # 验证相对路径清单也能由 manifest_path.parent 零配置解析
            rel_manifest = colab_dest / "cpt_pool" / "manifest_rel.jsonl"
            rel_rows = read_jsonl(path = cpt_manifest_unpacked)
            for r in rel_rows:
                r["audio_path"] = f"audio/{Path(r['audio_path']).name}"
            write_jsonl(path = rel_manifest, rows = rel_rows)
            loaded_rel = prepare_t88._load_cpt_audio_rows(
                cpt_manifest = rel_manifest,
                cpt_count = 4,
                cpt_target = "original",
                model_dir = MODEL_DIR,
                out_dir = root / "cpt_loaded_rel",
                excluded_ids = set(),
                seed = 88,
            )
            self.assertEqual(len(loaded_rel), 4)
            for r in loaded_rel:
                self.assertTrue(Path(r["student_content"][0]["path"]).is_file())


class EvalBundlesAndVerifyLocalTest(unittest.TestCase):
    """验证 eval_mm + eval_fleurs 打包、删源、解包读取，以及 verify-local 全套端到端校验。"""

    @unittest.skipUnless((MODEL_DIR / "tokenizer_config.json").exists(), "需要阶段 1 模型分词器配置")
    def test_eval_mm_fleurs_pack_delete_unpack_and_verify_local(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_root = root / "host_eval"
            prep_root = src_root / "prep"
            fleurs_root = src_root / "fleurs"
            t84_src = src_root / "t84"
            bundle_dir = root / "bundles"
            colab_dest = root / "colab_t88"

            # 1. makesense_ts（带含本机路径的 done.json、skipped.json 与 meta.audio_source）
            ms_audio = _write_flac(path = prep_root / "makesense_ts" / "audio" / "EN" / "EN_001.flac", seconds = 2.0, freq = 300.0)
            mm_prepare.write_items(
                out_dir = prep_root / "makesense_ts",
                items = [
                    {
                        "id": "en/EN_001",
                        "media": {"audio": {"path": str(ms_audio), "duration": 2.0}},
                        "q": {"uid": "EN_001", "lang": "en", "text": "hello world", "window_text": "hello", "first": 0, "last": 0, "start": 0.1, "end": 0.9, "proper": True, "tokens": [{"word": "hello", "start": 0.1, "end": 0.9}]},
                        "answer": None,
                        "meta": {"lang": "en", "seen": False, "audio_source": "/home/luoxiao/workspace/MakeSense-dev/Emilia-Dataset/audio/EN/EN_001.wav"},
                    },
                ],
                extra = {
                    "limit": None,
                    "config": {
                        "makesense_root": "/home/luoxiao/workspace/MakeSense-dev/Emilia-Dataset",
                        "train_manifest": "/mnt/virtualDisk/dataset/audio/qwen3.5-asr/v2/train/manifest-v2b.jsonl",
                    },
                },
            )
            mm_media.write_json(path = prep_root / "makesense_ts" / "skipped.json", data = [{"id": "ja/JA_000", "reason": "zero_window"}])

            # 2. speech_ifeval
            si_audio = _write_flac(path = prep_root / "speech_ifeval" / "audio" / "sub" / "si_001.flac", seconds = 1.6, freq = 350.0)
            mm_prepare.write_items(
                out_dir = prep_root / "speech_ifeval",
                items = [
                    {
                        "id": "si_001",
                        "media": {"audio": {"path": str(si_audio), "duration": 1.6}},
                        "q": {"prompt": "Answer in two words."},
                        "answer": None,
                        "meta": {"part": "rule"},
                    },
                ],
                extra = {"limit": None, "config": {"speech_ifeval_data": "/home/luoxiao/workspace/qwen3.5-asr-work/data/T72/speech_ifeval"}},
            )

            # 3. mmau
            mmau_audio = _write_flac(path = prep_root / "mmau" / "audio" / "mmau_001.flac", seconds = 1.4, freq = 410.0)
            mm_prepare.write_items(
                out_dir = prep_root / "mmau",
                items = [
                    {
                        "id": "mmau_001",
                        "media": {"audio": {"path": str(mmau_audio), "duration": 1.4}},
                        "q": {"question": "What sound?", "choices": ["sine", "noise"]},
                        "answer": "sine",
                        "meta": {"task": "sound"},
                    },
                ],
                extra = {"limit": None},
            )

            # 4. ifeval（纯文字，无音频）
            mm_prepare.write_items(
                out_dir = prep_root / "ifeval",
                items = [
                    {
                        "id": "ifeval_001",
                        "media": {},
                        "q": {"prompt": "Write one sentence."},
                        "answer": None,
                        "meta": {},
                    },
                ],
                extra = {"limit": None},
            )

            # 5. FLEURS 全部 18 种目标语言
            for idx, lang in enumerate(selfplay.TARGET_LANGS_18):
                rel_flac = f"{lang}/test/{lang}_0001.flac"
                _write_flac(path = fleurs_root / rel_flac, seconds = 1.2, freq = 200.0 + 15.0 * idx)
                write_jsonl(
                    path = fleurs_root / lang / "test.jsonl",
                    rows = [
                        {
                            "sample_id": f"{lang}-test-0001",
                            "audio_path": rel_flac,
                            "lang": lang,
                            "duration_s": 1.2,
                            "raw_transcription": f"test sentence {lang}",
                        },
                    ],
                )
            mm_media.write_json(path = fleurs_root / "summary.json", data = {"langs": len(selfplay.TARGET_LANGS_18)})

            # 6. 同时准备 audio_pool 以测 verify-local 完整端到端试跑
            rounds_dir, _ = _build_synthetic_t84_rounds(src_root = t84_src)

            pack_res = t88_bundle.run_pack(
                out_dir = bundle_dir,
                t84_rounds = rounds_dir,
                v2b_manifest = "",
                cpt_count = 0,
                eval_prep_root = prep_root,
                eval_benches = list(t88_bundle.DEFAULT_EVAL_BENCHES),
                fleurs_dir = fleurs_root,
            )
            self.assertEqual(set(pack_res["packed_bundles"]), {"audio_pool", "eval_mm", "eval_fleurs"})

            # 验证 eval_mm tar 内部零本机路径残留（含 done.json 与 items.jsonl）
            with tarfile.open(name = bundle_dir / "t88-eval-mm.tar", mode = "r") as archive:
                for bench in t88_bundle.DEFAULT_EVAL_BENCHES:
                    itxt = archive.extractfile(member = f"eval/prep/{bench}/items.jsonl").read().decode(encoding = "utf-8")
                    self.assertNotIn("/mnt/virtualDisk", itxt)
                    self.assertNotIn("/home/luoxiao", itxt)
                    self.assertNotIn(str(prep_root), itxt)
                    dtxt = archive.extractfile(member = f"eval/prep/{bench}/done.json").read().decode(encoding = "utf-8")
                    self.assertNotIn("/mnt/virtualDisk", dtxt)
                    self.assertNotIn("/home/luoxiao", dtxt)
                self.assertIn("eval/prep/makesense_ts/skipped.json", archive.getnames())

            # 彻底删除全部源目录
            shutil.rmtree(path = src_root)
            self.assertFalse(src_root.exists())

            # 解包并校验
            unpack_res = t88_bundle.run_unpack(
                src_dir = bundle_dir,
                dest = colab_dest,
                verify_checksum = True,
                verify_decode_samples = 8,
            )
            self.assertEqual(set(unpack_res["unpacked_bundles"]), {"audio_pool", "eval_mm", "eval_fleurs"})

            # 用 mm_prepare.read_items 与 is_done 实测读取全部 4 个评测集
            unpacked_prep = Path(unpack_res["ready_paths"]["eval_prep_root"])
            for bench in t88_bundle.DEFAULT_EVAL_BENCHES:
                bdir = unpacked_prep / bench
                self.assertTrue(mm_prepare.is_done(prep_dir = bdir))
                items = mm_prepare.read_items(prep_dir = bdir)
                self.assertEqual(len(items), 1)
                if bench != "ifeval":
                    ap = Path(items[0]["media"]["audio"]["path"])
                    self.assertTrue(ap.is_absolute())
                    self.assertTrue(str(ap).startswith(str(unpacked_prep)))
                    self.assertTrue(ap.is_file())

            # 用 run_eval.read_manifest 实测读取全部 18 种 FLEURS 测试集
            unpacked_fleurs = Path(unpack_res["ready_paths"]["eval_fleurs_dir"])
            self.assertTrue((unpacked_fleurs / "summary.json").is_file())
            for lang in selfplay.TARGET_LANGS_18:
                rows = run_eval.read_manifest(manifest_dir = unpacked_fleurs, lang = lang, limit = None)
                self.assertEqual(len(rows), 1)
                rel_p = rows[0]["audio_path"]
                self.assertFalse(Path(rel_p).is_absolute())
                self.assertTrue((unpacked_fleurs / rel_p).is_file())

            # verify-local 端到端试跑（含 prepare_t88.prepare_prompts 临时试跑）
            verify_res = t88_bundle.run_verify_local(
                dest = colab_dest,
                model_dir = MODEL_DIR,
                verify_decode_samples = 6,
            )
            self.assertTrue(verify_res["all_ok"])
            self.assertTrue(verify_res["prepare_t88_smoke"]["ok"])
            self.assertEqual(verify_res["prepare_t88_smoke"]["chat_prompts"], 5)
            self.assertEqual(verify_res["decode_check"]["passed"], 6)


class ChecksumSyncModelAndRunT88Test(unittest.TestCase):
    """验证 checksum 篡改拦截、--sync-model-dir 不污染 processor_config.json、tar 安全与 run_t88 --prep-root。"""

    def test_checksum_pass_and_tamper_failure_and_sync_model_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_root = root / "src"
            bundle_dir = root / "bundles"
            rounds_dir, _ = _build_synthetic_t84_rounds(src_root = src_root)

            t88_bundle.run_pack(
                out_dir = bundle_dir,
                t84_rounds = rounds_dir,
                only = ["audio_pool"],
            )

            # 1. 正常校验通过
            cs_res = t88_bundle.verify_checksums(src_dir = bundle_dir)
            self.assertTrue(cs_res["all_ok"])
            self.assertTrue(cs_res["verified"]["audio_pool"]["ok"])

            # 2. --sync-model-dir 同步 #87 音频锚点代码且不污染 processor_config.json
            fake_model = root / "qwen3.5-2b-mllm"
            fake_model.mkdir(parents = True, exist_ok = True)
            (fake_model / "audio_video_utils.py").write_text(data = "# old audio_video_utils\n", encoding = "utf-8")
            (fake_model / "processing_qwen3_5_mllm.py").write_text(data = "# old processor\n", encoding = "utf-8")
            orig_proc_cfg = (t88_bundle.REPO_ROOT / "qwen3.5-0.8b-mllm" / "processor_config.json").read_bytes()
            (fake_model / "processor_config.json").write_bytes(data = orig_proc_cfg)

            dest_ok = root / "dest_ok"
            unpack_ok = t88_bundle.run_unpack(
                src_dir = bundle_dir,
                dest = dest_ok,
                verify_checksum = True,
                sync_model_dir = fake_model,
                verify_decode_samples = 2,
            )
            self.assertTrue(unpack_ok["model_sync"]["processor_config_unchanged"])
            self.assertIsNone(unpack_ok["model_sync"]["base_audio_timestamp_interval"])
            self.assertEqual((fake_model / "processor_config.json").read_bytes(), orig_proc_cfg)
            for fname in t88_bundle.MODEL_SYNC_FILES:
                self.assertEqual(
                    (fake_model / fname).read_bytes(),
                    (t88_bundle.REPO_ROOT / "qwen3.5-0.8b-mllm" / fname).read_bytes(),
                )

            # 若目标 processor_config.json 已被非空 audio_timestamp_interval 污染，sync 应报错提醒
            polluted_cfg = json.loads(s = orig_proc_cfg.decode(encoding = "utf-8"))
            polluted_cfg["audio_timestamp_interval"] = 1.0
            (fake_model / "processor_config.json").write_text(
                data = json.dumps(obj = polluted_cfg, indent = 2),
                encoding = "utf-8",
            )
            with self.assertRaises(ValueError):
                t88_bundle.sync_model_anchor_code(model_dir = fake_model)

            # 3. 篡改 tar 中 1 个字节 -> verify-checksums 与 unpack --verify-checksum 必须报错
            tar_path = bundle_dir / "t88-audio-pool.tar"
            raw = bytearray(tar_path.read_bytes())
            raw[-1] ^= 0xFF
            tar_path.write_bytes(data = bytes(raw))

            with self.assertRaises(ValueError):
                t88_bundle.verify_checksums(src_dir = bundle_dir)
            with self.assertRaises(ValueError):
                t88_bundle.run_unpack(
                    src_dir = bundle_dir,
                    dest = root / "dest_tampered",
                    verify_checksum = True,
                )

    def test_safe_extract_tar_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evil_tar = root / "evil.tar"
            with tarfile.open(name = evil_tar, mode = "w") as archive:
                payload = b"bad"
                info = tarfile.TarInfo(name = "../escape.txt")
                info.size = len(payload)
                archive.addfile(tarinfo = info, fileobj = io.BytesIO(initial_bytes = payload))
            with self.assertRaises(ValueError):
                t88_bundle._safe_extract_tar(tar_path = evil_tar, dest = root / "out")

    def test_run_t88_prep_root_and_eval_plan_out_forwarding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prep_root = root / "colab_t88" / "eval" / "prep"
            custom_plan = root / "colab_work" / "custom_plan.json"
            fleurs_dir = root / "colab_t88" / "eval" / "fleurs"

            args = run_t88.parse_args(argv = [
                "--run-name", "sft88-audio-ce-1s",
                "--model-dir", str(root / "qwen3.5-2b-mllm"),
                "--init-checkpoint", str(root / "init_ckpt"),
                "--reuse-t84-rounds", str(root / "colab_t88" / "audio_pool" / "rounds"),
                "--work-dir", str(root / "colab_work"),
                "--output-dir", str(root / "runs" / "v2b-2b-cpt77-sft88-audio-ce-1s"),
                "--prep-root", str(prep_root),
                "--eval-plan-out", str(custom_plan),
                "--fleurs-dir", str(fleurs_dir),
                "--candidates-per-prompt", "3",
                "--temperature", "1.0",
                "--top-p", "0.95",
                "--top-k", "20",
                "--presence-penalty", "1.5",
                "--max-tokens", "81920",
                "--lr", "5e-6",
                "--language-model-lr", "1e-6",
                "--warmup-steps", "20",
                "--max-steps", "300",
                "--batch-size", "4",
                "--save-every", "100",
                "--audio-timestamp-interval", "1.0",
                "--eval-optional", "mmau",
                "--dry-run",
            ])
            buf = io.StringIO()
            with contextlib.redirect_stdout(new_target = buf):
                plan = run_t88.run_pipeline(args = args)

            self.assertEqual(plan["paths"]["prep_root"], str(prep_root))
            self.assertEqual(plan["paths"]["eval_plan_path"], str(custom_plan))
            for key in ("makesense_ts", "speech_ifeval", "mmau"):
                cmd = plan["stages"]["5_eval_commands"][key]
                self.assertIn("--prep-root", cmd)
                self.assertEqual(cmd[cmd.index("--prep-root") + 1], str(prep_root))
                self.assertIn("--plan", cmd)
                self.assertEqual(cmd[cmd.index("--plan") + 1], str(custom_plan))
                self.assertIn("--skip-prepare", cmd)

            fleurs_cmd = plan["stages"]["5_eval_commands"]["fleurs_18"]
            self.assertEqual(fleurs_cmd[fleurs_cmd.index("--manifest-dir") + 1], str(fleurs_dir))

            # 显式 --no-eval-skip-prepare 时不自动加 --skip-prepare
            args_no_skip = run_t88.parse_args(argv = [
                "--model-dir", str(root / "qwen3.5-2b-mllm"),
                "--init-checkpoint", str(root / "init_ckpt"),
                "--reuse-t84-rounds", str(root / "colab_t88" / "audio_pool" / "rounds"),
                "--work-dir", str(root / "colab_work"),
                "--output-dir", str(root / "runs" / "v2b-2b-cpt77-sft88-audio-ce-1s"),
                "--prep-root", str(prep_root),
                "--no-eval-skip-prepare",
                "--candidates-per-prompt", "1",
                "--temperature", "1.0",
                "--top-p", "0.95",
                "--top-k", "20",
                "--presence-penalty", "1.5",
                "--max-tokens", "81920",
                "--lr", "5e-6",
                "--language-model-lr", "1e-6",
                "--warmup-steps", "10",
                "--max-steps", "100",
                "--batch-size", "4",
                "--save-every", "50",
                "--audio-timestamp-interval", "1.0",
                "--dry-run",
            ])
            plan_no_skip = run_t88.build_t88_plan(args = args_no_skip)
            self.assertIn("--prep-root", plan_no_skip["stages"]["5_eval_commands"]["makesense_ts"])
            self.assertNotIn("--skip-prepare", plan_no_skip["stages"]["5_eval_commands"]["makesense_ts"])
            # 默认开启 --offload-optimizer 且 --fleurs-batch-size 默认为 16
            self.assertIn("--offload-optimizer", plan_no_skip["stages"]["4_train_ce"])
            fleurs_default = plan_no_skip["stages"]["5_eval_commands"]["fleurs_18"]
            self.assertEqual(fleurs_default[fleurs_default.index("--batch-size") + 1], "16")

    def test_run_t88_native_vllm_py_ifeval_no_offload_and_fleurs_bs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vllm_py = "/content/work/envs/mllm-vllm/bin/python"
            ifeval_py = "/content/work/envs/mllm-train/bin/python"
            args = run_t88.parse_args(argv = [
                "--run-name", "sft88-audio-ce-1s",
                "--model-dir", str(root / "qwen3.5-2b-mllm"),
                "--init-checkpoint", str(root / "init_ckpt"),
                "--reuse-t84-rounds", str(root / "colab_t88" / "audio_pool" / "rounds"),
                "--work-dir", str(root / "colab_work"),
                "--output-dir", str(root / "runs" / "v2b-2b-cpt77-sft88-audio-ce-1s"),
                "--vllm-python", vllm_py,
                "--py-ifeval", ifeval_py,
                "--no-offload-optimizer",
                "--fleurs-batch-size", "32",
                "--prep-root", str(root / "colab_t88" / "eval" / "prep"),
                "--fleurs-dir", str(root / "colab_t88" / "eval" / "fleurs"),
                "--candidates-per-prompt", "1",
                "--temperature", "1.0",
                "--top-p", "0.95",
                "--top-k", "20",
                "--presence-penalty", "1.5",
                "--max-tokens", "81920",
                "--lr", "5e-6",
                "--language-model-lr", "1e-6",
                "--warmup-steps", "10",
                "--max-steps", "100",
                "--batch-size", "4",
                "--save-every", "50",
                "--audio-timestamp-interval", "1.0",
                "--eval-optional", "mmau",
                "--dry-run",
            ])
            buf = io.StringIO()
            with contextlib.redirect_stdout(new_target = buf):
                plan = run_t88.run_pipeline(args = args)

            sample_cmd = plan["stages"]["2_sample_teacher"]
            self.assertEqual(sample_cmd[sample_cmd.index("--vllm-python") + 1], vllm_py)
            self.assertNotIn("--offload-optimizer", plan["stages"]["4_train_ce"])
            for key in ("makesense_ts", "speech_ifeval", "mmau"):
                cmd = plan["stages"]["5_eval_commands"][key]
                self.assertEqual(cmd[cmd.index("--vllm-python") + 1], vllm_py)
                self.assertEqual(cmd[cmd.index("--py-ifeval") + 1], ifeval_py)
            fleurs_cmd = plan["stages"]["5_eval_commands"]["fleurs_18"]
            self.assertEqual(fleurs_cmd[fleurs_cmd.index("--batch-size") + 1], "32")

    def test_cli_subcommands_pack_verify_unpack_and_incremental_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_root = root / "src"
            prep_root = src_root / "prep"
            bundle_dir = root / "bundles"
            colab_dest = root / "colab_dest"

            rounds_dir, _ = _build_synthetic_t84_rounds(src_root = src_root / "t84")
            mm_prepare.write_items(
                out_dir = prep_root / "ifeval",
                items = [{"id": "if_0", "media": {}, "q": {"prompt": "Hello."}, "answer": None, "meta": {}}],
                extra = {"limit": None},
            )

            # 1. CLI 分步打包 audio_pool 与 eval_mm，核验 checksums.json 合并保留两项
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(new_target = out_buf):
                rc1 = t88_bundle.main(argv = [
                    "pack",
                    "--out-dir", str(bundle_dir),
                    "--t84-rounds", str(rounds_dir),
                    "--only", "audio_pool",
                ])
            self.assertEqual(rc1, 0)

            out_buf2 = io.StringIO()
            with contextlib.redirect_stdout(new_target = out_buf2):
                rc2 = t88_bundle.main(argv = [
                    "pack",
                    "--out-dir", str(bundle_dir),
                    "--eval-prep-root", str(prep_root),
                    "--eval-benches", "ifeval",
                    "--only", "eval_mm",
                ])
            self.assertEqual(rc2, 0)

            cs_doc = json.loads(s = (bundle_dir / "checksums.json").read_text(encoding = "utf-8"))
            self.assertEqual(set(cs_doc["bundles"].keys()), {"audio_pool", "eval_mm"})

            # 2. 不带 --overwrite 重跑 pack 复用已有 tar
            out_reuse = io.StringIO()
            with contextlib.redirect_stdout(new_target = out_reuse):
                rc_reuse = t88_bundle.main(argv = [
                    "pack",
                    "--out-dir", str(bundle_dir),
                    "--t84-rounds", str(rounds_dir),
                    "--only", "audio_pool",
                ])
            self.assertEqual(rc_reuse, 0)
            self.assertTrue(json.loads(s = out_reuse.getvalue())["bundles"]["audio_pool"]["reused_existing"])

            # 3. 删源后通过 CLI 依次执行 verify-checksums -> unpack -> verify-local
            shutil.rmtree(path = src_root)
            for argv in (
                ["verify-checksums", "--src-dir", str(bundle_dir)],
                [
                    "unpack",
                    "--src-dir", str(bundle_dir),
                    "--dest", str(colab_dest),
                    "--verify-checksum",
                    "--verify-decode-samples", "4",
                ],
                [
                    "verify-local",
                    "--dest", str(colab_dest),
                    "--verify-decode-samples", "4",
                ],
            ):
                buf = io.StringIO()
                with contextlib.redirect_stdout(new_target = buf):
                    rc = t88_bundle.main(argv = argv)
                self.assertEqual(rc, 0)
                parsed = json.loads(s = buf.getvalue())
                self.assertIsInstance(parsed, dict)


class SetupT88ScriptTest(unittest.TestCase):
    """验证 pipeline/colab/setup_t88.sh 的权限、语法、CPU 节点跳过逻辑与轻量隔离边界。"""

    def test_setup_t88_script_permissions_syntax_and_cpu_guards(self):
        script_path = t88_bundle.REPO_ROOT / "pipeline" / "colab" / "setup_t88.sh"
        self.assertTrue(script_path.is_file(), msg = f"缺少脚本：{script_path}")

        mode = script_path.stat().st_mode
        self.assertTrue(bool(mode & stat.S_IXUSR), msg = "setup_t88.sh 必须具备可执行权限")
        self.assertTrue(os.access(path = script_path, mode = os.X_OK))

        syntax = subprocess.run(
            args = ["bash", "-n", str(script_path)],
            capture_output = True,
            text = True,
            check = False,
        )
        self.assertEqual(syntax.returncode, 0, msg = f"bash -n 语法检查失败：{syntax.stderr}")

        # 缺失必填环境变量 DRIVE_DIR 时应立即以非零退出并给出提示（不产生任何目录副作用）
        clean_env = {k: v for k, v in os.environ.items() if k != "DRIVE_DIR"}
        missing_drive = subprocess.run(
            args = ["bash", str(script_path)],
            env = clean_env,
            capture_output = True,
            text = True,
            check = False,
        )
        self.assertNotEqual(missing_drive.returncode, 0)
        self.assertIn("DRIVE_DIR", missing_drive.stderr)

        content = script_path.read_text(encoding = "utf-8")

        # 幂等标记、Python 3.13 轮子兼容、模型分词器与 #88 解包核验
        for required_token in (
            ".setup_t88",
            "uv venv --seed --python 3.13",
            "pipeline.tokenizer_fix",
            "pipeline.colab.t88_bundle unpack",
            "pipeline.colab.t88_bundle verify-local",
            "ready_paths",
        ):
            self.assertIn(required_token, content)

        # CPU 节点自动跳过 GPU 专用 packing wheels（位于实际安装与导入之前）
        for gpu_guard_token in (
            "SKIP_PACKING_WHEELS",
            "nvidia-smi",
            "packing",
            "flash_attn_2_cuda",
            "causal_conv1d_cuda",
        ):
            self.assertIn(gpu_guard_token, content)
        self.assertLess(
            content.index("! nvidia-smi"),
            content.index("import torch, causal_conv1d_cuda, flash_attn_2_cuda"),
        )

        # 原生 vLLM 虚拟环境（GPU 自动启用、CPU 默认跳过）与 Speech-IFEval / IFEval 规则打分依赖
        for native_vllm_token in (
            "INSTALL_VLLM",
            "INSTALL_EVAL_DEPS",
            "mllm-vllm",
            "wheels-vllm",
            "requirements-vllm.txt",
            "langdetect",
            "nltk>=3.9.1",
            "punkt_tab",
            "punkt",
            "$marks/vllm",
            "VLLM_PY=",
        ):
            self.assertIn(native_vllm_token, content)

        # 直接提取 setup_t88.sh 头部真实判定逻辑，在模拟 CPU / GPU 节点下核验 install_vllm 默认值与显式覆盖
        header_end = content.index('\nvenv="$work/envs/mllm-train"')
        header_code = content[:header_end] + '\necho "$install_vllm|$install_eval_deps"\n'
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin_cpu = Path(tmp) / "bin_cpu"
            fake_bin_gpu = Path(tmp) / "bin_gpu"
            fake_bin_cpu.mkdir()
            fake_bin_gpu.mkdir()
            for bin_dir, rc in ((fake_bin_cpu, 1), (fake_bin_gpu, 0)):
                smi = bin_dir / "nvidia-smi"
                smi.write_text(data = f"#!/usr/bin/env bash\nexit {rc}\n", encoding = "utf-8")
                smi.chmod(mode = 0o755)

            base_env = {"DRIVE_DIR": str(Path(tmp) / "drive"), "WORK_DIR": str(Path(tmp) / "work")}
            res_cpu = subprocess.run(
                args = ["bash", "-c", header_code],
                env = {**base_env, "PATH": f"{fake_bin_cpu}:/usr/bin:/bin"},
                capture_output = True,
                text = True,
                check = True,
            )
            res_gpu = subprocess.run(
                args = ["bash", "-c", header_code],
                env = {**base_env, "PATH": f"{fake_bin_gpu}:/usr/bin:/bin"},
                capture_output = True,
                text = True,
                check = True,
            )
            res_override = subprocess.run(
                args = ["bash", "-c", header_code],
                env = {
                    **base_env,
                    "PATH": f"{fake_bin_gpu}:/usr/bin:/bin",
                    "INSTALL_VLLM": "0",
                    "INSTALL_EVAL_DEPS": "0",
                },
                capture_output = True,
                text = True,
                check = True,
            )
            self.assertEqual(res_cpu.stdout.strip(), "0|1")
            self.assertEqual(res_gpu.stdout.strip(), "1|1")
            self.assertEqual(res_override.stdout.strip(), "0|0")

        # 绝不依赖 DATASET，也不解包历史 v2b / noise / replay 大包
        for forbidden_token in (
            "DATASET",
            "noise-v2.tar",
            "replay-noloop",
            "fleurs-dev.tar",
            "manifest-v2b.jsonl",
        ):
            self.assertNotIn(forbidden_token, content)


if __name__ == "__main__":
    unittest.main()
