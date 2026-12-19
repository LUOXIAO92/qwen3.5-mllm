"""任务 #85 全模态数据集打包、Colab 解包路径重写与六模态 AutoProcessor 端到端核验单元测试：
CUDA_VISIBLE_DEVICES="" python -m unittest pipeline.colab.tests.test_t85_bundle
"""

from __future__ import annotations

import io
import json
import os
import shutil
import stat
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from pipeline.colab import t85_bundle
from pipeline.eval import mm_media
from pipeline.opd.store import read_jsonl, write_jsonl
from pipeline.train.data import SAMPLING_RATE
from pipeline.train.tests.test_offload import MODEL_DIR


def _sine_wave(seconds: float = 1.6, freq: float = 320.0) -> np.ndarray:
    samples = int(round(number = seconds * SAMPLING_RATE))
    timeline = np.arange(samples, dtype = np.float32) / float(SAMPLING_RATE)
    return (0.15 * np.sin(2.0 * np.pi * freq * timeline)).astype(np.float32)


def _write_flac(path: Path, seconds: float = 1.6, freq: float = 320.0) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    mm_media.write_waveform(
        wave = _sine_wave(seconds = seconds, freq = freq),
        sample_rate = SAMPLING_RATE,
        out_path = path,
    )
    return path


def _write_png(path: Path, width: int = 112, height: int = 112) -> Path:
    path.parent.mkdir(parents = True, exist_ok = True)
    arr = np.zeros(shape = (height, width, 3), dtype = np.uint8)
    arr[:, :, 0] = 90
    arr[:, :, 1] = 160
    Image.fromarray(obj = arr, mode = "RGB").save(fp = path)
    return path


def _write_silent_video_npy(path: Path, num_frames: int = 4, height: int = 128, width: int = 128) -> dict:
    path.parent.mkdir(parents = True, exist_ok = True)
    frames = np.full(shape = (num_frames, height, width, 3), fill_value = 64, dtype = np.uint8)
    np.save(file = path, arr = frames)
    indices = [0, 8, 16, 24][:num_frames]
    return {
        "total_num_frames": 32,
        "fps": 16.0,
        "duration": 2.0,
        "source_height": height,
        "source_width": width,
        "height": height,
        "width": width,
        "frames_indices": indices,
        "tokens": mm_media.video_tokens(frame_count = num_frames, height = height, width = width),
    }


def _write_prepared_av_triplet(
    stem_dir: Path,
    stem_name: str,
    fake_host_prefix: str = "/mnt/virtualDisk/fake_host_check",
) -> dict:
    stem_dir.mkdir(parents = True, exist_ok = True)
    frames_path = stem_dir / f"{stem_name}.frames.npy"
    audio_path = stem_dir / f"{stem_name}.audio.npy"
    meta_path = stem_dir / f"{stem_name}.json"

    frames = np.full(shape = (4, 128, 128, 3), fill_value = 120, dtype = np.uint8)
    np.save(file = frames_path, arr = frames)
    wave = _sine_wave(seconds = 2.2, freq = 280.0)
    np.save(file = audio_path, arr = wave)

    meta = {
        "total_num_frames": 44,
        "fps": 20.0,
        "duration": 2.2,
        "source_height": 128,
        "source_width": 128,
        "height": 128,
        "width": 128,
        "frames_indices": [0, 14, 28, 42],
        "video_timestamps": [0.0, 0.7, 1.4, 2.1],
        "audio_start_seconds": 0.0,
        "audio_samples": int(wave.shape[0]),
        "frames": str(frames_path),
        "audio": str(audio_path),
        "sampled_fps": 2.0,
        "av_tokens": 128,
        "legacy_host_note": f"{fake_host_prefix}/should_be_stripped",
    }
    meta_path.write_text(
        data = json.dumps(obj = meta, ensure_ascii = False, indent = 2) + "\n",
        encoding = "utf-8",
    )
    return {
        "frames": str(frames_path),
        "audio": str(audio_path),
        "meta": str(meta_path),
    }


def _build_synthetic_t85_fixture(root: Path) -> dict[str, Path]:
    """在临时目录构造覆盖全部 6 种训练/评测模式的微型 #85 数据源（故意植入宿主绝对路径字段）。"""
    t85_root = root / "T85"
    media_dir = root / "src_media"

    flac_chat = _write_flac(path = media_dir / "tts" / "chat_01.flac", seconds = 1.6)
    flac_cpt = _write_flac(path = media_dir / "cpt" / "cpt_01.flac", seconds = 1.8, freq = 400.0)
    flac_eval_audio = _write_flac(path = media_dir / "tts" / "eval_audio_01.flac", seconds = 1.5)
    flac_t88_eval = _write_flac(path = media_dir / "t88" / "t88_eval_01.flac", seconds = 1.4)
    probe_tts_dir = root / "t88_tts" / "qwen3_out"
    _write_flac(path = probe_tts_dir / "probe_asmr_01.flac", seconds = 1.7, freq = 240.0)

    av_train_prep = _write_prepared_av_triplet(stem_dir = media_dir / "av_train", stem_name = "yt_fr_01")
    av_eval_prep = _write_prepared_av_triplet(stem_dir = media_dir / "av_eval", stem_name = "yt_de_01")
    av_180_prep = _write_prepared_av_triplet(stem_dir = media_dir / "av_180", stem_name = "eval_av_zh_01")

    opd_img = _write_png(path = media_dir / "opd_img" / "img_01.png", width = 112, height = 112)
    opd_vid = media_dir / "opd_vid" / "vid_01.npy"
    opd_vid_meta = _write_silent_video_npy(path = opd_vid)

    # 故意交错排列 audio -> av -> cpt，验证增量解包后仍按原始 _split_index 精确还原顺序
    train_rows = [
        {
            "sample_id": "syn-audio-chat-01",
            "modality": "audio",
            "pool": 2,
            "subpool_tag": "pool2_tts_paralinguistic",
            "prompt_format": "chat",
            "thinking": True,
            "lang": "zh",
            "audio_path": str(flac_chat),
            "host_debug_dir": "/mnt/virtualDisk/data/T85/debug_tmp",
            "student_content": [
                {"type": "audio", "path": str(flac_chat), "duration": 1.6},
                {"type": "text", "text": "说话人的语气有什么特点？"},
            ],
            "gen_ids": [151667, 100, 101, 151668, 200, 201, 151645],
        },
        {
            "sample_id": "syn-av-chat-01",
            "modality": "av",
            "pool": 4,
            "subpool_tag": "pool4_multilingual_av",
            "prompt_format": "chat",
            "thinking": False,
            "lang": "fr",
            "source_dir": "/mnt/f/models/qwen3.5-asr/dataset/video/youtube/fr",
            "student_content": [
                {
                    "type": "av",
                    "path": "/mnt/f/models/qwen3.5-asr/dataset/video/youtube/fr/yt_fr_01.mp4",
                    "prep": av_train_prep,
                },
                {"type": "text", "text": "Résumez brièvement cette vidéo."},
            ],
            "gen_ids": [301, 302, 303, 151645],
        },
        {
            "sample_id": "syn-audio-cpt-01",
            "modality": "audio",
            "pool": "cpt",
            "subpool_tag": "cpt_18lang",
            "prompt_format": "cpt",
            "thinking": False,
            "lang": "en",
            "audio_path": str(flac_cpt),
            "student_content": [
                {"type": "audio", "path": str(flac_cpt), "duration": 1.8},
            ],
            "gen_ids": [401, 402, 403, 151643],
        },
    ]

    eval_rows = [
        {
            "sample_id": "syn-eval-audio-01",
            "modality": "audio",
            "pool": 2,
            "subpool_tag": "pool2_tts_paralinguistic",
            "prompt_format": "chat",
            "thinking": False,
            "lang": "ja",
            "student_content": [
                {"type": "audio", "path": str(flac_eval_audio), "duration": 1.5},
                {"type": "text", "text": "話し手の感情を答えてください。"},
            ],
            "gen_ids": [501, 502, 151645],
        },
        {
            "sample_id": "syn-eval-av-01",
            "modality": "av",
            "pool": 4,
            "subpool_tag": "pool4_multilingual_av",
            "prompt_format": "chat",
            "thinking": True,
            "lang": "de",
            "student_content": [
                {
                    "type": "av",
                    "path": "/mnt/f/models/qwen3.5-asr/dataset/video/youtube/de/yt_de_01.mp4",
                    "prep": av_eval_prep,
                },
                {"type": "text", "text": "Worum geht es in diesem Abschnitt?"},
            ],
            "gen_ids": [151667, 601, 151668, 602, 151645],
        },
    ]

    opd_rows = [
        {
            "sample_id": "syn-opd-text-01",
            "modality": "text",
            "pool": 1,
            "source_kind": "stem",
            "thinking": True,
            "lang": "en",
            "system": "You are a concise math tutor.",
            "teacher_system": "You are a concise math tutor.",
            "student_content": [{"type": "text", "text": "Compute 17 * 19."}],
            "teacher_content": [{"type": "text", "text": "Compute 17 * 19."}],
        },
        {
            "sample_id": "syn-opd-img-01",
            "modality": "image",
            "pool": 3,
            "source_kind": "vision_qa",
            "thinking": False,
            "lang": "zh",
            "image_path": str(opd_img),
            "student_content": [
                {"type": "image", "path": str(opd_img), "tokens": 16},
                {"type": "text", "text": "这张图的主色调是什么？"},
            ],
            "teacher_content": [
                {"type": "image", "path": str(opd_img), "tokens": 16},
                {"type": "text", "text": "这张图的主色调是什么？"},
            ],
        },
        {
            "sample_id": "syn-opd-vid-01",
            "modality": "video",
            "pool": 3,
            "source_kind": "silent_video",
            "thinking": True,
            "lang": "en",
            "video_frames": str(opd_vid),
            "source_dir": "/home/luoxiao/workspace/tmp_video_src",
            "student_content": [
                {"type": "video", "frames": str(opd_vid), "meta": opd_vid_meta},
                {"type": "text", "text": "Describe the motion in this clip."},
            ],
            "teacher_content": [
                {"type": "video", "frames": str(opd_vid), "meta": opd_vid_meta},
                {"type": "text", "text": "Describe the motion in this clip."},
            ],
        },
    ]

    eval_av_180_rows = [
        {
            "sample_id": "syn-av180-zh-01",
            "modality": "av",
            "pool": 4,
            "eval_slice": "in_domain_cjk",
            "lang": "zh",
            "av_source_path": "/mnt/f/models/qwen3.5-asr/dataset/video/clips/zh_01.mp4",
            "audio_path": "/mnt/virtualDisk/data/T84/media/eval_av_180/zh_01.flac",
            "video_frames": av_180_prep["frames"],
            "av_prep": av_180_prep,
            "av_tokens": 128,
            "question": "这段视频讲了什么？",
            "transcript": "今天介绍多模态时间锚点的设计。",
            "student_content": [
                {
                    "type": "av",
                    "path": "/mnt/f/models/qwen3.5-asr/dataset/video/clips/zh_01.mp4",
                    "prep": av_180_prep,
                },
                {"type": "text", "text": "这段视频讲了什么？"},
            ],
            "teacher_content": [
                {"type": "video", "frames": av_180_prep["frames"], "meta": opd_vid_meta},
                {"type": "text", "text": "画面与你听到的内容：今天介绍多模态时间锚点的设计。"},
            ],
        },
    ]

    t88_eval_42_rows = [
        {
            "sample_id": "syn-t88-eval42-01",
            "modality": "audio",
            "pool": 2,
            "prompt_format": "chat",
            "thinking": False,
            "lang": "en",
            "student_content": [
                {"type": "audio", "path": str(flac_t88_eval), "duration": 1.4},
                {"type": "text", "text": "Summarize the spoken sentence."},
            ],
            "gen_ids": [701, 702, 151645],
        },
    ]

    probe_13_items = [
        {
            "sample_id": "probe_asmr_01",
            "lang": "zh",
            "category": "asmr_whisper",
            "script": "放轻松，慢慢深呼吸。",
            "question": "说话人采用了什么样的发声方式？",
            "acoustic_desc": "温柔轻声耳语。",
            "outputs": {"old_host_run": "/home/luoxiao/workspace/old_log"},
        },
    ]

    train_p = t85_root / "final_dataset" / "replay_train" / "rollout.jsonl"
    eval_p = t85_root / "final_dataset" / "replay_eval" / "rollout.jsonl"
    opd_p = t85_root / "opd_pools" / "opd_all_built.jsonl"
    av180_p = root / "eval_av_180.jsonl"
    ev42_p = root / "t88_eval_42.jsonl"
    probe_p = root / "paralinguistic_unseen_probe.json"

    write_jsonl(path = train_p, rows = train_rows)
    write_jsonl(path = eval_p, rows = eval_rows)
    write_jsonl(path = opd_p, rows = opd_rows)
    write_jsonl(path = av180_p, rows = eval_av_180_rows)
    write_jsonl(path = ev42_p, rows = t88_eval_42_rows)
    probe_p.parent.mkdir(parents = True, exist_ok = True)
    probe_p.write_text(
        data = json.dumps(obj = probe_13_items, ensure_ascii = False, indent = 2) + "\n",
        encoding = "utf-8",
    )

    return {
        "t85_root": t85_root,
        "eval_av_180": av180_p,
        "t88_eval_42": ev42_p,
        "t88_probe_13": probe_p,
        "t88_probe_audio_dir": root / "t88_tts",
    }


class T85BundleRoundTripTest(unittest.TestCase):
    def test_full_pack_delete_source_unpack_and_6mode_processor_verify(self) -> None:
        with tempfile.TemporaryDirectory(prefix = "t85_bundle_ut_") as tmp:
            tmp_root = Path(tmp)
            src_root = tmp_root / "source"
            bundle_dir = tmp_root / "bundles"
            colab_dest = tmp_root / "colab_t85"

            paths = _build_synthetic_t85_fixture(root = src_root)
            pack_summary = t85_bundle.run_pack(
                out_dir = bundle_dir,
                t85_root = paths["t85_root"],
                eval_av_180 = paths["eval_av_180"],
                t88_eval_42 = paths["t88_eval_42"],
                t88_probe_13 = paths["t88_probe_13"],
                t88_probe_audio_dir = paths["t88_probe_audio_dir"],
                pigz_threads = 2,
            )
            self.assertEqual(
                set(pack_summary["bundle_keys"]),
                {"ce_audio", "ce_av", "opd_pool", "eval_av_180"},
            )
            self.assertTrue((bundle_dir / "checksums.json").is_file())
            self.assertTrue((bundle_dir / "bundle_summary.json").is_file())

            # 彻底删除源目录，模拟在与宿主机完全隔离的 Colab 本地磁盘上解包
            shutil.rmtree(path = src_root)
            self.assertFalse(src_root.exists())

            # 先做增量解包（ce_audio -> ce_av -> 其余），验证 _split_index 合并顺序与幂等性
            t85_bundle.run_unpack(
                src_dir = bundle_dir,
                dest = colab_dest,
                only = ["ce_audio"],
                verify_checksum = True,
                verify_decode_samples = 4,
            )
            partial_train = read_jsonl(
                path = colab_dest / "final_dataset" / "replay_train" / "rollout.jsonl",
            )
            self.assertEqual(
                [r["sample_id"] for r in partial_train],
                ["syn-audio-chat-01", "syn-audio-cpt-01"],
            )

            model_copy = tmp_root / "model_copy"
            if Path(MODEL_DIR).is_dir():
                shutil.copytree(src = MODEL_DIR, dst = model_copy)
                sync_dir: Path | None = model_copy
            else:
                sync_dir = None

            unpack_summary = t85_bundle.run_unpack(
                src_dir = bundle_dir,
                dest = colab_dest,
                verify_checksum = True,
                sync_model_dir = sync_dir,
                verify_decode_samples = 4,
            )
            self.assertTrue(unpack_summary["verified_checksums"])

            full_train = read_jsonl(
                path = colab_dest / "final_dataset" / "replay_train" / "rollout.jsonl",
            )
            self.assertEqual(
                [r["sample_id"] for r in full_train],
                ["syn-audio-chat-01", "syn-av-chat-01", "syn-audio-cpt-01"],
            )
            for row in full_train:
                self.assertNotIn("_split_index", row)

            verify_report = t85_bundle.run_verify_local(
                dest = colab_dest,
                model_dir = sync_dir,
                verify_decode_samples = 4,
                audio_timestamp_interval = 1.0,
            )
            self.assertTrue(verify_report["all_ok"])
            if sync_dir is not None:
                smoke = verify_report["processor_forward_smoke"]
                self.assertEqual(
                    set(smoke.keys()),
                    {"audio_chat", "audio_cpt", "av_chat", "opd_text", "opd_image", "opd_video"},
                )
                self.assertTrue(smoke["audio_chat"]["has_anchor"])
                self.assertTrue(smoke["audio_cpt"]["has_anchor"])
                self.assertTrue(smoke["av_chat"]["has_anchor"])
                self.assertTrue(smoke["opd_text"]["same_input_verified"])
                self.assertTrue(smoke["opd_image"]["same_input_verified"])
                self.assertTrue(smoke["opd_video"]["same_input_verified"])

    def test_invariant_guards_checksum_tamper_and_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory(prefix = "t85_bundle_guard_") as tmp:
            tmp_root = Path(tmp)
            src_root = tmp_root / "source"
            paths = _build_synthetic_t85_fixture(root = src_root)

            # 1. 拒绝携带 teacher_top32 的 CE 样本
            bad_train = paths["t85_root"] / "final_dataset" / "replay_train" / "rollout.jsonl"
            rows = read_jsonl(path = bad_train)
            rows[0]["teacher_top32_ids"] = [[1, 2, 3]]
            write_jsonl(path = bad_train, rows = rows)
            with self.assertRaises(ValueError):
                t85_bundle.run_pack(
                    out_dir = tmp_root / "bad_ce_out",
                    t85_root = paths["t85_root"],
                    only = ["ce_audio"],
                )
            rows[0].pop("teacher_top32_ids")
            write_jsonl(path = bad_train, rows = rows)

            # 2. 拒绝违反 x_T = x_S 或含 agent 的 OPD 样本
            bad_opd = paths["t85_root"] / "opd_pools" / "opd_all_built.jsonl"
            opd_rows = read_jsonl(path = bad_opd)
            opd_rows[0]["teacher_content"] = [{"type": "text", "text": "Privileged cheat!"}]
            write_jsonl(path = bad_opd, rows = opd_rows)
            with self.assertRaises(ValueError):
                t85_bundle.run_pack(
                    out_dir = tmp_root / "bad_opd_out",
                    t85_root = paths["t85_root"],
                    only = ["opd_pool"],
                )

            # 3. 篡改压缩包字节必须触发 verify_checksums 报错
            opd_rows[0]["teacher_content"] = list(opd_rows[0]["student_content"])
            write_jsonl(path = bad_opd, rows = opd_rows)
            good_out = tmp_root / "good_out"
            t85_bundle.run_pack(
                out_dir = good_out,
                t85_root = paths["t85_root"],
                only = ["opd_pool"],
                pigz_threads = 2,
            )
            cs_ok = t85_bundle.verify_checksums(src_dir = good_out, only = ["opd_pool"])
            self.assertTrue(cs_ok["all_ok"])

            tar_file = good_out / "t85-opd-pool.tar.gz"
            with open(file = tar_file, mode = "ab") as handle:
                handle.write(b"tamper")
            with self.assertRaises(ValueError):
                t85_bundle.verify_checksums(src_dir = good_out, only = ["opd_pool"])

            # 4. 路径穿越压缩包必须被 _safe_extract_tar_gz 拦截且不落盘
            evil_tar = tmp_root / "evil.tar.gz"
            with tarfile.open(name = evil_tar, mode = "w:gz") as archive:
                payload = b"pwn"
                info = tarfile.TarInfo(name = "../escaped.txt")
                info.size = len(payload)
                info.mode = 0o644
                archive.addfile(tarinfo = info, fileobj = io.BytesIO(initial_bytes = payload))
            extract_dest = tmp_root / "safe_dest"
            with self.assertRaises(ValueError):
                t85_bundle._safe_extract_tar_gz(tar_path = evil_tar, dest = extract_dest)
            self.assertFalse((tmp_root / "escaped.txt").exists())


class SetupT85ScriptTest(unittest.TestCase):
    def test_setup_t85_shell_script_syntax_and_guards(self) -> None:
        script = t85_bundle.REPO_ROOT / "pipeline" / "colab" / "setup_t85.sh"
        self.assertTrue(script.is_file())
        mode = script.stat().st_mode
        self.assertTrue(bool(mode & stat.S_IXUSR), msg = "setup_t85.sh 必须具有可执行权限")

        syntax = subprocess.run(
            args = ["bash", "-n", str(script)],
            capture_output = True,
            text = True,
            check = False,
        )
        self.assertEqual(syntax.returncode, 0, msg = syntax.stderr)

        env = {k: v for k, v in os.environ.items() if k != "DRIVE_DIR"}
        missing_drive = subprocess.run(
            args = ["bash", str(script)],
            env = env,
            capture_output = True,
            text = True,
            check = False,
        )
        self.assertNotEqual(missing_drive.returncode, 0)
        self.assertIn("DRIVE_DIR", missing_drive.stderr)

        content = script.read_text(encoding = "utf-8")
        for forbidden in ("noise-v2.tar", "replay-noloop", "$DATASET"):
            self.assertNotIn(forbidden, content)


if __name__ == "__main__":
    unittest.main()
