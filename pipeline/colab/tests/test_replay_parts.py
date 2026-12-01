"""压缩包分批上传与取回（pipeline/colab/replay_parts.py）的单元测试：python -m unittest pipeline.colab.tests.test_replay_parts

只在 CPU 上运行，Drive 用临时目录代替，需要命令行的 zstd：

- RoundTripTest：登记后 .jsonl 与 .pkl 被改写，压缩包中是登记时的副本；只登记新的或变过的文件，删掉的文件记在 deleted 中；
  只有 done 变化的任务不写压缩包；取回得到最终的文件，删掉的文件不再出现；本地已有、内容相同的文件不重新解压；
  没有登记表时编号接在 manifest 中已有的压缩包之后。
- FailureTest：登记以后二进制文件被改过时任务失败、留在队列中，不留下 .tmp，不写 manifest；压缩包损坏或成员不符时核对报错；
  另一个进程正在上传时直接返回；manifest 中已有同一个任务写的压缩包时不重写。
- CliTest：manifest 没有完成时 restore 退出码为 3、什么都不做，完成后取回全部文件。
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.colab import replay_parts

REPO = Path(__file__).resolve().parents[3]
HAS_ZSTD = shutil.which("zstd") is not None


def silent(line):
    pass


def tree(root):
    """root 下全部文件的内容 {相对路径: 字节}。"""
    root = Path(root)
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob(pattern = "*")) if path.is_file()}


@unittest.skipUnless(HAS_ZSTD, "需要命令行的 zstd")
class PartsCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.root = base / "dataset"
        self.uploads = base / "local" / "uploads"
        self.parts = base / "drive" / "parts"
        self.rng = np.random.default_rng(seed = 0)
        self.raw = self.root / "g" / "train" / "raw"
        self.raw.mkdir(parents = True)
        self.binary = "g/train/raw/shard-00001.ids.i32"
        self.index = "g/train/raw/shard-00001.jsonl"
        self.runs = "g/train/raw/runs-topup1.jsonl"
        self.inflight = "g/train/raw/inflight-topup1.pkl"
        self.rng.integers(low = 0, high = 5000, size = 50_000).astype(np.int32).tofile(self.root / self.binary)
        (self.root / self.index).write_text(data = '{"sample_id": "a"}\n', encoding = "utf-8")
        (self.root / self.runs).write_text(data = '{"run": 1}\n', encoding = "utf-8")
        (self.root / self.inflight).write_bytes(data = b"in flight 1")
        self.paths = [self.binary, self.index, self.runs, self.inflight]

    def tearDown(self):
        self.tmp.cleanup()

    def enqueue(self, paths = None, done = (), final = False):
        return replay_parts.enqueue(
            uploads = self.uploads,
            root = self.root,
            paths = self.paths if paths is None else paths,
            done = list(done),
            final = final,
            parts_dir = self.parts,
        )

    def process(self, **kwargs):
        return replay_parts.process_queue(uploads = self.uploads, parts_dir = self.parts, log = silent, **kwargs)

    def manifest(self):
        return replay_parts.read_json(path = self.parts / replay_parts.MANIFEST)


class RoundTripTest(PartsCase):
    def test_snapshot_changes_and_restore(self):
        first = self.enqueue(done = ["generate"])
        self.assertEqual([item["path"] for item in first["files"]], sorted(self.paths))
        enqueued = tree(root = self.root)
        # 下一段开始后追加运行记录、重写在途样本：压缩包中仍是登记时的样子
        with open(file = self.root / self.runs, mode = "a", encoding = "utf-8") as handle:
            handle.write('{"run": 2}\n')
        (self.root / self.inflight).write_bytes(data = b"in flight 2, longer")
        self.assertEqual(self.process(), 0)
        self.assertEqual(sorted(path.name for path in self.parts.iterdir()), ["manifest.json", "part-00000.tar.zst"])
        manifest = self.manifest()
        self.assertEqual(manifest, replay_parts.read_json(path = self.uploads / replay_parts.MANIFEST))
        self.assertEqual(manifest["done"], ["generate"])
        self.assertFalse(manifest["complete"])
        self.assertEqual({path: size for path, (size, _) in manifest["parts"][0]["files"].items()}, {path: len(enqueued[path]) for path in self.paths})
        self.assertEqual(replay_parts.pending_jobs(uploads = self.uploads), [])
        self.assertFalse((self.uploads / "snap" / "job-00000").exists())
        # 只登记变过的文件；删掉的文件记在 deleted 中
        (self.root / self.inflight).unlink()
        second = self.enqueue(done = ["generate"])
        self.assertEqual([item["path"] for item in second["files"]], [self.runs])
        self.assertEqual(second["deleted"], [self.inflight])
        self.assertIsNone(self.enqueue(done = ["generate"]))
        self.assertEqual(self.process(), 0)
        # 只有 done 变了：不写压缩包，只更新 manifest
        third = self.enqueue(done = ["generate", "finalize"], final = True)
        self.assertEqual((third["files"], third["deleted"]), ([], []))
        self.assertEqual(self.process(), 0)
        manifest = self.manifest()
        self.assertEqual(manifest["done"], ["generate", "finalize"])
        self.assertTrue(manifest["complete"])
        self.assertEqual([entry["name"] for entry in manifest["parts"]], ["part-00000.tar.zst", "part-00001.tar.zst"])
        self.assertEqual(manifest["parts"][1]["deleted"], [self.inflight])
        self.assertEqual(sorted(path.name for path in self.parts.iterdir()), ["manifest.json", "part-00000.tar.zst", "part-00001.tar.zst"])
        # 取回到新的根目录：最终的文件逐字节相同，删掉的在途样本不出现
        other = Path(self.tmp.name) / "other"
        files, deleted = replay_parts.restore(parts_dir = self.parts, root = other, log = silent)
        self.assertEqual(tree(root = other), tree(root = self.root))
        self.assertEqual(deleted, {self.inflight})
        self.assertEqual(set(files), {self.binary, self.index, self.runs})
        self.assertEqual(files[self.runs][0], "part-00001.tar.zst")

    def test_restore_keeps_identical_files(self):
        self.enqueue()
        self.assertEqual(self.process(), 0)
        other = Path(self.tmp.name) / "other"
        (other / "g" / "train" / "raw").mkdir(parents = True)
        shutil.copy2(src = self.root / self.binary, dst = other / self.binary)
        (other / self.runs).write_text(data = '{"run": 0}\n', encoding = "utf-8")
        (other / self.inflight).write_bytes(data = b"stale")
        inode = (other / self.binary).stat().st_ino
        replay_parts.restore(parts_dir = self.parts, root = other, log = silent)
        self.assertEqual((other / self.binary).stat().st_ino, inode)
        self.assertEqual(tree(root = other), tree(root = self.root))

    def test_numbers_continue_after_drive_parts(self):
        self.enqueue()
        with open(file = self.root / self.runs, mode = "a", encoding = "utf-8") as handle:
            handle.write('{"run": 2}\n')
        self.enqueue(done = ["x"])
        self.assertEqual(self.process(), 0)
        self.assertEqual(len(self.manifest()["parts"]), 2)
        # 新的会话：本地的上传目录没有了，编号接在 Drive 上已有的压缩包之后
        shutil.rmtree(path = self.uploads)
        job = self.enqueue(done = ["x", "y"])
        self.assertEqual(job["number"], 2)
        self.assertEqual(job["name"], "part-00002.tar.zst")


class FailureTest(PartsCase):
    def test_changed_binary_stays_queued(self):
        self.enqueue()
        with open(file = self.root / self.binary, mode = "ab") as handle:
            handle.write(b"1234")
        self.assertEqual(self.process(attempts = 2, waits = (0,)), 1)
        self.assertEqual(len(replay_parts.pending_jobs(uploads = self.uploads)), 1)
        self.assertEqual(list(self.parts.iterdir()) if self.parts.exists() else [], [])
        self.assertFalse((self.uploads / replay_parts.MANIFEST).exists())

    def test_verify_detects_damage(self):
        job = self.enqueue()
        target = Path(self.tmp.name) / "part.tar.zst"
        members = replay_parts.write_part(job = job, target = target)
        replay_parts.verify_part(path = target, members = members)
        wrong = dict(members)
        wrong[self.runs] = [members[self.runs][0], "0" * 64]
        with self.assertRaises(RuntimeError):
            replay_parts.verify_part(path = target, members = wrong)
        data = bytearray(target.read_bytes())
        data[len(data) // 2] ^= 0xFF
        target.write_bytes(data = bytes(data))
        with self.assertRaises(Exception):
            replay_parts.verify_part(path = target, members = members)

    def test_busy_lock(self):
        self.enqueue()
        with replay_parts.file_lock(path = self.uploads / "uploader.lock", blocking = False) as acquired:
            self.assertTrue(acquired)
            self.assertEqual(self.process(), 2)
        self.assertEqual(len(replay_parts.pending_jobs(uploads = self.uploads)), 1)
        self.assertEqual(self.process(), 0)

    def test_job_already_in_manifest(self):
        job = self.enqueue()
        self.assertEqual(self.process(), 0)
        # 上次写完、登记进 manifest 之后、移出队列之前停下：同一个任务回到队列，不重写压缩包
        os.replace(src = self.uploads / "done" / "job-00000.json", dst = self.uploads / "queue" / "job-00000.json")
        part = self.parts / job["name"]
        mtime = part.stat().st_mtime_ns
        self.assertEqual(self.process(), 0)
        self.assertEqual(part.stat().st_mtime_ns, mtime)
        self.assertEqual(len(self.manifest()["parts"]), 1)


class CliTest(PartsCase):
    def run_restore(self, root):
        return subprocess.run(
            args = [sys.executable, "-m", "pipeline.colab.replay_parts", "restore", "--parts-dir", str(self.parts), "--root", str(root)],
            cwd = REPO,
            capture_output = True,
            text = True,
            check = False,
        )

    def test_restore_only_when_complete(self):
        self.enqueue(done = ["generate"])
        self.assertEqual(self.process(), 0)
        other = Path(self.tmp.name) / "other"
        result = self.run_restore(root = other)
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertFalse(other.exists())
        self.enqueue(done = ["generate", "reader"], final = True)
        self.assertEqual(self.process(), 0)
        result = self.run_restore(root = other)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(tree(root = other), tree(root = self.root))


if __name__ == "__main__":
    unittest.main()
