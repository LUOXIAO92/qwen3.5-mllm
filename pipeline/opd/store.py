"""OPD 与 DPO 训练数据的分片读写（任务 #83）。

目录布局：
- trajectories.jsonl + raw/shard-<编号>.ids.i32：干净轨迹 y^+（原始生成 token ID，不重分词）
- teacher/shard-<编号>.{top_ids.i32, top_lp.f16, lse.f32, lp.f32}：特权教师 Top-32 分布（与 replay/teacher.py 兼容）
- dpo_pairs.jsonl + dpo/shard-<编号>.{ids.i32, lp.f32}：抗重复 DPO 正负轨迹 token ID 与参考对数概率
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.replay.teacher import TOP as DEFAULT_TEACHER_TOP
from pipeline.replay.teacher import teacher_paths


def teacher_suffixes_for_k(top_k: int = DEFAULT_TEACHER_TOP) -> dict:
    """按指定的 Top-K 宽度生成 teacher 分片文件后缀与数据类型描述（兼容 Top-32 与 Top-64）。"""
    width = int(top_k)
    if width <= 0:
        raise ValueError(f"top_k 必须为正整数，实际为 {top_k}")
    return {
        "top_ids": (".top_ids.i32", np.int32, width),
        "top_lp": (".top_lp.f16", np.float16, width),
        "lse": (".lse.f32", np.float32, 1),
        "lp": (".lp.f32", np.float32, 1),
    }


def write_jsonl(path: Path, rows: list) -> None:
    """以 UTF-8 原子写出 JSONL 文件。"""
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    temporary = path.with_name(path.name + ".tmp")
    text = "\n".join(json.dumps(obj = row, ensure_ascii = False) for row in rows)
    if text:
        text += "\n"
    temporary.write_text(data = text, encoding = "utf-8")
    temporary.replace(target = path)


def read_jsonl(path: Path) -> list:
    """读取 JSONL 文件为字典列表。"""
    path = Path(path)
    if not path.exists():
        return []
    with open(file = path, mode = "r", encoding = "utf-8") as handle:
        return [json.loads(s = line) for line in handle if line.strip()]


def ids_shard_path(directory: Path, shard: int) -> Path:
    return Path(directory) / f"shard-{int(shard):05d}.ids.i32"


def lp_shard_path(directory: Path, shard: int) -> Path:
    return Path(directory) / f"shard-{int(shard):05d}.lp.f32"


class ArrayShardWriter:
    """把一维 int32/float32 片段依次追加写入二进制分片，返回 (shard, offset, length)。"""

    def __init__(self, directory: Path, suffix: str, dtype):
        self.directory = Path(directory)
        self.directory.mkdir(parents = True, exist_ok = True)
        self.suffix = suffix
        self.dtype = np.dtype(dtype)
        self.shard = 0
        self.offset = 0
        self.path = self.directory / f"shard-{self.shard:05d}{self.suffix}"
        self.handle = open(file = self.path, mode = "wb")

    def append(self, values) -> tuple:
        array = np.asarray(a = values, dtype = self.dtype).ravel()
        start = self.offset
        length = int(array.shape[0])
        if length > 0:
            self.handle.write(array.tobytes())
            self.offset += length
        return self.shard, start, length

    def close(self) -> None:
        if self.handle is not None:
            self.handle.flush()
            self.handle.close()
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class MemmapReader:
    """按 shard 内存映射读取 ids.i32、lp.f32 与 teacher/ 的四个数组。"""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._raw = {}
        self._dpo_ids = {}
        self._dpo_lp = {}
        self._teacher = {}

    def raw_ids(self, shard: int, offset: int, length: int) -> list:
        shard = int(shard)
        if shard not in self._raw:
            path = ids_shard_path(directory = self.root / "raw", shard = shard)
            self._raw[shard] = np.memmap(filename = path, dtype = np.int32, mode = "r")
        return self._raw[shard][int(offset): int(offset) + int(length)].tolist()

    def _detect_teacher_top_k(self, teacher_dir: Path, shard: int) -> int:
        meta_path = teacher_dir / "meta.json"
        if meta_path.is_file():
            meta = json.loads(s = meta_path.read_text(encoding = "utf-8"))
            if isinstance(meta, dict) and meta.get("top_k") is not None:
                return int(meta["top_k"])
        paths = teacher_paths(teacher_dir = teacher_dir, number = shard)
        lse_tokens = paths["lse"].stat().st_size // 4
        if lse_tokens > 0:
            return int((paths["top_ids"].stat().st_size // 4) // lse_tokens)
        return int(DEFAULT_TEACHER_TOP)

    def teacher_slice(
        self,
        shard: int,
        offset: int,
        length: int,
        top_k: int | None = None,
    ) -> dict:
        shard = int(shard)
        if shard not in self._teacher:
            arrays = {}
            teacher_dir = self.root / "teacher"
            stored_k = self._detect_teacher_top_k(teacher_dir = teacher_dir, shard = shard)
            suffixes = teacher_suffixes_for_k(top_k = stored_k)
            for name, path in teacher_paths(teacher_dir = teacher_dir, number = shard).items():
                _, dtype, width = suffixes[name]
                data = np.memmap(filename = path, dtype = dtype, mode = "r")
                arrays[name] = data.reshape(-1, width) if width > 1 else data
            arrays["_top_k"] = stored_k
            self._teacher[shard] = arrays
        rows = slice(int(offset), int(offset) + int(length))
        arrays = self._teacher[shard]
        stored_k = int(arrays["_top_k"])
        top_ids_view = arrays["top_ids"][rows]
        top_lp_view = arrays["top_lp"][rows]
        if top_k is not None:
            req_k = int(top_k)
            if req_k > stored_k:
                raise ValueError(
                    f"请求的 teacher top_k = {req_k} 超过分片实际保存的 top_k = {stored_k}",
                )
            if req_k < stored_k:
                top_ids_view = top_ids_view[:, :req_k]
                top_lp_view = top_lp_view[:, :req_k]
        return {
            "top_ids": np.asarray(a = top_ids_view, dtype = np.int64),
            "top_lp": np.asarray(a = top_lp_view, dtype = np.float32),
            "lse": np.asarray(a = arrays["lse"][rows], dtype = np.float32),
            "lp": np.asarray(a = arrays["lp"][rows], dtype = np.float32),
        }

    def dpo_ids(self, shard: int, offset: int, length: int) -> list:
        shard = int(shard)
        if shard not in self._dpo_ids:
            path = ids_shard_path(directory = self.root / "dpo", shard = shard)
            self._dpo_ids[shard] = np.memmap(filename = path, dtype = np.int32, mode = "r")
        return self._dpo_ids[shard][int(offset): int(offset) + int(length)].tolist()

    def dpo_lp(self, shard: int, offset: int, length: int) -> np.ndarray:
        shard = int(shard)
        if shard not in self._dpo_lp:
            path = lp_shard_path(directory = self.root / "dpo", shard = shard)
            self._dpo_lp[shard] = np.memmap(filename = path, dtype = np.float32, mode = "r")
        return np.asarray(
            a = self._dpo_lp[shard][int(offset): int(offset) + int(length)],
            dtype = np.float32,
        )
