"""把一批会陆续增加的文件分成压缩包上传到 Google Drive，以及从这些压缩包取回（#79，回放的补充生成 `replay_topup.py` 用）。

驱动程序每完成一段工作，就把这段写完的文件登记成一个上传任务（enqueue），立即开始下一段；后台的上传进程（process_queue，
同一时间只有一个）按编号依次把每个任务打成一个压缩包 `part-<编号>.tar.zst`：tar 经 zstd 压缩，直接写到 Drive 上的
<压缩包目录>/，先写 `.tmp`，再解压一遍核对每个成员的大小与 SHA-256（zstd 同时核对整个压缩包的校验和），无误后改名，并在
`manifest.json` 中登记。本地不写大的临时文件。

任务（<上传目录>/queue/job-<编号>.json）：

- files：成员的路径（相对根目录，例如 $DATASET）、大小和读取的位置。二进制文件（.i32、.f32、.f16 等）登记时已经不再改动，
  打包时从原处读取，大小与登记时不同就报错；`.jsonl` 与 `.pkl` 在下一段中可能被追加或重写，登记时复制一份到
  <上传目录>/snap/job-<编号>/，打包的是这一份。
- deleted：上次登记以后本地删掉的文件（例如生成完成后删掉的 inflight-<部分>.pkl）。
- done：登记时已完成的步骤。压缩包按编号依次写出，manifest 的 done 取最后写完的任务的 done，所以 Drive 上记为完成的步骤，
  它的输出一定已经在压缩包中。
- final：最后一个任务，写完后 manifest 的 complete 记为 true。

登记表（<上传目录>/registry.json）记下登记过的文件在登记时的大小与修改时间，以后只登记新的或变过的文件。没有文件变化、
只有 done 变了的任务不写压缩包，只更新 manifest。

manifest.json（本地 <上传目录>/ 一份，Drive 上 <压缩包目录>/ 一份）：

    {"parts": [{"name": "part-00000.tar.zst", "bytes": 压缩包字节数, "files": {路径: [大小, sha256]}, "deleted": [...],
                "done": [...], "written": 时间}, ...],
     "done": [...], "complete": false}

同一个路径可以出现在几个压缩包中，以编号最大的为准；出现在 deleted 中的路径在那之后不存在。取回（restore）时按这个规则算出
每个文件最终在哪个压缩包，只解出这些成员，边解边核对大小与 SHA-256，先写 `.restore-tmp` 再改名；本地已有、大小与 SHA-256
都相同的文件不再解压。

    python -m pipeline.colab.replay_parts restore --parts-dir <压缩包目录> --root $DATASET

退出码：0 已取回，3 manifest 还没有完成（complete 为 false，什么都不做），1 出错。需要命令行的 zstd。
"""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

CHUNK = 1 << 20
MANIFEST = "manifest.json"
# 登记时复制一份的文件：之后可能被追加或重写
SNAPSHOT_SUFFIXES = (".jsonl", ".pkl")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def part_name(number):
    return f"part-{number:05d}.tar.zst"


def part_number(name):
    return int(name[len("part-"): -len(".tar.zst")])


def read_json(path, default = None):
    path = Path(path)
    return json.loads(s = path.read_text(encoding = "utf-8")) if path.exists() else default


def write_json(path, obj):
    """先写 .tmp 再改名，读的一方只会看到完整的文件。"""
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(data = json.dumps(obj = obj, ensure_ascii = False, indent = 1) + "\n", encoding = "utf-8")
    os.replace(src = tmp, dst = path)


@contextmanager
def file_lock(path, blocking = True):
    """fcntl 文件锁，进程退出时自动放开；blocking 为假且锁已被占用时得到 False。"""
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    with open(file = path, mode = "a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def check_member_path(path):
    """成员路径必须是根目录下的相对路径。"""
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts:
        raise ValueError(f"成员路径 {path!r} 不是根目录下的相对路径")


def load_manifest(uploads, parts_dir = None):
    """本地的 manifest；本地没有时用 Drive 上的（新的会话），都没有时为空。"""
    manifest = read_json(path = Path(uploads) / MANIFEST)
    if manifest is None and parts_dir is not None:
        manifest = read_json(path = Path(parts_dir) / MANIFEST)
    return manifest or {"parts": [], "done": [], "complete": False}


def save_manifest(manifest, uploads, parts_dir):
    manifest["updated"] = now()
    write_json(path = Path(uploads) / MANIFEST, obj = manifest)
    write_json(path = Path(parts_dir) / MANIFEST, obj = manifest)


def next_number(manifest):
    names = [entry["name"] for entry in manifest["parts"] if entry.get("name")]
    return max((part_number(name = name) for name in names), default = -1) + 1


def load_registry(uploads, parts_dir = None):
    registry = read_json(path = Path(uploads) / "registry.json")
    if registry is None:
        # 新的会话还没有登记表时，编号接在 manifest 中已有的压缩包之后，不覆盖它们
        manifest = load_manifest(uploads = uploads, parts_dir = parts_dir)
        registry = {"files": {}, "next": next_number(manifest = manifest), "done": None}
    return registry


def save_registry(uploads, registry):
    write_json(path = Path(uploads) / "registry.json", obj = registry)


def enqueue(uploads, root, paths, done, final = False, parts_dir = None):
    """把 paths（相对 root）中新的或变过的文件、以及登记过但本地已经删掉的文件登记成一个任务，返回任务；没有变化、done 也没变、
    又不是最后一个任务时返回 None。只读本地文件，不碰 Drive。"""
    uploads = Path(uploads)
    root = Path(root)
    registry = load_registry(uploads = uploads, parts_dir = parts_dir)
    known = registry["files"]
    changed = []
    for path in sorted(set(paths)):
        check_member_path(path = path)
        if not (root / path).is_file():
            continue
        stat = (root / path).stat()
        if known.get(path) != [stat.st_size, stat.st_mtime_ns]:
            changed.append((path, stat))
    deleted = sorted(path for path in known if not (root / path).exists())
    if not changed and not deleted and not final and list(done) == registry["done"]:
        return None
    # 编号不与队列中、已写完的任务重复（登记表没来得及保存时）
    written = [int(path.stem[len("job-"):]) for folder in ("queue", "done") for path in (uploads / folder).glob(pattern = "job-*.json")]
    number = max([registry["next"]] + [item + 1 for item in written])
    snap = uploads / "snap" / f"job-{number:05d}"
    shutil.rmtree(path = snap, ignore_errors = True)
    files = []
    for path, stat in changed:
        source = root / path
        size = stat.st_size
        if path.endswith(SNAPSHOT_SUFFIXES):
            copy = snap / path
            copy.parent.mkdir(parents = True, exist_ok = True)
            shutil.copy2(src = source, dst = copy)
            source = copy
            size = copy.stat().st_size
        files.append({"path": path, "source": str(source), "size": size})
        known[path] = [stat.st_size, stat.st_mtime_ns]
    for path in deleted:
        known.pop(path)
    job = {
        "number": number,
        "name": part_name(number = number),
        "files": files,
        "deleted": deleted,
        "done": list(done),
        "final": final,
        "created": now(),
    }
    write_json(path = uploads / "queue" / f"job-{number:05d}.json", obj = job)
    registry["next"] = number + 1
    registry["done"] = list(done)
    save_registry(uploads = uploads, registry = registry)
    return job


def pending_jobs(uploads):
    """队列中还没有上传的任务，按编号排序。"""
    queue = Path(uploads) / "queue"
    return [read_json(path = path) for path in sorted(queue.glob(pattern = "job-*.json"))] if queue.is_dir() else []


class HashingReader:
    """读取的同时计算 SHA-256。"""

    def __init__(self, handle):
        self.handle = handle
        self.sha = hashlib.sha256()

    def read(self, size = -1):
        data = self.handle.read(size)
        self.sha.update(data)
        return data


def hash_stream(handle, sink = None):
    """读完 handle，返回 [字节数, sha256]；sink 不为空时同时写进去。"""
    sha = hashlib.sha256()
    size = 0
    while True:
        data = handle.read(CHUNK)
        if not data:
            break
        sha.update(data)
        size += len(data)
        if sink is not None:
            sink.write(data)
    return [size, sha.hexdigest()]


def file_sha(path):
    with open(file = path, mode = "rb") as handle:
        return hash_stream(handle = handle)[1]


def write_part(job, target, threads = 2, level = 3):
    """把任务中的文件打成 tar，经 zstd 压缩写到 target；返回 {路径: [大小, sha256]}。"""
    members = {}
    process = subprocess.Popen(
        args = ["zstd", "-q", f"-{level}", f"-T{threads}", "-f", "-o", str(target)],
        stdin = subprocess.PIPE,
    )
    try:
        with tarfile.open(fileobj = process.stdin, mode = "w|", format = tarfile.PAX_FORMAT, bufsize = CHUNK, copybufsize = CHUNK) as tar:
            for item in job["files"]:
                source = Path(item["source"])
                stat = source.stat()
                if stat.st_size != item["size"]:
                    raise RuntimeError(f"{source} 现在 {stat.st_size} 字节，登记时为 {item['size']} 字节，登记以后被改过")
                info = tarfile.TarInfo(name = item["path"])
                info.size = item["size"]
                info.mtime = int(stat.st_mtime)
                info.mode = 0o644
                with open(file = source, mode = "rb") as handle:
                    reader = HashingReader(handle = handle)
                    tar.addfile(tarinfo = info, fileobj = reader)
                members[item["path"]] = [item["size"], reader.sha.hexdigest()]
    finally:
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        code = process.wait()
    if code != 0:
        raise RuntimeError(f"zstd 压缩 {target} 的退出码 {code}")
    return members


def read_part(path, visit):
    """解压 path，对每个成员调用 visit(info, handle)；zstd 核对整个压缩包的校验和，退出码不为 0 时报错。"""
    process = subprocess.Popen(args = ["zstd", "-dcq", str(path)], stdout = subprocess.PIPE)
    try:
        with tarfile.open(fileobj = process.stdout, mode = "r|", bufsize = CHUNK) as tar:
            for info in tar:
                if not info.isfile():
                    raise RuntimeError(f"{path} 中的 {info.name} 不是普通文件")
                check_member_path(path = info.name)
                visit(info, tar.extractfile(member = info))
        while process.stdout.read(CHUNK):
            pass
    finally:
        process.stdout.close()
        code = process.wait()
    if code != 0:
        raise RuntimeError(f"zstd 解压 {path} 的退出码 {code}")


def verify_part(path, members):
    """解压一遍，核对成员的名单、大小与 SHA-256 与 members 相同。"""
    seen = {}

    def visit(info, handle):
        if info.name in seen:
            raise RuntimeError(f"{path} 中 {info.name} 出现两次")
        seen[info.name] = hash_stream(handle = handle)

    read_part(path = path, visit = visit)
    if seen != members:
        different = sorted(name for name in set(seen) | set(members) if seen.get(name) != members.get(name))
        raise RuntimeError(f"{path} 的成员与写入的不同：{different[:5]}")


def same_files(entry, job):
    """manifest 中已有的同名压缩包是不是这个任务写的（上次写完、登记后没来得及移出队列）。"""
    return {path: size for path, (size, _) in entry["files"].items()} == {item["path"]: item["size"] for item in job["files"]}


def upload_job(job, parts_dir, manifest, threads = 2, level = 3):
    """写出并核对一个任务的压缩包，返回 manifest 中的一项；没有成员（只有删除或只更新 done）时不写文件。"""
    parts_dir = Path(parts_dir)
    entry = {"name": None, "bytes": 0, "files": {}, "deleted": job["deleted"], "done": job["done"], "written": now()}
    if not job["files"]:
        return entry
    existing = [item for item in manifest["parts"] if item.get("name") == job["name"]]
    if existing:
        if not same_files(entry = existing[0], job = job):
            raise RuntimeError(f"{job['name']} 已经登记在 manifest 中，成员不同，不覆盖")
        return existing[0]
    parts_dir.mkdir(parents = True, exist_ok = True)
    target = parts_dir / job["name"]
    tmp = parts_dir / (job["name"] + ".tmp")
    try:
        members = write_part(job = job, target = tmp, threads = threads, level = level)
        verify_part(path = tmp, members = members)
        os.replace(src = tmp, dst = target)
    except BaseException:
        tmp.unlink(missing_ok = True)
        raise
    entry.update(name = job["name"], bytes = target.stat().st_size, files = members)
    return entry


def finish_job(uploads, job):
    """任务移出队列，删掉它的副本。"""
    uploads = Path(uploads)
    done_dir = uploads / "done"
    done_dir.mkdir(parents = True, exist_ok = True)
    name = f"job-{job['number']:05d}.json"
    os.replace(src = uploads / "queue" / name, dst = done_dir / name)
    shutil.rmtree(path = uploads / "snap" / f"job-{job['number']:05d}", ignore_errors = True)


def process_queue(uploads, parts_dir, threads = 2, level = 3, attempts = 3, waits = (30, 120), on_job = None, log = print):
    """按编号依次上传队列中的任务，同一时间只有一个进程在做（<上传目录>/uploader.lock）。每个任务最多试 attempts 次。
    on_job(job, entry, manifest) 在每个任务登记进 manifest 之后调用。返回 0 队列已空，1 某个任务多次失败（留在队列中），
    2 已有别的进程在上传。"""
    uploads = Path(uploads)
    while True:
        with file_lock(path = uploads / "uploader.lock", blocking = False) as acquired:
            if not acquired:
                return 2
            while True:
                jobs = pending_jobs(uploads = uploads)
                if not jobs:
                    break
                job = jobs[0]
                manifest = load_manifest(uploads = uploads, parts_dir = parts_dir)
                started = time.time()
                for attempt in range(attempts):
                    try:
                        entry = upload_job(job = job, parts_dir = parts_dir, manifest = manifest, threads = threads, level = level)
                        break
                    except Exception as error:
                        log(f"上传 {job['name']} 第 {attempt + 1} 次失败：{error!r}")
                        if attempt + 1 == attempts:
                            return 1
                        time.sleep(waits[min(attempt, len(waits) - 1)])
                if entry["name"] is not None or entry["deleted"]:
                    manifest["parts"] = [item for item in manifest["parts"] if item.get("name") != entry["name"] or entry["name"] is None]
                    manifest["parts"].append(entry)
                manifest["done"] = job["done"]
                if job["final"]:
                    manifest["complete"] = True
                save_manifest(manifest = manifest, uploads = uploads, parts_dir = parts_dir)
                finish_job(uploads = uploads, job = job)
                raw = sum(item["size"] for item in job["files"])
                log(
                    f"已上传 {job['name'] if entry['name'] else job['name'] + '（无文件）'}：{len(job['files'])} 个文件，"
                    f"原始 {raw / 1e9:.2f} GB，压缩后 {entry['bytes'] / 1e9:.2f} GB，删除 {len(job['deleted'])} 个，"
                    f"用时 {time.time() - started:.0f} 秒"
                )
                if on_job is not None:
                    try:
                        on_job(job, entry, manifest)
                    except Exception as error:
                        log(f"上传 {job['name']} 之后更新状态出错：{error!r}")
        # 锁已经放开：放开之前登记的任务由这里接着做，之后登记的由驱动程序新启动的上传进程做
        if not pending_jobs(uploads = uploads):
            return 0


def final_files(manifest):
    """每个文件最终所在的压缩包 {路径: (压缩包名, 大小, sha256)}，以及最终不存在的路径（见模块说明）。"""
    files = {}
    deleted = set()
    for entry in manifest["parts"]:
        for path, (size, sha) in entry["files"].items():
            files[path] = (entry["name"], size, sha)
            deleted.discard(path)
        for path in entry["deleted"]:
            files.pop(path, None)
            deleted.add(path)
    return files, deleted


def restore(parts_dir, root, manifest = None, log = print):
    """按 manifest 把最终的文件取回到 root 下（见模块说明），删掉最终不存在的路径。返回 (最终的文件, 最终不存在的路径)，
    与 final_files 相同。"""
    parts_dir = Path(parts_dir)
    root = Path(root)
    manifest = manifest if manifest is not None else read_json(path = parts_dir / MANIFEST)
    files, deleted = final_files(manifest = manifest)
    wanted = {}
    for path, (name, size, sha) in files.items():
        check_member_path(path = path)
        local = root / path
        if local.is_file() and local.stat().st_size == size and file_sha(path = local) == sha:
            continue
        wanted.setdefault(name, {})[path] = [size, sha]
    for name in sorted(wanted):
        expected = wanted[name]
        found = set()

        def visit(info, handle):
            if info.name not in expected:
                return
            target = root / info.name
            target.parent.mkdir(parents = True, exist_ok = True)
            tmp = target.with_name(target.name + ".restore-tmp")
            with open(file = tmp, mode = "wb") as sink:
                result = hash_stream(handle = handle, sink = sink)
            if result != expected[info.name]:
                tmp.unlink()
                raise RuntimeError(f"{name} 中的 {info.name} 解出 {result}，应为 {expected[info.name]}")
            os.replace(src = tmp, dst = target)
            found.add(info.name)

        read_part(path = parts_dir / name, visit = visit)
        missing = sorted(set(expected) - found)
        if missing:
            raise RuntimeError(f"{name} 中缺少 {missing[:5]}")
        log(f"从 {name} 取回 {len(found)} 个文件")
    for path in sorted(deleted):
        check_member_path(path = path)
        (root / path).unlink(missing_ok = True)
    return files, deleted


def main():
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest = "command", required = True)
    restore_parser = commands.add_parser("restore", help = "按 manifest 取回全部文件（manifest 完成之后）")
    restore_parser.add_argument("--parts-dir", required = True)
    restore_parser.add_argument("--root", required = True)
    args = parser.parse_args()
    manifest = read_json(path = Path(args.parts_dir) / MANIFEST)
    if manifest is None:
        print(f"{args.parts_dir} 中没有 {MANIFEST}", flush = True)
        return 1
    if not manifest.get("complete"):
        print(f"{args.parts_dir} 的上传还没有完成（complete 为 false），不取回", flush = True)
        return 3
    started = time.time()
    files, deleted = restore(parts_dir = args.parts_dir, root = args.root, manifest = manifest, log = lambda line: print(line, flush = True))
    total = sum(size for _, size, _ in files.values())
    print(f"已取回并核对 {len(files)} 个文件（{total / 1e9:.2f} GB），用时 {time.time() - started:.0f} 秒", flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
