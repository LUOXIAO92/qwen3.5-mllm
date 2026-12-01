"""#71 自生成回放的补充生成（topup1，用户 2026-12-01）在 Colab 上的无人值守流程：为一整轮的全量微调补足 cont_raw、free_raw、
free_sys_chat、free_sys_chat_think 四组的训练数据（目标与提示由本机的 `pipeline/replay/topup.py` 算好、写好），生成的文件压缩后
分批上传到 Google Drive，供以后的会话由 `setup.sh` 解开。生成的设置与原有数据完全相同：同一个参考模型（本机导出的 ref-lm）、
vLLM 0.28.0、温度 1、不设 top-k / top-p、每条最多 16,384 个生成 token、有循环的样本整条丢弃、带系统提示的组按元指令写系统提示
并按语言截取同样多的条数、GlotLID 判断语言、参考模型的 top-32 与 log-sum-exp。原有文件都不改动，补充的样本写在新的文件里
（`pipeline/replay/store.py`「补充生成」），训练的读取程序自动把它们接在原有样本后面。

步骤（完成的步骤记在 status.json 的 done 中，重新运行时跳过；本地盘上的东西每个会话重建）：

1. check：核对 setup.sh 解出的原有回放数据与本机相同（base.json：各组 raw、teacher 的 shard 编号，生成记录数，samples.jsonl
   的行数），补充生成的 shard 才会接着编号。<输入目录>/templates.json 存在时先放到回放目录（Colab 上由 replay-noloop-text.tar
   解出的旧版本没有带系统提示的两组；已有的组必须逐项相同，否则停下），再核对它有各组生成要用的模板 token（between_ids，
   带系统提示的组另有 system_between_ids），缺了在开始时就停下，不等生成到这一组才出错。
2. inputs（每个会话）：把 <输入目录>/prompts/ 中的补充提示复制到各组的 train/ 下，参考模型目录 ref-lm 和 GlotLID 模型复制到
   本地盘。新的会话（本地没有上传登记表）从 Drive 取回已经生成的文件：先按 parts/manifest.json 解出压缩包，再从旧版本的暂存
   目录 stage/ 取回本地还没有的文件；然后修复 raw shard（store.repair）、删掉没有索引的 shard 数据，把本地有、压缩包中还没有的
   文件登记上传。
3. venv（每个会话）：vLLM 环境 envs/replay-vllm（requirements-vllm.txt，安装包缓存在 $DRIVE_DIR/wheels-vllm/）与语言识别环境
   envs/langid（uv 下载的 Python 3.12，requirements-langid.txt，缓存在 $DRIVE_DIR/wheels-vllm/langid/）。
4. generate：`pipeline.replay.generate`，计划、目标与先验取自 plan.json，`--drop-loops --topk 0 --count-closed-think
   --resample-system 4 --resample-user 4`（与 run.sh 的丢弃循环模式相同）。每段 TOPUP_TIME_BUDGET 秒；一段结束后把这段写完的
   文件登记上传，立即开始下一段，会话中断时最多损失一段。
5. finalize：`finalize --drop-loops --part topup1`，带系统提示的两组加 plan.json 中的 `--lang-quota`（每种语言保留同样多的条数）；
   `langid --part topup1`。
6. teacher：在训练环境 envs/mllm-train 中计算补充样本的 top-32（`--plan ...@topup1`），也是每段 TOPUP_TIME_BUDGET 秒；每段结束后
   登记已经全部算完的组（算到一半的组的 teacher shard 还会在各处写入，算完再登记）；`--verify 4` 抽样对照。
7. reader：用训练的读取程序读入两个一整轮运行的回放组，记下 describe()，对每组补充部分的第一条、最后一条和最长的一条做
   `sample(teacher = True, reference = True)` 检查；`topup check` 按每步的 ASR token 数模拟一整轮，确认两个运行都不重复取样。
8. 收尾：登记最后一个上传任务，等样本集合（提示、索引、raw shard、samples-topup1.jsonl、templates.json）都已写到 Drive 后以退出码 0 结束，
   接着做的训练（c_runs.py，只读本地文件）马上开始；其余的压缩包（主要是 top-32）由后台的上传进程继续写。删掉本地的 vLLM
   环境、语言识别环境、ref-lm 和 GlotLID 模型（TOPUP_KEEP_LOCAL=1 时保留），给训练腾出磁盘。

上传（`pipeline/colab/replay_parts.py`）：段与段之间只在本地登记，GPU 不等 Drive。登记时二进制文件已经不再改动，原地登记；
.jsonl 与 .pkl（索引、进度、运行记录、在途样本）复制一份。后台的上传进程（`replay_topup upload`，nice 10、zstd -3 两个线程，
同一时间只有一个）按顺序把每个任务写成 <暂存目录>/parts/part-<编号>.tar.zst（成员路径相对 $DATASET），先写 .tmp，解压核对每个
成员的大小与 SHA-256 后改名，再更新 parts/manifest.json；全部写完后 manifest 的 complete 为 true，status.json 的 phase 为 done。
manifest 的 done 是最后写完的任务登记时已完成的步骤，Drive 上 status.json 的 done 与它相同（本地的完成步骤另记在 done_local），
所以 Drive 上记为完成的步骤，输出一定已在压缩包中，新的会话从这里接着做。收尾时只等样本集合：训练的抽样器记下各组的样本数，
续训时核对，样本集合一旦用于训练就不能再变；top-32 可以由同样的样本重新算出，会话在它上传完之前中断时，下一个会话重新运行
驱动程序会补算缺少的组。旧版本写的 stage/ 只在取回时读取。

环境变量：REPO、WORK_DIR、DRIVE_DIR、DATASET、PY（训练环境的 python，setup.sh 建立）。可选：TOPUP_PART（默认 topup1）、
TOPUP_INPUTS（默认 $DRIVE_DIR/upload/replay-topup-inputs）、TOPUP_STAGE（默认 $DRIVE_DIR/replay-topup1）、TOPUP_TIME_BUDGET
（generate 与 teacher 每段的秒数，默认 3600）、TOPUP_MAX_NUM_SEQS（默认 512）、TOPUP_GPU_MEMORY_UTILIZATION（默认 0.88）、
TOPUP_DECODE_TPS（估计用的解码速度，默认 10000 token/s）、TOPUP_CU_PER_HOUR（默认 10）、TOPUP_DEADLINE_HOURS（会话开始后
多少小时停下，默认 23；Colab 上会话开始取虚拟机启动的时刻，见 session.py）、TOPUP_ESTIMATE_ONLY=1（只打印估计）、TOPUP_KEEP_LOCAL=1、TOPUP_RUNS（reader 与 check 用的运行，
默认两个一整轮运行的回放组）、TOPUP_ZSTD_THREADS（默认 2）、TOPUP_ZSTD_LEVEL（默认 3）、TOPUP_UPLOAD_NICE（默认 10）。

用法（Colab 单元格中，环境变量已设置、setup.sh 已运行；见 pipeline/colab/README.md「回放数据的补充生成」）：

    subprocess.Popen([os.environ["PY"], "-m", "pipeline.colab.replay_topup"], cwd = REPO, start_new_session = True, ...)
    python -m pipeline.colab.replay_topup upload   # 上传多次失败（status.json 有 upload_error）后手动重启上传进程

退出码：0 生成与检查都已完成（剩余的上传在后台继续），1 出错（status.json 的 error），75 时限前停下（先等上传队列写完，最多
15 分钟；下一个会话重新运行即可接着做）。
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from pipeline.colab import replay_parts
from pipeline.colab.session import session_started

ENV = os.environ
REPO = Path(ENV.get("REPO", "."))
WORK = Path(ENV.get("WORK_DIR", "/content/work"))
DRIVE = Path(ENV.get("DRIVE_DIR", "/content/drive/MyDrive"))
DATASET = Path(ENV.get("DATASET", "/dataset"))
PY = ENV.get("PY", sys.executable)
PART = ENV.get("TOPUP_PART", "topup1")
INPUTS = Path(ENV.get("TOPUP_INPUTS", str(DRIVE / "upload" / "replay-topup-inputs")))
STAGE = Path(ENV.get("TOPUP_STAGE", str(DRIVE / f"replay-{PART}")))
LOCAL = WORK / f"replay-{PART}"
REPLAY_REL = "text/qwen3.5-asr/replay-noloop"
REPLAY_DIR = DATASET / REPLAY_REL
MODEL = REPO / "qwen3.5-2b-mllm"
REF = WORK / "ref-lm"
LANGID_MODEL = WORK / "glotlid" / "model_v3.bin"
VLLM_VENV = WORK / "envs" / "replay-vllm"
LANGID_VENV = WORK / "envs" / "langid"
WHEELS = DRIVE / "wheels-vllm"
# 压缩包与 manifest 在 Drive 上的位置，本地的上传队列、登记表与 manifest 副本
PARTS = STAGE / "parts"
UPLOADS = LOCAL / "uploads"
ZSTD_THREADS = int(ENV.get("TOPUP_ZSTD_THREADS", "2"))
ZSTD_LEVEL = int(ENV.get("TOPUP_ZSTD_LEVEL", "3"))
UPLOAD_NICE = int(ENV.get("TOPUP_UPLOAD_NICE", "10"))
TIME_BUDGET = int(ENV.get("TOPUP_TIME_BUDGET", "3600"))
MAX_NUM_SEQS = ENV.get("TOPUP_MAX_NUM_SEQS", "512")
GPU_MEMORY_UTILIZATION = ENV.get("TOPUP_GPU_MEMORY_UTILIZATION", "0.88")
DECODE_TPS = float(ENV.get("TOPUP_DECODE_TPS", "10000"))
TEACHER_TPS = 30000.0
CU_PER_HOUR = float(ENV.get("TOPUP_CU_PER_HOUR", "10"))
DEADLINE_HOURS = float(ENV.get("TOPUP_DEADLINE_HOURS", "23"))
# 时限的起点：Colab 上为虚拟机启动的时刻（session.py）
STARTED = session_started(deadline_hours = DEADLINE_HOURS)
# 读取检查与整轮模拟用的运行：c_runs.py 中两个一整轮运行的回放组
DEFAULT_RUNS = (
    "c-sys-kl32tail-lr5e-6-full=cont_raw=2,free_sys_chat=1,free_sys_chat_think=1;"
    "c-frmix-kl32tail-lr5e-6-full=free_raw=4,free_chat=1,free_sys_chat=1,free_sys_chat_think=1,cont_raw=1"
)
RUN_SPECS = ENV.get("TOPUP_RUNS", DEFAULT_RUNS)
# 生成的采样设置与 run.sh 的丢弃循环模式（FILTER=noloop）相同
GEN_FLAGS = ["--drop-loops", "--topk", "0", "--count-closed-think", "--resample-system", "4", "--resample-user", "4"]


class Pause(Exception):
    """会话时限前停下，下一个会话接着做。"""


class Blocked(Exception):
    """需要协调者处理的错误。"""


def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
    print(line, flush = True)
    LOCAL.mkdir(parents = True, exist_ok = True)
    with open(file = LOCAL / "driver.log", mode = "a", encoding = "utf-8") as handle:
        handle.write(line + "\n")
    request_push()


@contextmanager
def status_lock():
    """驱动程序与后台的上传进程都会改 status.json，读、改、写在这把锁里做。"""
    with replay_parts.file_lock(path = LOCAL / "status.lock"):
        yield


def read_status():
    return replay_parts.read_json(path = LOCAL / "status.json", default = {})


def write_status(status):
    status["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    replay_parts.write_json(path = LOCAL / "status.json", obj = status)


def update_status(**fields):
    with status_lock():
        status = read_status()
        status.update(fields)
        write_status(status = status)
    return status


def push_status():
    """把本地的 status.json 与 driver.log 复制到 Drive。Drive 上的 done 只记输出已经在压缩包中的步骤（本地的 durable_done），
    本地已完成的步骤记在 done_local。"""
    status = read_status()
    if status:
        status["done_local"] = status.get("done", [])
        status["done"] = status.pop("durable_done", status["done_local"])
        replay_parts.write_json(path = STAGE / "status.json", obj = status)
    if (LOCAL / "driver.log").exists():
        STAGE.mkdir(parents = True, exist_ok = True)
        shutil.copy2(src = LOCAL / "driver.log", dst = STAGE / "driver.log")


class StatusPusher:
    """在后台线程中把状态推送到 Drive，驱动程序不等 Drive。"""

    def __init__(self):
        self.condition = threading.Condition()
        self.requested = 0
        self.completed = 0
        threading.Thread(target = self.loop, daemon = True).start()

    def request(self):
        with self.condition:
            self.requested += 1
            self.condition.notify_all()
            return self.requested

    def loop(self):
        while True:
            with self.condition:
                self.condition.wait_for(predicate = lambda: self.requested > self.completed)
                target = self.requested
            try:
                push_status()
            except Exception as error:
                print(f"推送状态到 Drive 出错：{error!r}", flush = True)
            with self.condition:
                self.completed = target
                self.condition.notify_all()

    def flush(self, timeout):
        """推送最新的状态，最多等 timeout 秒。"""
        target = self.request()
        with self.condition:
            return self.condition.wait_for(predicate = lambda: self.completed >= target, timeout = timeout)


# main 中启动的后台推送线程；没有时（上传进程、单元测试）当场推送
PUSHER = None


def request_push():
    if PUSHER is not None:
        PUSHER.request()
        return
    try:
        push_status()
    except OSError as error:
        print(f"推送状态到 Drive 出错：{error!r}", flush = True)


def set_status(**fields):
    update_status(**fields)
    request_push()


def restore_status():
    """开始时整理状态：done 是本地已完成的步骤，durable_done 是输出已经在 Drive 上的步骤。
    新的会话（本地没有 status.json）从 Drive 取回 status.json 与 driver.log，两者都取 parts/manifest.json 的 done；没有 manifest 时
    取 Drive 上 status.json 的 done（旧版本同步暂存目录之后才记完成）。本地的 status.json 没有 durable_done 时，是同一个会话中
    由旧版本换成了新版本，旧版本记的 done 都已同步到暂存目录，durable_done 取 done。"""
    LOCAL.mkdir(parents = True, exist_ok = True)
    with status_lock():
        status = read_status()
        if not status:
            if (STAGE / "driver.log").exists() and not (LOCAL / "driver.log").exists():
                shutil.copy2(src = STAGE / "driver.log", dst = LOCAL / "driver.log")
            status = replay_parts.read_json(path = STAGE / "status.json", default = {})
            for key in ("done_local", "upload_error"):
                status.pop(key, None)
            manifest = replay_parts.read_json(path = PARTS / replay_parts.MANIFEST)
            done = manifest["done"] if manifest is not None else status.get("done", [])
            status.update(done = list(done), durable_done = list(done))
            write_status(status = status)
        elif "durable_done" not in status:
            status["durable_done"] = list(status.get("done", []))
            write_status(status = status)


def mark_done(key, **fields):
    status = read_status()
    done = status.get("done", [])
    if key not in done:
        done.append(key)
    set_status(done = done, **fields)


def is_done(key):
    return key in read_status().get("done", [])


def remaining_minutes():
    return DEADLINE_HOURS * 60 - (time.time() - STARTED) / 60


def run(command, log_name, env = None, check = True):
    """前台运行，输出追加到本地日志目录中的 log_name，返回退出码；check 为真时非 0 退出码视为阻塞。"""
    (LOCAL / "logs").mkdir(parents = True, exist_ok = True)
    with open(file = LOCAL / "logs" / log_name, mode = "a") as handle:
        handle.write(f"\n$ {' '.join(str(part) for part in command)}\n")
        handle.flush()
        code = subprocess.run(
            args = [str(part) for part in command],
            cwd = REPO,
            stdout = handle,
            stderr = subprocess.STDOUT,
            env = env,
            check = False,
        ).returncode
    if check and code != 0:
        raise Blocked(f"{command[:4]} 退出码 {code}，见 {LOCAL / 'logs' / log_name}")
    return code


def code_env(extra = None):
    """子进程的环境：仓库在 PYTHONPATH 中；FlashInfer 的采样内核需要现场编译，温度 1、不设 top-k/top-p 时用不到，关掉（与 run.sh 相同）。"""
    env = dict(ENV, PYTHONPATH = str(REPO), VLLM_USE_FLASHINFER_SAMPLER = "0")
    env.update(extra or {})
    return env


def load_inputs():
    base = json.loads(s = (INPUTS / "base.json").read_text(encoding = "utf-8"))
    plan = json.loads(s = (INPUTS / "plan.json").read_text(encoding = "utf-8"))
    if plan["part"] != PART:
        raise Blocked(f"plan.json 的部分是 {plan['part']}，与 TOPUP_PART={PART} 不同")
    return base, plan


def topup_groups(plan):
    """要补充的组（plan.json 中缺口大于 0 的），按生成计划的顺序。"""
    order = [item.split(":")[0] for item in plan["generate"]["plan"].split(",") if item]
    return [group for group in order if plan["groups"][group]["deficit"] > 0]


def shard_number(name):
    """shard-<编号>.<后缀> 的编号；不是 shard 文件时返回 None。"""
    if not name.startswith("shard-"):
        return None
    digits = name[len("shard-"):].split(".")[0]
    return int(digits) if digits.isdigit() else None


def new_files(dataset, base, groups, part, kind = "all", inflight = False):
    """补充生成写出的文件（路径相对 dataset，排好序）。kind 为 text（提示、索引、raw）、teacher 或 all；
    inflight 为真时含 raw/inflight-<部分>.pkl（只在同步暂存时用，不进 tar）。原有的 shard 由 base.json 给出编号。"""
    dataset = Path(dataset)
    files = []
    for group in groups:
        split_rel = Path(REPLAY_REL) / group / "train"
        split_dir = dataset / split_rel
        if kind in ("text", "all"):
            for name in (f"prompts-{part}.jsonl", f"samples-{part}.jsonl"):
                if (split_dir / name).is_file():
                    files.append(split_rel / name)
            raw = split_dir / "raw"
            old = set(base[group]["raw_shards"])
            for path in sorted(raw.glob(pattern = "*")) if raw.is_dir() else []:
                number = shard_number(name = path.name)
                if (number is not None and number not in old) or path.name == f"runs-{part}.jsonl" or (
                    inflight and path.name == f"inflight-{part}.pkl"
                ):
                    files.append(split_rel / "raw" / path.name)
        if kind in ("teacher", "all"):
            teacher = split_dir / "teacher"
            old = set(base[group]["teacher_shards"])
            names = {f"progress-{part}.jsonl", f"runs-{part}.jsonl", f"verify-{part}.jsonl"}
            for path in sorted(teacher.glob(pattern = "*")) if teacher.is_dir() else []:
                number = shard_number(name = path.name)
                if (number is not None and number not in old) or path.name in names:
                    files.append(split_rel / "teacher" / path.name)
    return sorted(str(path) for path in files)


def rsync_files(source, target, files, ignore_existing = False):
    """按清单（相对路径）把 source 下的文件复制到 target（从旧版本的暂存目录取回时用），分两次：先复制数据文件，再复制 .jsonl
    （shard 索引、top-32 的进度、样本索引等）。中途断开时，索引或进度不会指向没有复制过去的数据（多出的数据由 repair 截掉或
    删掉，top-32 没有记进度的样本重新计算）。rsync 先写临时文件再改名，单个文件不会只有一半。"""
    if not files:
        return 0
    LOCAL.mkdir(parents = True, exist_ok = True)
    Path(target).mkdir(parents = True, exist_ok = True)
    for number, chosen in enumerate((
        [name for name in files if not name.endswith(".jsonl")],
        [name for name in files if name.endswith(".jsonl")],
    )):
        if not chosen:
            continue
        listing = LOCAL / f"rsync-files-{number}.txt"
        listing.write_text(data = "".join(f"{name}\n" for name in chosen), encoding = "utf-8")
        command = ["rsync", "-a", f"--files-from={listing}"] + (["--ignore-existing"] if ignore_existing else [])
        code = subprocess.run(args = command + [f"{source}/", f"{target}/"], check = False).returncode
        if code != 0:
            return code
    return 0


def drop_orphan_shards(dataset, base, groups):
    """删掉没有索引文件的新 raw shard（同步在两次之间断开时留下的数据）：没有索引时 generate 会按同一个编号重新打开它、
    从偏移 0 记录，数据就错位了。返回删掉的文件。"""
    removed = []
    for group in groups:
        raw = Path(dataset) / REPLAY_REL / group / "train" / "raw"
        old = set(base[group]["raw_shards"])
        for path in sorted(raw.glob(pattern = "shard-*")) if raw.is_dir() else []:
            number = shard_number(name = path.name)
            if number is None or number in old or path.suffix == ".jsonl":
                continue
            if not (raw / f"shard-{number:05d}.jsonl").exists():
                path.unlink()
                removed.append(str(path))
    return removed


def restore_stage(skip = ()):
    """从旧版本的暂存目录 stage/ 取回本地还没有的文件（不取 skip 中的路径和 rsync 留下的以点开头的临时文件），返回取回的个数。"""
    stage = STAGE / "stage"
    if not stage.is_dir():
        return 0
    files = []
    for path in sorted(stage.rglob(pattern = "*")):
        name = path.relative_to(stage)
        if path.is_file() and not any(item.startswith(".") for item in name.parts):
            if str(name) not in skip and not (DATASET / name).exists():
                files.append(str(name))
    if rsync_files(source = stage, target = DATASET, files = files, ignore_existing = True) != 0:
        raise Blocked("从暂存目录取回文件失败")
    return len(files)


def repair_topup(base, plan):
    """补充生成的 raw shard：删掉没有索引的数据，按索引截掉多出的尾部（进程中途停下时留下的，与 generate 开始时的 repair 相同）。
    登记上传之前做，登记过的二进制文件以后就不再改动。"""
    from pipeline.replay.store import repair

    groups = topup_groups(plan = plan)
    removed = drop_orphan_shards(dataset = DATASET, base = base, groups = groups)
    if removed:
        log(f"删掉没有索引的 shard 数据：{removed}")
    for group in groups:
        raw = REPLAY_DIR / group / "train" / "raw"
        if raw.is_dir():
            repair(raw_dir = raw)


def restore_uploads(base, plan):
    """新的会话（本地没有上传登记表）：从 Drive 取回已经生成的文件，建立登记表。先按 manifest 解出压缩包（本地已有、内容相同的
    不再解压），再从旧版本的暂存目录取回其余的文件（压缩包比暂存目录新，同一路径以压缩包为准），然后修复 shard。压缩包中的文件
    记入登记表，以后不再上传；其余的（只在暂存目录中的）由随后的 enqueue 登记上传。同一个会话中重新运行（登记表已经存在）时
    什么也不做：本地的文件比 Drive 上的新。"""
    if (UPLOADS / "registry.json").exists():
        return
    manifest = replay_parts.read_json(path = PARTS / replay_parts.MANIFEST)
    files, deleted = {}, set()
    if manifest is not None:
        started = time.time()
        files, deleted = replay_parts.restore(parts_dir = PARTS, root = DATASET, manifest = manifest, log = log)
        replay_parts.write_json(path = UPLOADS / replay_parts.MANIFEST, obj = manifest)
        log(f"按 {PARTS / replay_parts.MANIFEST} 取回 {len(files)} 个文件，用时 {time.time() - started:.0f} 秒")
    staged = restore_stage(skip = set(files) | deleted)
    if staged:
        log(f"从旧版本的暂存目录取回 {staged} 个文件")
    repair_topup(base = base, plan = plan)
    registry = {
        "files": {},
        "next": replay_parts.next_number(manifest = manifest or {"parts": []}),
        "done": read_status().get("durable_done", []),
    }
    for path, (_, size, _) in files.items():
        stat = (DATASET / path).stat()
        if stat.st_size == size:
            registry["files"][path] = [stat.st_size, stat.st_mtime_ns]
    replay_parts.save_registry(uploads = UPLOADS, registry = registry)


def teacher_complete(groups):
    """top-32 已经全部算完的组：samples-<部分>.jsonl 中保留的样本都已记在 teacher 的进度中。"""
    from pipeline.replay.teacher import done_samples, kept_records

    complete = []
    for group in groups:
        split_dir = REPLAY_DIR / group / "train"
        try:
            kept = {record["sample_id"] for record in kept_records(split_dir = split_dir, part = PART)}
        except SystemExit as reason:
            log(f"{group} 的保留样本读不出（{reason}），它的 top-32 暂不上传")
            continue
        if kept <= done_samples(teacher_dir = split_dir / "teacher"):
            complete.append(group)
    return complete


def upload_candidates(base, plan):
    """要上传的文件（相对 $DATASET）：各组补充的提示、索引、raw shard、运行记录与在途样本，templates.json；finalize 之后再加上 top-32 已经
    全部算完的组的 teacher 文件。算到一半的组不上传：它的 teacher shard 还会在各处写入，进度要与数据一起上传才对得上。"""
    groups = topup_groups(plan = plan)
    files = new_files(dataset = DATASET, base = base, groups = groups, part = PART, kind = "text", inflight = True)
    # 补全后的 templates.json（place_templates）一起上传，以后的会话取回的是含全部组的这一份
    if (DATASET / REPLAY_REL / "templates.json").is_file():
        files.append(f"{REPLAY_REL}/templates.json")
    if is_done("finalize"):
        files += new_files(dataset = DATASET, base = base, groups = teacher_complete(groups = groups), part = PART, kind = "teacher")
    return files


def is_teacher_path(path):
    return Path(path).parent.name == "teacher"


def start_uploader():
    """在新的会话组中启动后台的上传进程（驱动程序退出后它照常运行），输出追加到本地日志目录的 upload.log。"""
    (LOCAL / "logs").mkdir(parents = True, exist_ok = True)
    with open(file = LOCAL / "logs" / "upload.log", mode = "a") as handle:
        subprocess.Popen(
            args = [sys.executable, "-m", "pipeline.colab.replay_topup", "upload"],
            cwd = REPO,
            env = code_env(),
            stdin = subprocess.DEVNULL,
            stdout = handle,
            stderr = subprocess.STDOUT,
            start_new_session = True,
        )


def uploader_running():
    with replay_parts.file_lock(path = UPLOADS / "uploader.lock", blocking = False) as acquired:
        return not acquired


def enqueue(base, plan, final = False):
    """把新的或变过的文件登记成上传任务（只读写本地文件，见 replay_parts.enqueue），队列不空而上传进程没有在运行时启动它，
    立即返回。"""
    job = replay_parts.enqueue(
        uploads = UPLOADS,
        root = DATASET,
        paths = upload_candidates(base = base, plan = plan),
        done = read_status().get("done", []),
        final = final,
        parts_dir = PARTS,
    )
    if job is not None:
        size = sum(item["size"] for item in job["files"])
        log(
            f"登记上传 {job['name']}：{len(job['files'])} 个文件（{size / 1e9:.2f} GB），删除 {len(job['deleted'])} 个，"
            f"完成的步骤 {job['done']}{'，最后一个任务' if final else ''}"
        )
    if replay_parts.pending_jobs(uploads = UPLOADS) and not uploader_running():
        start_uploader()
    return job


def pending_uploads(text_only = False):
    """队列中还没有写完的任务；text_only 时只算含有 teacher 目录以外的文件（样本集合）的任务。"""
    jobs = replay_parts.pending_jobs(uploads = UPLOADS)
    if text_only:
        jobs = [
            job for job in jobs
            if any(not is_teacher_path(path = path) for path in [item["path"] for item in job["files"]] + job["deleted"])
        ]
    return jobs


def wait_uploads(text_only, minutes):
    """等队列中的任务（text_only 时只等含样本集合的任务）写完，最多 minutes 分钟；上传进程停了（多次失败）时重新启动，最多
    3 次。返回是否都已写完。"""
    deadline = time.time() + minutes * 60
    restarts = 0
    while True:
        if not pending_uploads(text_only = text_only):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(10)
        if pending_uploads(text_only = text_only) and not uploader_running():
            if restarts == 3:
                return False
            restarts += 1
            log(f"上传进程已经停止，重新启动（第 {restarts} 次）")
            start_uploader()


def upload_complete():
    manifest = replay_parts.read_json(path = UPLOADS / replay_parts.MANIFEST)
    if manifest is None:
        manifest = replay_parts.read_json(path = PARTS / replay_parts.MANIFEST)
    return bool(manifest and manifest.get("complete"))


def ensure_zstd():
    """压缩包要用命令行的 zstd，没有时用 apt 安装。"""
    if shutil.which("zstd") is None:
        run(command = ["apt-get", "update", "-q"], log_name = "venv.log")
        run(command = ["apt-get", "install", "-y", "-q", "zstd"], log_name = "venv.log")


def place_templates():
    """输入目录中有 templates.json 时放到回放目录：Colab 上原有的 templates.json 来自 replay-noloop-text.tar，没有带系统提示的
    两组（replay-sys-text.tar 中没有这个文件）。本地已有的组的内容必须与输入的相同，否则停下（templates.json 给出生成时补上的
    模板 token，不同就与原有数据不一致）。返回是否替换了本地的文件。"""
    source = INPUTS / "templates.json"
    if not source.exists():
        return False
    target = REPLAY_DIR / "templates.json"
    new = json.loads(s = source.read_text(encoding = "utf-8"))
    old = json.loads(s = target.read_text(encoding = "utf-8")) if target.exists() else {}
    different = sorted(group for group in old if new.get(group) != old[group])
    if different:
        raise Blocked(f"{source} 与 {target} 中 {different} 的内容不同，没有替换；请核对哪一份与本机的原有数据一致")
    if target.exists() and digest(path = target) == digest(path = source):
        return False
    target.parent.mkdir(parents = True, exist_ok = True)
    shutil.copy2(src = source, dst = str(target) + ".tmp")
    os.replace(src = str(target) + ".tmp", dst = target)
    log(f"templates.json 换成 {source}（原有的组相同，新增 {sorted(set(new) - set(old))}）")
    return True


def template_problems(templates, groups):
    """generate 补上的模板 token：模型自己写用户消息的组要有 between_ids，自己写系统提示的组还要有 system_between_ids。
    返回缺少的项。"""
    from pipeline.replay.groups import SELF_SYSTEM_GROUPS, self_roles

    problems = []
    for group in groups:
        needed = (["between_ids"] if self_roles(group = group) else []) + (["system_between_ids"] if group in SELF_SYSTEM_GROUPS else [])
        missing = [key for key in needed if not templates.get(group, {}).get(key)]
        if missing:
            problems.append(f"templates.json 中 {group} 缺少 {missing}")
    return problems


def step_check(base, plan):
    """原有数据与本机相同（base.json）；输入齐全；templates.json（先按输入目录放好）有各组生成要用的模板 token。"""
    from pipeline.replay.store import list_shards, read_all_records

    place_templates()
    templates_path = REPLAY_DIR / "templates.json"
    problems = []
    if templates_path.exists():
        templates = json.loads(s = templates_path.read_text(encoding = "utf-8"))
        problems += template_problems(templates = templates, groups = topup_groups(plan = plan))
    else:
        problems.append(f"缺少 {templates_path}")
    for group in topup_groups(plan = plan):
        split_dir = REPLAY_DIR / group / "train"
        expected = base[group]
        shards = [number for number in list_shards(raw_dir = split_dir / "raw") if number in expected["raw_shards"]]
        if shards != expected["raw_shards"]:
            problems.append(f"{group} 的 raw shard {shards}，应为 {expected['raw_shards']}")
            continue
        records = [record for record in read_all_records(raw_dir = split_dir / "raw") if record["shard"] in expected["raw_shards"]]
        if len(records) != expected["records"]:
            problems.append(f"{group} 原有的生成记录 {len(records)} 条，应为 {expected['records']}")
        with open(split_dir / "samples.jsonl", encoding = "utf-8") as handle:
            lines = sum(1 for _ in handle)
        if lines != expected["samples_lines"]:
            problems.append(f"{group} 的 samples.jsonl {lines} 行，应为 {expected['samples_lines']}")
        teacher = {shard_number(name = path.name) for path in (split_dir / "teacher").glob(pattern = "shard-*.lp.f32")}
        if not set(expected["teacher_shards"]) <= teacher:
            problems.append(f"{group} 缺 teacher shard {sorted(set(expected['teacher_shards']) - teacher)}")
        if not (INPUTS / "prompts" / group / "train" / f"prompts-{PART}.jsonl").exists():
            problems.append(f"输入目录中没有 {group} 的补充提示")
    for path in (INPUTS / "ref-lm" / "model.safetensors", INPUTS / "glotlid" / "model_v3.bin", MODEL / "config.json"):
        if not path.exists():
            problems.append(f"缺少 {path}")
    if problems:
        raise Blocked("；".join(problems))


def copy_tree(source, target):
    """整个目录复制到本地（先写 .tmp 再改名），已经复制过（大小相同）的跳过。"""
    target = Path(target)
    sizes = {path.relative_to(source): path.stat().st_size for path in Path(source).rglob(pattern = "*") if path.is_file()}
    if target.is_dir() and all((target / name).is_file() and (target / name).stat().st_size == size for name, size in sizes.items()):
        return False
    tmp = target.with_name(target.name + ".tmp")
    shutil.rmtree(path = tmp, ignore_errors = True)
    shutil.copytree(src = source, dst = tmp)
    shutil.rmtree(path = target, ignore_errors = True)
    tmp.rename(target = target)
    return True


def step_inputs(base, plan):
    """每个会话：补充提示放进各组目录（与 Drive 上的输入逐字节相同），参考模型与 GlotLID 复制到本地盘；新的会话从 Drive 取回
    已经生成的文件（restore_uploads）。"""
    for group in topup_groups(plan = plan):
        source = INPUTS / "prompts" / group / "train" / f"prompts-{PART}.jsonl"
        target = REPLAY_DIR / group / "train" / source.name
        if not target.exists() or digest(path = target) != digest(path = source):
            shutil.copy2(src = source, dst = str(target) + ".tmp")
            os.replace(src = str(target) + ".tmp", dst = target)
    copy_tree(source = INPUTS / "ref-lm", target = REF)
    copy_tree(source = INPUTS / "glotlid", target = LANGID_MODEL.parent)
    ensure_zstd()
    restore_uploads(base = base, plan = plan)
    log(f"输入已就位：补充提示 {len(topup_groups(plan = plan))} 组，参考模型 {REF}")


def digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            sha.update(chunk)
    return sha.hexdigest()


def build_venv(venv, requirements, wheels, python):
    """建立虚拟环境：第一次把安装包下载到 Drive 上的 wheels（标记记着 requirements 的 SHA-256），以后从缓存安装（同 setup.sh）。"""
    req_hash = digest(path = requirements)
    marker = venv / ".requirements"
    if marker.exists() and marker.read_text().strip() == req_hash:
        return False
    if shutil.which("uv") is None:
        # 与 setup.sh 相同，用系统的 python3 安装 uv
        run(command = [shutil.which("python3") or "python3", "-m", "pip", "install", "-q", "uv"], log_name = "venv.log")
    if not (venv / "bin" / "python").exists():
        run(command = [shutil.which("uv") or "uv", "venv", "--seed", "--python", python, str(venv)], log_name = "venv.log")
    venv_python = venv / "bin" / "python"
    wheels.mkdir(parents = True, exist_ok = True)
    complete = wheels / ".complete"
    if not complete.exists() or complete.read_text().strip() != req_hash:
        log(f"下载安装包到 {wheels}（第一次约 10 分钟）")
        run(
            command = [venv_python, "-m", "pip", "wheel", "--wheel-dir", wheels, "--find-links", wheels, "-r", requirements],
            log_name = "venv.log",
        )
        complete.write_text(data = req_hash + "\n")
    run(
        command = [venv_python, "-m", "pip", "install", "--no-index", "--find-links", wheels, "-r", requirements],
        log_name = "venv.log",
    )
    marker.write_text(data = req_hash + "\n")
    return True


def step_venv():
    system_python = shutil.which("python3") or "python3"
    build_venv(
        venv = VLLM_VENV,
        requirements = REPO / "pipeline" / "colab" / "requirements-vllm.txt",
        wheels = WHEELS,
        python = system_python,
    )
    run(command = [VLLM_VENV / "bin" / "python", "-c", "import vllm, torch, transformers; print(vllm.__version__, torch.__version__, transformers.__version__, torch.cuda.is_available())"], log_name = "venv.log")
    build_venv(
        venv = LANGID_VENV,
        requirements = REPO / "pipeline" / "colab" / "requirements-langid.txt",
        wheels = WHEELS / "langid",
        python = "3.12",
    )
    run(command = [LANGID_VENV / "bin" / "python", "-c", "import fasttext, numpy; print(numpy.__version__)"], log_name = "venv.log")


def resumable(command, log_name, what, base, plan):
    """反复运行一个可续跑的命令（退出码 0 完成，3 时间用完待续跑）。一段结束后把这段写完的文件登记上传（只读写本地文件，
    后台的上传进程写到 Drive），立即开始下一段；完成后由 main 登记。"""
    while True:
        if remaining_minutes() < TIME_BUDGET / 60 + 20:
            raise Pause(f"会话剩余约 {remaining_minutes():.0f} 分钟，不够再做一段{what}")
        start = time.time()
        code = run(command = command, log_name = log_name, env = code_env(), check = False)
        log(f"{what}：本段 {(time.time() - start) / 60:.1f} 分钟，退出码 {code}")
        if code == 0:
            return
        if code != 3:
            raise Blocked(f"{what}出错（退出码 {code}），见 {LOCAL / 'logs' / log_name}")
        enqueue(base = base, plan = plan)


def step_generate(base, plan):
    generate = plan["generate"]
    command = [
        VLLM_VENV / "bin" / "python", "-m", "pipeline.replay.generate",
        "--model", REF,
        "--replay-dir", REPLAY_DIR,
        "--plan", generate["plan"],
        "--target", generate["target"],
        "--prior-mean", generate["prior_mean"],
        "--time-budget", str(TIME_BUDGET),
        "--max-num-seqs", MAX_NUM_SEQS,
        "--gpu-memory-utilization", GPU_MEMORY_UTILIZATION,
        "--log-every", "120",
        *GEN_FLAGS,
    ]
    resumable(command = command, log_name = "generate.log", what = "生成", base = base, plan = plan)


def step_finalize(base, plan):
    groups = topup_groups(plan = plan)
    quota = plan["generate"]["lang_quota"]
    run(
        command = [
            VLLM_VENV / "bin" / "python", "-m", "pipeline.replay.finalize",
            "--model", REF,
            "--replay-dir", REPLAY_DIR,
            "--groups", *groups,
            "--splits", "train",
            "--drop-loops",
            "--part", PART,
            "--jobs", str(max(1, min(16, (os.cpu_count() or 2) - 2))),
        ] + (["--lang-quota", quota] if quota else []),
        log_name = "finalize.log",
        env = code_env(),
    )
    run(
        command = [
            LANGID_VENV / "bin" / "python", "-m", "pipeline.replay.langid",
            "--replay-dir", REPLAY_DIR,
            "--langid-model", LANGID_MODEL,
            "--groups", *groups,
            "--splits", "train",
            "--part", PART,
        ],
        log_name = "langid.log",
        env = code_env(),
    )


def teacher_plan(plan):
    return ",".join(f"{group}:train@{PART}" for group in topup_groups(plan = plan))


def step_teacher(base, plan):
    command = [
        PY, "-m", "pipeline.replay.teacher",
        "--mllm", MODEL,
        "--replay-dir", REPLAY_DIR,
        "--plan", teacher_plan(plan = plan),
        "--time-budget", str(TIME_BUDGET),
        "--min-free-gb", "20",
    ]
    resumable(command = command, log_name = "teacher.log", what = "top-32", base = base, plan = plan)
    run(
        command = [PY, "-m", "pipeline.replay.teacher", "--mllm", MODEL, "--replay-dir", REPLAY_DIR, "--plan", teacher_plan(plan = plan), "--verify", "4"],
        log_name = "verify.log",
        env = code_env(),
    )


def parse_run_specs(text):
    """「名称=组=权重,...;名称=...」→ {名称: 组规格}。"""
    runs = {}
    for item in text.split(";"):
        item = item.strip()
        if item:
            name, _, spec = item.partition("=")
            runs[name] = spec
    return runs


def reader_check(replay_dir, runs, part, groups, seed = 1234, ratio = 0.5):
    """用训练的读取程序检查补充的样本（见模块说明 reader），返回报告；有问题时报告的 problems 不为空。"""
    import numpy as np

    from pipeline.train.replay import Replay, parse_groups

    report = {"runs": {}, "samples": {}, "problems": []}
    checked = set()
    for name, spec in runs.items():
        replay = Replay(root = replay_dir, weights = parse_groups(spec = spec), ratio = ratio, seed = seed, loss = "kl32", norm = "asr")
        report["runs"][name] = replay.describe()
        for group_name, group in replay.groups.items():
            if group_name in checked or group_name not in groups:
                continue
            checked.add(group_name)
            names = [path.name for path in group.index_paths]
            if f"samples-{part}.jsonl" not in names:
                report["problems"].append(f"{group_name} 没有读到 samples-{part}.jsonl")
                continue
            members = np.flatnonzero(group.files == names.index(f"samples-{part}.jsonl"))
            if len(members) == 0:
                report["problems"].append(f"{group_name} 的 samples-{part}.jsonl 中没有可用样本")
                continue
            picks = {"first": int(members[0]), "last": int(members[-1]), "longest": int(members[np.argmax(group.totals[members])])}
            for label, index in picks.items():
                sample = group.sample(index = index, teacher = True, reference = True)
                record = sample["record"]
                raw_lp = np.concatenate([
                    np.asarray(group.raw.piece(number = int(record["shard"]), piece = piece, name = "lp"))[: int(piece.get("keep", piece["length"]))]
                    for piece in record["pieces"] if piece.get("gen") in ("text", "assistant")
                ])
                mass = np.exp(sample["teacher_lp"].astype(np.float64)).sum(axis = 1)
                item = {
                    "sample_id": sample["sample_id"],
                    "n_tokens": sample["n_tokens"],
                    "n_loss": sample["n_loss"],
                    "teacher_rows": int(len(sample["teacher_ids"])),
                    "top32_mass_max": round(number = float(mass.max()), ndigits = 5),
                    "top32_mass_mean": round(number = float(mass.mean()), ndigits = 5),
                    "ref_minus_vllm_lp_mean_abs": round(number = float(np.abs(sample["ref_lp"] - raw_lp).mean()), ndigits = 5),
                }
                report["samples"][f"{group_name}:{label}"] = item
                bad = (
                    item["teacher_rows"] != item["n_loss"]
                    or not np.isfinite(sample["teacher_lp"]).all()
                    or item["top32_mass_max"] > 1.001
                    # 原有数据的抽样对照（teacher --verify）平均差 0.016–0.022；明显偏大说明 Colab 上的生成环境有问题
                    or item["ref_minus_vllm_lp_mean_abs"] > 0.1
                    or sample["n_tokens"] != int(group.totals[index])
                )
                if bad:
                    report["problems"].append(f"{group_name}:{label} {item}")
    return report


def step_reader(plan):
    runs = parse_run_specs(text = RUN_SPECS)
    report = reader_check(replay_dir = REPLAY_DIR, runs = runs, part = PART, groups = topup_groups(plan = plan))
    asr_tokens = INPUTS / "asr_tokens-v2b-e0.npy"
    report["check"] = {}
    for name, spec in runs.items():
        result = subprocess.run(
            args = [PY, "-m", "pipeline.replay.topup", "check", "--asr-tokens", str(asr_tokens), "--replay-dir", str(REPLAY_DIR), "--groups", spec],
            cwd = REPO,
            env = code_env(),
            capture_output = True,
            text = True,
            check = False,
        )
        lines = result.stdout.strip().splitlines()
        report["check"][name] = json.loads(s = lines[-1]) if lines else {"error": result.stderr[-500:]}
        if result.returncode != 0:
            report["problems"].append(f"{name} 一整轮会重复取样：{report['check'][name].get('repeated')}")
    (LOCAL / "reader.json").write_text(data = json.dumps(obj = report, ensure_ascii = False, indent = 1) + "\n", encoding = "utf-8")
    STAGE.mkdir(parents = True, exist_ok = True)
    shutil.copy2(src = LOCAL / "reader.json", dst = STAGE / "reader.json")
    for name, describe in report["runs"].items():
        log(f"{name}：{json.dumps(obj = {group: {key: item[key] for key in ('samples', 'loss_tokens', 'files')} for group, item in describe['groups'].items()}, ensure_ascii = False)}")
    for name, check in report["check"].items():
        log(f"{name} 整轮模拟：{json.dumps(obj = check.get('groups', check), ensure_ascii = False)[:1200]}")
    if report["problems"]:
        raise Blocked(f"读取检查发现问题：{report['problems'][:5]}（见 {STAGE / 'reader.json'}）")
    return report


def clean_local():
    """删掉本地的 vLLM 环境、语言识别环境、参考模型和 GlotLID 模型（Drive 上有缓存与原件）。"""
    for path in (VLLM_VENV, LANGID_VENV, REF, LANGID_MODEL.parent):
        shutil.rmtree(path = path, ignore_errors = True)


def estimate(plan):
    """各步的估计分钟数与计算单元（未完成的步骤计入合计）。"""
    total = plan["estimate"]
    stages = {
        "venv": 15,
        "inputs": 5,
        "generate": total["decoded_tokens"] / DECODE_TPS / 60 + 10,
        "finalize": 15,
        "teacher": total["teacher_tokens"] / TEACHER_TPS / 60 + 5,
        "reader": 5,
    }
    remaining = {key: value for key, value in stages.items() if not is_done(key)}
    hours = sum(remaining.values()) / 60
    return {
        "stages_minutes": {key: round(number = value) for key, value in stages.items()},
        "remaining_hours": round(number = hours, ndigits = 1),
        "remaining_compute_units": round(number = hours * CU_PER_HOUR),
        "decoded_tokens": total["decoded_tokens"],
        "teacher_tokens": total["teacher_tokens"],
        "teacher_gb": round(number = total["teacher_bytes"] / 1e9, ndigits = 1),
    }


def finish(base, plan):
    """收尾：登记最后一个上传任务，等样本集合（teacher 目录以外的文件）写到 Drive，删掉本地的环境与模型，返回 0。top-32 的
    压缩包由后台的上传进程继续写，写完后 manifest 的 complete 为 true、phase 由 uploading 改为 done。"""
    set_status(phase = "uploading")
    enqueue(base = base, plan = plan, final = True)
    if not wait_uploads(text_only = True, minutes = 60):
        raise Blocked(f"样本集合（提示、索引、raw shard、samples-{PART}.jsonl）60 分钟内没有写到 Drive，见 {LOCAL / 'logs' / 'upload.log'}")
    if ENV.get("TOPUP_KEEP_LOCAL") != "1":
        clean_local()
    remaining = pending_uploads()
    if remaining:
        size = sum(item["size"] for job in remaining for item in job["files"])
        log(
            f"生成与检查已完成，后台继续上传 {len(remaining)} 个任务（原始 {size / 1e9:.2f} GB），写完后 "
            f"{PARTS / replay_parts.MANIFEST} 的 complete 为 true，status.json 的 phase 为 done"
        )
    else:
        log("全部完成")
    return 0


def main():
    global PUSHER
    restore_status()
    PUSHER = StatusPusher()
    try:
        base, plan = load_inputs()
        plan_estimate = estimate(plan = plan)
        set_status(pid = os.getpid(), session_started = time.strftime("%Y-%m-%d %H:%M:%S"), phase = "start", estimate = plan_estimate)
        log(f"补充生成 {PART}：组 {topup_groups(plan = plan)}，估计 {json.dumps(obj = plan_estimate, ensure_ascii = False)}")
        if ENV.get("TOPUP_ESTIMATE_ONLY") == "1":
            return 0
        if is_done("pack"):
            log(f"旧版本已经完成：{DRIVE / 'upload'} 下的 replay-{PART}-text.tar、replay-{PART}-teacher.tar")
            set_status(phase = "done")
            return 0
        if is_done("reader"):
            if upload_complete():
                log(f"已经完成：{PARTS / replay_parts.MANIFEST} 的 complete 为 true")
                set_status(phase = "done")
                return 0
            # 同一个会话中重新运行，只剩上传（新的会话中 reader 只在 manifest 完成后才记为完成）
            return finish(base = base, plan = plan)
        set_status(phase = "check")
        step_check(base = base, plan = plan)
        set_status(phase = "inputs")
        step_inputs(base = base, plan = plan)
        # 本地有、压缩包中还没有的文件（旧版本只同步到暂存目录的，上次停下时还没写完的）先登记，与建立环境、生成同时上传
        enqueue(base = base, plan = plan)
        set_status(phase = "venv")
        step_venv()
        for key, function in (("generate", step_generate), ("finalize", step_finalize), ("teacher", step_teacher)):
            if not is_done(key):
                set_status(phase = key)
                function(base = base, plan = plan)
                mark_done(key)
                enqueue(base = base, plan = plan)
        if not is_done("reader"):
            set_status(phase = "reader")
            step_reader(plan = plan)
            mark_done("reader")
        return finish(base = base, plan = plan)
    except Pause as reason:
        log(f"暂停：{reason}；下一个会话重新运行即可接着做")
        set_status(phase = "paused", pause_reason = str(reason))
        minutes = max(0.0, min(15.0, remaining_minutes() - 5))
        if not wait_uploads(text_only = False, minutes = minutes):
            log(f"上传队列 {minutes:.0f} 分钟内没有写完，下一个会话从已经写完的压缩包接着做")
        return 75
    except Blocked as reason:
        log(f"阻塞：{reason}")
        set_status(phase = "blocked", error = str(reason))
        return 1
    except Exception as error:  # 任何意外都记下后停止，等协调者处理
        log(f"出错：{error!r}")
        set_status(phase = "error", error = repr(error))
        return 1
    finally:
        # 最后的状态推送到 Drive，最多等 2 分钟
        PUSHER.flush(timeout = 120)


def upload_main():
    """后台的上传进程（`python -m pipeline.colab.replay_topup upload`）：降低优先级，按顺序写出队列中的压缩包。每写完一个，
    durable_done 记为 manifest 的 done；写完最后一个任务时 phase 由 uploading 改为 done。然后把状态推送到 Drive。"""
    if UPLOAD_NICE:
        os.nice(UPLOAD_NICE)

    def on_job(job, entry, manifest):
        with status_lock():
            status = read_status()
            status["durable_done"] = list(manifest["done"])
            status.pop("upload_error", None)
            status["upload"] = {
                "parts": sum(1 for item in manifest["parts"] if item.get("name")),
                "bytes": sum(item["bytes"] for item in manifest["parts"]),
                "last": job["name"],
                "pending": len(replay_parts.pending_jobs(uploads = UPLOADS)),
                "complete": bool(manifest.get("complete")),
            }
            if manifest.get("complete") and status.get("phase") == "uploading":
                status["phase"] = "done"
            write_status(status = status)
        if manifest.get("complete"):
            log(f"上传全部完成：{PARTS / replay_parts.MANIFEST} 的 complete 为 true")
        push_status()

    code = replay_parts.process_queue(
        uploads = UPLOADS,
        parts_dir = PARTS,
        threads = ZSTD_THREADS,
        level = ZSTD_LEVEL,
        on_job = on_job,
        log = log,
    )
    if code == 1:
        update_status(upload_error = f"{time.strftime('%Y-%m-%d %H:%M:%S')} 上传多次失败，见 driver.log 与 {LOCAL / 'logs' / 'upload.log'}")
        push_status()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(upload_main() if sys.argv[1:] == ["upload"] else main())
