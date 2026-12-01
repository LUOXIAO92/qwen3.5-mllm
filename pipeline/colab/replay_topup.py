"""#71 自生成回放的补充生成（topup1，用户 2026-12-01）在 Colab 上的无人值守流程：为一整轮的全量微调补足 cont_raw、free_raw、
free_sys_chat、free_sys_chat_think 四组的训练数据（目标与提示由本机的 `pipeline/replay/topup.py` 算好、写好），生成后打包到
Google Drive，供以后的会话由 `setup.sh` 解开。生成的设置与原有数据完全相同：同一个参考模型（本机导出的 ref-lm）、vLLM 0.28.0、
温度 1、不设 top-k / top-p、每条最多 16,384 个生成 token、有循环的样本整条丢弃、带系统提示的组按元指令写系统提示并按语言
截取同样多的条数、GlotLID 判断语言、参考模型的 top-32 与 log-sum-exp。原有文件都不改动，补充的样本写在新的文件里
（`pipeline/replay/store.py`「补充生成」），训练的读取程序自动把它们接在原有样本后面。

步骤（完成的步骤记在 Drive 上 <暂存目录>/status.json 的 done 中，重新运行时跳过；本地盘上的东西每个会话重建）：

1. check：核对 setup.sh 解出的原有回放数据与本机相同（base.json：各组 raw、teacher 的 shard 编号，生成记录数，samples.jsonl
   的行数），补充生成的 shard 才会接着编号。
2. inputs（每个会话）：把 <输入目录>/prompts/ 中的补充提示复制到各组的 train/ 下，参考模型目录 ref-lm 和 GlotLID 模型复制到
   本地盘；新的会话里再从暂存目录取回已经生成的文件。
3. venv（每个会话）：vLLM 环境 envs/replay-vllm（requirements-vllm.txt，安装包缓存在 $DRIVE_DIR/wheels-vllm/）与语言识别环境
   envs/langid（uv 下载的 Python 3.12，requirements-langid.txt，缓存在 $DRIVE_DIR/wheels-vllm/langid/）。
4. generate：`pipeline.replay.generate`，计划、目标与先验取自 plan.json，`--drop-loops --topk 0 --count-closed-think
   --resample-system 4 --resample-user 4`（与 run.sh 的丢弃循环模式相同）。每段 TOPUP_TIME_BUDGET 秒，段与段之间把新文件同步到
   暂存目录，会话中断时最多损失一段。
5. finalize：`finalize --drop-loops --part topup1`，带系统提示的两组加 plan.json 中的 `--lang-quota`（每种语言保留同样多的条数）；
   `langid --part topup1`。
6. teacher：在训练环境 envs/mllm-train 中计算补充样本的 top-32（`--plan ...@topup1`），每段结束后同步；`--verify 4` 抽样对照。
7. reader：用训练的读取程序读入两个一整轮运行的回放组，记下 describe()，对每组补充部分的第一条、最后一条和最长的一条做
   `sample(teacher = True, reference = True)` 检查；`topup check` 按每步的 ASR token 数模拟一整轮，确认两个运行都不重复取样。
8. pack：把补充的文件（路径相对 $DATASET）打成 replay-topup1-text.tar（提示、索引、raw shard）和 replay-topup1-teacher.tar
   （teacher shard 与记录），先写 .tmp 再改名到 $DRIVE_DIR/upload/，核对 tar 中每个成员的大小与本地文件相同；最后删掉本地的
   vLLM 环境、语言识别环境、ref-lm 和 GlotLID 模型（TOPUP_KEEP_LOCAL=1 时保留），给同一会话里接着做的训练腾出磁盘。

环境变量：REPO、WORK_DIR、DRIVE_DIR、DATASET、PY（训练环境的 python，setup.sh 建立）。可选：TOPUP_PART（默认 topup1）、
TOPUP_INPUTS（默认 $DRIVE_DIR/upload/replay-topup-inputs）、TOPUP_STAGE（默认 $DRIVE_DIR/replay-topup1）、TOPUP_TIME_BUDGET
（generate 与 teacher 每段的秒数，默认 3600）、TOPUP_MAX_NUM_SEQS（默认 512）、TOPUP_GPU_MEMORY_UTILIZATION（默认 0.88）、
TOPUP_DECODE_TPS（估计用的解码速度，默认 10000 token/s）、TOPUP_CU_PER_HOUR（默认 10）、TOPUP_ESTIMATE_ONLY=1（只打印估计）、
TOPUP_KEEP_LOCAL=1、TOPUP_RUNS（reader 与 check 用的运行，默认两个一整轮运行的回放组）。

用法（Colab 单元格中，环境变量已设置、setup.sh 已运行；见 pipeline/colab/README.md「回放数据的补充生成」）：

    subprocess.Popen([os.environ["PY"], "-m", "pipeline.colab.replay_topup"], cwd = REPO, start_new_session = True, ...)

退出码：0 全部完成，1 出错（status.json 的 error），75 时限前停下（下一个会话重新运行即可接着做）。
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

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
UPLOAD = DRIVE / "upload"
TIME_BUDGET = int(ENV.get("TOPUP_TIME_BUDGET", "3600"))
MAX_NUM_SEQS = ENV.get("TOPUP_MAX_NUM_SEQS", "512")
GPU_MEMORY_UTILIZATION = ENV.get("TOPUP_GPU_MEMORY_UTILIZATION", "0.88")
DECODE_TPS = float(ENV.get("TOPUP_DECODE_TPS", "10000"))
TEACHER_TPS = 30000.0
CU_PER_HOUR = float(ENV.get("TOPUP_CU_PER_HOUR", "10"))
DEADLINE_HOURS = float(ENV.get("TOPUP_DEADLINE_HOURS", "23"))
STARTED = time.time()
# 读取检查与整轮模拟用的运行：c_runs.py 中两个一整轮运行的回放组
DEFAULT_RUNS = (
    "c-sys-kl32tail-lr5e-6-full=cont_raw=2,free_sys_chat=1,free_sys_chat_think=1;"
    "c-frmix-kl32tail-lr5e-6-full=free_raw=4,free_chat=1,free_sys_chat=1,free_sys_chat_think=1,cont_raw=1"
)
RUN_SPECS = ENV.get("TOPUP_RUNS", DEFAULT_RUNS)
TEXT_TAR = f"replay-{PART}-text.tar"
TEACHER_TAR = f"replay-{PART}-teacher.tar"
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


def read_status():
    path = LOCAL / "status.json"
    return json.loads(s = path.read_text(encoding = "utf-8")) if path.exists() else {}


def push_status():
    STAGE.mkdir(parents = True, exist_ok = True)
    for name in ("status.json", "driver.log"):
        if (LOCAL / name).exists():
            shutil.copy2(src = LOCAL / name, dst = STAGE / name)


def set_status(**fields):
    status = read_status()
    status.update(fields)
    status["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    LOCAL.mkdir(parents = True, exist_ok = True)
    (LOCAL / "status.json").write_text(data = json.dumps(obj = status, ensure_ascii = False, indent = 1), encoding = "utf-8")
    push_status()


def restore_status():
    """新会话本地没有状态时，从 Drive 取回。"""
    LOCAL.mkdir(parents = True, exist_ok = True)
    for name in ("status.json", "driver.log"):
        if not (LOCAL / name).exists() and (STAGE / name).exists():
            shutil.copy2(src = STAGE / name, dst = LOCAL / name)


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
    """按清单（相对路径）把 source 下的文件同步到 target，分两次：先同步数据文件，再同步 .jsonl（shard 索引、top-32 的
    进度、样本索引等）。中途断开时，索引或进度不会指向没有同步过去的数据（多出的数据由 generate 的 repair 截掉，或在
    取回时删掉，top-32 没有记进度的样本重新计算）。rsync 先写临时文件再改名，单个文件不会只有一半。"""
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


def sync_stage(base, plan):
    """把本地补充生成的文件同步到 Drive 的暂存目录；本地已经没有的在途文件（inflight）从暂存目录删掉。"""
    groups = topup_groups(plan = plan)
    files = new_files(dataset = DATASET, base = base, groups = groups, part = PART, inflight = True)
    code = rsync_files(source = DATASET, target = STAGE / "stage", files = files)
    if code != 0:
        raise Blocked(f"同步到暂存目录失败（rsync 退出码 {code}）")
    for group in groups:
        name = Path(REPLAY_REL) / group / "train" / "raw" / f"inflight-{PART}.pkl"
        if not (DATASET / name).exists() and (STAGE / "stage" / name).exists():
            (STAGE / "stage" / name).unlink()
    return len(files)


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


def restore_stage(base, plan):
    """新的会话：从暂存目录取回已经生成的文件（本地已有的不覆盖），再删掉没有索引的 shard 数据。"""
    stage = STAGE / "stage"
    if not stage.is_dir():
        return 0
    files = sorted(str(path.relative_to(stage)) for path in stage.rglob(pattern = "*") if path.is_file())
    if rsync_files(source = stage, target = DATASET, files = files, ignore_existing = True) != 0:
        raise Blocked("从暂存目录取回文件失败")
    removed = drop_orphan_shards(dataset = DATASET, base = base, groups = topup_groups(plan = plan))
    if removed:
        log(f"删掉没有索引的 shard 数据：{removed}")
    return len(files)


def step_check(base, plan):
    """原有数据与本机相同（base.json）；输入齐全。"""
    from pipeline.replay.store import list_shards, read_all_records

    problems = []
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
    """每个会话：补充提示放进各组目录（与 Drive 上的输入逐字节相同），参考模型与 GlotLID 复制到本地盘，从暂存目录取回已生成的文件。"""
    for group in topup_groups(plan = plan):
        source = INPUTS / "prompts" / group / "train" / f"prompts-{PART}.jsonl"
        target = REPLAY_DIR / group / "train" / source.name
        if not target.exists() or digest(path = target) != digest(path = source):
            shutil.copy2(src = source, dst = str(target) + ".tmp")
            os.replace(src = str(target) + ".tmp", dst = target)
    copy_tree(source = INPUTS / "ref-lm", target = REF)
    copy_tree(source = INPUTS / "glotlid", target = LANGID_MODEL.parent)
    restored = restore_stage(base = base, plan = plan)
    log(f"输入已就位：补充提示 {len(topup_groups(plan = plan))} 组，参考模型 {REF}，从暂存目录取回 {restored} 个文件")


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
    """反复运行一个可续跑的命令（退出码 0 完成，3 时间用完待续跑），每段结束后同步到暂存目录。"""
    while True:
        if remaining_minutes() < TIME_BUDGET / 60 + 20:
            raise Pause(f"会话剩余约 {remaining_minutes():.0f} 分钟，不够再做一段{what}")
        start = time.time()
        code = run(command = command, log_name = log_name, env = code_env(), check = False)
        files = sync_stage(base = base, plan = plan)
        log(f"{what}：本段 {(time.time() - start) / 60:.1f} 分钟，退出码 {code}，暂存 {files} 个文件")
        if code == 0:
            return
        if code != 3:
            raise Blocked(f"{what}出错（退出码 {code}），见 {LOCAL / 'logs' / log_name}")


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
    sync_stage(base = base, plan = plan)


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
    sync_stage(base = base, plan = plan)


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


def tar_members(path):
    with tarfile.open(name = path, mode = "r") as handle:
        return {member.name: member.size for member in handle.getmembers() if member.isfile()}


def pack_tar(files, name, dataset = None, upload = None):
    """把 files（相对 dataset，默认 $DATASET）打成 <upload>/<name>（默认 $DRIVE_DIR/upload/）：先写 .tmp，核对成员与本地文件的
    大小后改名。返回字节数。"""
    dataset = Path(DATASET if dataset is None else dataset)
    upload = Path(UPLOAD if upload is None else upload)
    LOCAL.mkdir(parents = True, exist_ok = True)
    listing = LOCAL / f"{name}.files"
    listing.write_text(data = "".join(f"{path}\n" for path in files), encoding = "utf-8")
    upload.mkdir(parents = True, exist_ok = True)
    target = upload / name
    tmp = upload / (name + ".tmp")
    run(command = ["tar", "-C", dataset, "-cf", tmp, "-T", listing], log_name = "pack.log")
    members = tar_members(path = tmp)
    expected = {path: (dataset / path).stat().st_size for path in files}
    if members != expected:
        missing = sorted(set(expected) - set(members))[:5]
        raise Blocked(f"{tmp} 的成员与本地文件不一致（缺 {missing}）")
    os.replace(src = tmp, dst = target)
    return target.stat().st_size


def step_pack(base, plan):
    groups = topup_groups(plan = plan)
    text = new_files(dataset = DATASET, base = base, groups = groups, part = PART, kind = "text")
    teacher = new_files(dataset = DATASET, base = base, groups = groups, part = PART, kind = "teacher")
    if any(path.endswith(".pkl") for path in text):
        raise Blocked("还有在途的样本（inflight），生成没有完成")
    sizes = {TEXT_TAR: pack_tar(files = text, name = TEXT_TAR), TEACHER_TAR: pack_tar(files = teacher, name = TEACHER_TAR)}
    log(f"已写出 {UPLOAD / TEXT_TAR}（{sizes[TEXT_TAR] / 1e9:.2f} GB，{len(text)} 个文件）与 {UPLOAD / TEACHER_TAR}（{sizes[TEACHER_TAR] / 1e9:.2f} GB，{len(teacher)} 个文件）")
    return sizes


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
        "pack": 15,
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


def main():
    restore_status()
    try:
        base, plan = load_inputs()
        plan_estimate = estimate(plan = plan)
        set_status(pid = os.getpid(), session_started = time.strftime("%Y-%m-%d %H:%M:%S"), phase = "start", estimate = plan_estimate)
        log(f"补充生成 {PART}：组 {topup_groups(plan = plan)}，估计 {json.dumps(obj = plan_estimate, ensure_ascii = False)}")
        if ENV.get("TOPUP_ESTIMATE_ONLY") == "1":
            return 0
        if is_done("pack"):
            log(f"已经完成：{UPLOAD / TEXT_TAR}、{UPLOAD / TEACHER_TAR}")
            set_status(phase = "done")
            return 0
        set_status(phase = "check")
        step_check(base = base, plan = plan)
        set_status(phase = "inputs")
        step_inputs(base = base, plan = plan)
        set_status(phase = "venv")
        step_venv()
        for key, function in (("generate", step_generate), ("finalize", step_finalize), ("teacher", step_teacher)):
            if not is_done(key):
                set_status(phase = key)
                function(base = base, plan = plan)
                mark_done(key)
        if not is_done("reader"):
            set_status(phase = "reader")
            step_reader(plan = plan)
            mark_done("reader")
        set_status(phase = "pack")
        sizes = step_pack(base = base, plan = plan)
        mark_done("pack", tars = {name: size for name, size in sizes.items()})
        if ENV.get("TOPUP_KEEP_LOCAL") != "1":
            clean_local()
        set_status(phase = "done")
        log("全部完成")
        return 0
    except Pause as reason:
        log(f"暂停：{reason}；下一个会话重新运行即可接着做")
        set_status(phase = "paused", pause_reason = str(reason))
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
        push_status()


if __name__ == "__main__":
    sys.exit(main())
