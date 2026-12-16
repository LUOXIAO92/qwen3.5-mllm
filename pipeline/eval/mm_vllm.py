"""多模态评测（任务 #72）的 vLLM 引擎：宿主机一侧。

识图、视频、纯音频、音视频混合都由 vLLM 载入完整的融合模型（树外模型 pipeline/eval/vllm_mllm.py：语言模型与视觉塔
是 vLLM 原生的 Qwen3.5 实现，音频塔、projector 与音频 / 音视频的预处理用融合模型目录自己的代码），语言模型与
projector 换成要评测的那一份。导出目录（export_full）：融合模型 model.safetensors 中的全部张量，给了 language_model
时 model.language_model.* 换成检查点中的同名张量（规则与 pipeline/replay/export_lm.py 相同），给了 projector 时
model.audio_projector.* 换成检查点中的张量；配置、分词器、processor 配置与 trust_remote_code 的 .py 文件从融合模型
目录复制（不改动），再按 #77 修正分词器文件（pipeline/tokenizer_fix.fix_model_dir，融合模型目录已经修正过时不变）。

生成程序 pipeline/eval/mm_vllm_worker.py 默认在 docker 镜像中运行，启动方式与 gpqa_vllm 相同（WSL 的 /dev/dxg、宿主机
用户、--network none 等），另外只读挂载准备好的媒体目录；在无 Docker 环境（如 Google Colab GPU）中，也可向
run_mm_job 传入 vllm_python（或设置环境变量 MM_VLLM_PYTHON），直接以该虚拟环境的 Python 子进程原生启动
mm_vllm_worker。树外模型以 vLLM general plugin 的形式登记：任务目录中写一个只有入口点的 dist-info
（write_plugin_dist），加进 PYTHONPATH，vLLM 的每个进程启动时都会调用 pipeline.eval.vllm_mllm.register。容器名都以
vllm-t72- 开头，收到 SIGTERM / SIGINT 或出错时 docker kill；原生模式在独立进程组运行，收到信号时终止整个进程组。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from pipeline.audio_anchor import resolve_audio_timestamp_interval, write_processor_config_interval
from pipeline.eval import gpqa_vllm
from pipeline.eval.gpqa_vllm import EXPORT_MARKER, IMAGE, JOB_FILE, Stop
from pipeline.eval.text_bench import write_atomic

REPO = Path(__file__).resolve().parents[2]
PROJECTOR_PREFIX = "model.audio_projector."
# 从融合模型目录复制的文件（配置、分词器、processor 与 trust_remote_code 的代码）
COPY_SUFFIXES = (".json", ".jinja", ".py")
SKIP_FILES = ("generation_config.json",)
PLUGIN_NAME = "t72_qwen3_5_mllm"


# ---------------------------------------------------------------- 导出


def export_full(
    model_dir: Path,
    out_dir: Path,
    language_model: Path | None = None,
    projector: Path | None = None,
    audio_timestamp_interval: float | None = None,
) -> dict:
    """导出 vLLM 载入的完整融合模型目录，返回 {"tensors", "replaced", "projector"}。"""
    from safetensors import safe_open
    from safetensors.torch import save_file

    from pipeline.replay.export_lm import language_model_tensors
    from pipeline.tokenizer_fix import fix_model_dir

    out_dir = Path(out_dir)
    out_dir.mkdir(parents = True, exist_ok = True)
    tensors, replaced = language_model_tensors(mllm_dir = model_dir, language_model = language_model)
    with safe_open(filename = str(Path(model_dir) / "model.safetensors"), framework = "pt", device = "cpu") as base:
        names = list(base.keys())
        for name in names:
            if name not in tensors:
                tensors[name] = base.get_tensor(name)
    projector_count = 0
    if projector is not None:
        expected = {name for name in names if name.startswith(PROJECTOR_PREFIX)}
        with safe_open(filename = str(projector), framework = "pt", device = "cpu") as tuned:
            keys = set(tuned.keys())
            if keys != expected:
                raise ValueError(f"{projector} 的键与融合模型的 projector 不一致：缺少 {sorted(expected - keys)}，多余 {sorted(keys - expected)}")
            for name in sorted(keys):
                tensor = tuned.get_tensor(name)
                if list(tensor.shape) != list(tensors[name].shape):
                    raise ValueError(f"{name} 形状不一致：检查点 {list(tensor.shape)}，融合模型 {list(tensors[name].shape)}")
                tensors[name] = tensor.to(dtype = tensors[name].dtype)
                projector_count += 1
    save_file(tensors = tensors, filename = str(out_dir / "model.safetensors"), metadata = {"format": "pt"})
    for source in sorted(Path(model_dir).iterdir()):
        if source.is_file() and source.suffix in COPY_SUFFIXES and source.name not in SKIP_FILES:
            shutil.copy2(src = source, dst = out_dir / source.name)
    write_processor_config_interval(
        out_dir = out_dir,
        audio_timestamp_interval = audio_timestamp_interval,
    )
    fix_model_dir(model_dir = out_dir)
    generation_config = {"eos_token_id": [248044, 248046]}
    (out_dir / "generation_config.json").write_text(data = json.dumps(obj = generation_config, indent = 2) + "\n", encoding = "utf-8")
    return {"tensors": len(tensors), "replaced": replaced, "projector": projector_count}


def prepare_export(
    model_dir: Path,
    export_dir: Path,
    language_model: Path | None,
    projector: Path | None,
    log,
    audio_timestamp_interval: float | None = None,
) -> Path:
    """导出到 export_dir（来源相同、已经导出完的目录直接用），返回目录。export.json 记下来源，规则与 gpqa_vllm 相同。"""
    effective_interval = resolve_audio_timestamp_interval(
        explicit = audio_timestamp_interval,
        model_dir = model_dir,
        language_model = language_model,
        projector = projector,
    )
    source = gpqa_vllm.export_source(args = SimpleNamespace(
        model_dir = model_dir,
        config_dir = model_dir,
        language_model = language_model,
    ))
    source["kind"] = "full"
    source["projector"] = None
    if projector is not None:
        stat = Path(projector).stat()
        source["projector"] = str(Path(projector).resolve())
        source["projector_bytes"] = stat.st_size
        source["projector_mtime"] = int(stat.st_mtime)
    if effective_interval is not None:
        source["audio_timestamp_interval"] = effective_interval
    export_dir = Path(export_dir)
    marker = export_dir / EXPORT_MARKER
    if marker.exists():
        info = json.loads(s = marker.read_text(encoding = "utf-8"))
        if info.get("complete") and info.get("source") == source:
            log(f"沿用已导出的 {export_dir}")
            return export_dir
        log(f"{export_dir} 是来源不同或没有导出完的目录，删除后重新导出")
        shutil.rmtree(path = export_dir)
    elif export_dir.exists() and any(export_dir.iterdir()):
        raise RuntimeError(f"{export_dir} 已存在、不是本程序导出的目录（没有 {EXPORT_MARKER}），不覆盖")
    export_dir.mkdir(parents = True, exist_ok = True)
    gpqa_vllm.write_marker(export_dir = export_dir, source = source, complete = False)
    start = time.perf_counter()
    counts = export_full(
        model_dir = model_dir,
        out_dir = export_dir,
        language_model = language_model,
        projector = projector,
        audio_timestamp_interval = effective_interval,
    )
    seconds = round(number = time.perf_counter() - start, ndigits = 1)
    gpqa_vllm.write_marker(
        export_dir = export_dir,
        source = source,
        complete = True,
        extra = {**counts, "seconds": seconds},
    )
    anchor_note = f"，音频时间锚点 {effective_interval}s" if effective_interval is not None else ""
    log(
        f"导出 {export_dir}：{counts['tensors']} 个张量（语言模型换成检查点的 {counts['replaced']} 个，projector "
        f"{counts['projector']} 个{anchor_note}），{seconds} 秒"
    )
    return export_dir


def remove_export(export_dir: Path, log) -> None:
    gpqa_vllm.remove_marked(directory = export_dir, marker = EXPORT_MARKER, log = log, what = "导出目录")


# ---------------------------------------------------------------- 容器


def write_plugin_dist(job_dir: Path) -> Path:
    """在 <任务目录>/plugin 中写一个只有入口点的 dist-info（vllm.general_plugins → pipeline.eval.vllm_mllm:register），
    返回要加进 PYTHONPATH 的目录。不安装任何包。"""
    root = Path(job_dir) / "plugin"
    dist = root / f"{PLUGIN_NAME}-0.1.dist-info"
    dist.mkdir(parents = True, exist_ok = True)
    (dist / "METADATA").write_text(data = f"Metadata-Version: 2.1\nName: {PLUGIN_NAME}\nVersion: 0.1\n", encoding = "utf-8")
    (dist / "entry_points.txt").write_text(
        data = f"[vllm.general_plugins]\n{PLUGIN_NAME} = pipeline.eval.vllm_mllm:register\n",
        encoding = "utf-8",
    )
    return root


def container_name(kind: str, label: str | None) -> str:
    clean = re.sub(pattern = r"[^A-Za-z0-9_.-]", repl = "-", string = f"{kind}-{label or 'model'}")
    return f"vllm-t72-{clean}-{os.getpid()}"


def docker_command(
    image: str,
    model_path: Path,
    job_dir: Path,
    home: Path,
    name: str,
    library_path: str,
    mounts: list,
    module: str = "pipeline.eval.mm_vllm_worker",
) -> list:
    """在镜像中运行生成程序的 docker run 命令；mounts 为另外只读挂载的目录（媒体文件）。"""
    library = f"{gpqa_vllm.WSL_LIB}/lib" + (f":{library_path}" if library_path else "")
    command = [
        "docker", "run", "--rm", "--init",
        "--name", name,
        "--device", gpqa_vllm.WSL_DEVICE,
        "-v", f"{gpqa_vllm.WSL_LIB}:{gpqa_vllm.WSL_LIB}:ro",
        "--ipc=host",
        "--network", "none",
        "-u", f"{os.getuid()}:{os.getgid()}",
    ]
    environment = {
        "LD_LIBRARY_PATH": library,
        "HOME": str(home),
        "USER": "vllm",
        "LOGNAME": "vllm",
        "PYTHONPATH": f"{REPO}:{Path(job_dir).resolve() / 'plugin'}",
        "PYTHONUNBUFFERED": "1",
        "HF_HUB_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    }
    for key, value in environment.items():
        command += ["-e", f"{key}={value}"]
    volumes = [(REPO, "ro"), (Path(model_path).resolve(), "ro"), (Path(job_dir).resolve(), "rw"), (Path(home).resolve(), "rw")]
    volumes += [(Path(path).resolve(), "ro") for path in mounts]
    seen = set()
    for path, mode in volumes:
        if path in seen:
            continue
        seen.add(path)
        command += ["-v", f"{path}:{path}:{mode}"]
    command += [
        "-w", str(REPO),
        "--entrypoint", "python3",
        image,
        "-m", module,
        "--job-dir", str(Path(job_dir).resolve()),
    ]
    return command


def resolve_vllm_python(vllm_python: Path | str | None = None) -> Path | None:
    """解析原生 vLLM Python 路径：优先采用显式参数，否则检查非空环境变量 MM_VLLM_PYTHON。"""
    if vllm_python is not None and str(vllm_python).strip():
        return Path(vllm_python)
    env_python = os.environ.get("MM_VLLM_PYTHON", "").strip()
    return Path(env_python) if env_python else None


def native_command(
    vllm_python: Path,
    job_dir: Path,
    module: str = "pipeline.eval.mm_vllm_worker",
    home: Path | None = None,
) -> tuple[list[str], dict[str, str]]:
    """构造无 Docker 环境下直接调用本地 vLLM 虚拟环境 Python 的命令与环境变量。"""
    resolved_job = Path(job_dir).resolve()
    command = [
        str(vllm_python),
        "-m",
        module,
        "--job-dir",
        str(resolved_job),
    ]
    env = dict(os.environ)
    plugin_dir = resolved_job / "plugin"
    pythonpath_parts = [str(REPO), str(plugin_dir)]
    existing_pythonpath = env.get("PYTHONPATH", "").strip()
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["VLLM_NO_USAGE_STATS"] = "1"
    env["DO_NOT_TRACK"] = "1"
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    if home is not None:
        env["HOME"] = str(Path(home).resolve())
    return command, env


def _terminate_process_group(process: subprocess.Popen, pgid: int, timeout: float = 30.0) -> None:
    """向子进程组发送 SIGTERM 等待退出，超时后发送 SIGKILL 强制终止。"""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout = timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def run_native_worker(command: list[str], env: dict[str, str], log) -> int:
    """在独立进程组中直接启动本地 vLLM worker 子进程，实时输出并在收到 Stop 时终止整个进程组。"""
    process = subprocess.Popen(
        args = command,
        cwd = REPO,
        stdin = subprocess.DEVNULL,
        env = env,
        start_new_session = True,
    )
    pgid = process.pid
    try:
        return process.wait()
    except Stop:
        log(f"结束原生生成进程组 {pgid}")
        _terminate_process_group(process = process, pgid = pgid)
        raise
    except BaseException:
        if process.poll() is None:
            _terminate_process_group(process = process, pgid = pgid)
        raise


def read_results(job_dir: Path, indices: list) -> tuple:
    engine_path = Path(job_dir) / "engine.json"
    if not engine_path.exists():
        raise RuntimeError(f"生成程序没有写出 {engine_path}")
    results = {}
    with open(file = Path(job_dir) / "results.jsonl", encoding = "utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(s = line)
                results[int(row["index"])] = row
    missing = [index for index in indices if index not in results]
    if missing:
        raise RuntimeError(f"有 {len(missing)} 条没有结果：{missing[:10]}")
    return results, json.loads(s = engine_path.read_text(encoding = "utf-8"))


def run_mm_job(
    model_path: Path,
    requests: list,
    settings: dict,
    job_dir: Path,
    home: Path,
    mounts: list,
    kind: str,
    label: str,
    log,
    image: str = IMAGE,
    keep_job: bool = False,
    llm_bridge: dict | None = None,
    vllm_python: Path | None = None,
) -> tuple:
    """写任务目录，运行 mm_vllm_worker，读回结果。返回 (results {index: 行}, engine.json 的内容)。

    vllm_python（可选，或环境变量 MM_VLLM_PYTHON）：给出时跳过 Docker，直接用本地 vLLM 虚拟环境 Python
    原生运行 mm_vllm_worker；为 None 时沿用原有 Docker 容器模式。

    llm_bridge（可选）：LLM 重复判定的连接设置 {base_url, model, api_key, reasoning_effort, workers}；给出时运行期间在
    宿主机上转发判定请求（pipeline/eval/llm_repeat.Bridge）。这些设置不写进任务目录，API key 不进子进程环境。

    收到 SIGTERM / SIGINT 时抛出 gpqa_vllm.Stop（容器或原生进程组已结束）；成功且没有 keep_job 时删除任务目录。
    """
    from pipeline.eval.vllm_host import prepare_job_dir, write_requests

    native_python = resolve_vllm_python(vllm_python = vllm_python)

    def on_signal(signum, frame):
        raise Stop(signum = signum)

    previous = {signum: signal.signal(signum, on_signal) for signum in (signal.SIGTERM, signal.SIGINT)}
    info = None
    try:
        job_dir = prepare_job_dir(job_dir = job_dir)
        job = {"model": str(Path(model_path).resolve()), **settings}
        write_requests(job_dir = job_dir, requests = requests, job = job)
        write_plugin_dist(job_dir = job_dir)
        Path(home).mkdir(parents = True, exist_ok = True)
        if native_python is not None:
            command, env = native_command(
                vllm_python = native_python,
                job_dir = job_dir,
                home = home,
            )
            log(f"启动生成程序（原生 {native_python}），{len(requests)} 条请求")
        else:
            info = gpqa_vllm.image_info(image = image)
            name = container_name(kind = kind, label = label)
            command = docker_command(
                image = image,
                model_path = model_path,
                job_dir = job_dir,
                home = home,
                name = name,
                library_path = info["ld_library_path"],
                mounts = mounts,
            )
            log(f"启动生成程序（容器 {name}），{len(requests)} 条请求")
        bridge = None
        if llm_bridge is not None:
            from pipeline.eval.llm_repeat import Bridge, Checker

            checker = Checker(
                base_url = llm_bridge["base_url"],
                model = llm_bridge["model"],
                api_key = llm_bridge.get("api_key"),
                reasoning_effort = llm_bridge.get("reasoning_effort"),
                **({"prompt_version": llm_bridge["prompt_version"]} if llm_bridge.get("prompt_version") is not None else {}),
            )
            bridge = Bridge(
                checker = checker,
                llm_dir = Path(job_dir) / "llm",
                workers = int(llm_bridge.get("workers", 8)),
                log = log,
            )
            bridge.start()
        try:
            if native_python is not None:
                code = run_native_worker(command = command, env = env, log = log)
            else:
                code = gpqa_vllm.run_worker(command = command, name = name, log = log)
        finally:
            if bridge is not None:
                bridge.stop()
        if code != 0:
            raise RuntimeError(f"生成程序退出码 {code}，任务目录 {job_dir} 保留")
        results, engine = read_results(job_dir = job_dir, indices = [request["index"] for request in requests])
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if native_python is not None:
        engine["mode"] = "native"
        engine["vllm_python"] = str(native_python)
    else:
        engine["image"] = image
        engine["image_id"] = info["id"]
    if not keep_job:
        gpqa_vllm.remove_marked(
            directory = job_dir,
            marker = JOB_FILE,
            log = log,
            what = "任务目录",
        )
    return results, engine
