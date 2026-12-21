"""从 Hugging Face 数据集仓库或公开直链流式下载文件到 F 盘原始语料目录（纯标准库，零本地缓存膨胀）。

WSL 下把数据存放在 /mnt/f（NTFS）时，huggingface_hub 的 local_dir 会先写一份 .cache 再复制一份，导致双倍写盘。
本模块直接通过带鉴权的 HTTPS 流（64 MB 写缓冲）下载到目标路径的 .part 临时文件，核对字节数与远端树元数据一致后原子改名，
支持断点跳过已完整文件，并支持排除 v2b 已用过的分片文件名。
"""

import argparse
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WRITE_BUFFER = 64 * 1024 * 1024


def read_hf_token() -> str:
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    if token_path.exists():
        return token_path.read_text(encoding = "utf-8").strip()
    return ""


def hf_list_files(repo: str, subpath: str = "", token: str = "") -> list[dict]:
    """返回指定目录下全部文件项 [{path, size}]。"""
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main" + (f"/{subpath.strip('/')}" if subpath else "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = urllib.request.Request(url = url, headers = headers)
    with urllib.request.urlopen(url = req, timeout = 30) as resp:
        items = json.loads(s = resp.read().decode(encoding = "utf-8"))
    return [
        {"path": item["path"], "size": int(item.get("size") or (item.get("lfs") or {}).get("size") or 0)}
        for item in items
        if item.get("type") == "file"
    ]


def used_shards_from_selected(selected_jsonl: Path) -> set[str]:
    """从已有 selected.jsonl 提取 source_ref 中用过的分片文件名。"""
    used = set()
    if not selected_jsonl.exists():
        return used
    with open(file = selected_jsonl, mode = "r", encoding = "utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(s = line)
                ref = str(row.get("source_ref") or "")
                if ref:
                    used.add(ref.split(":", 1)[0])
    return used


def download_one(url: str, dst: Path, expected_size: int = 0, token: str = "") -> tuple[str, int]:
    """流式下载单个文件，已存在且大小匹配时直接跳过。"""
    if dst.exists() and (expected_size <= 0 or dst.stat().st_size == expected_size):
        return str(dst), dst.stat().st_size
    dst.parent.mkdir(parents = True, exist_ok = True)
    part = dst.with_name(name = dst.name + ".part")
    headers = {"User-Agent": "qwen3.5-asr-v2c/1.0"}
    if token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url = url, headers = headers)
    written = 0
    with urllib.request.urlopen(url = req, timeout = 120) as resp:
        remote_len = int(resp.headers.get("Content-Length") or 0)
        target_size = expected_size or remote_len
        with open(file = part, mode = "wb", buffering = WRITE_BUFFER) as out:
            while True:
                chunk = resp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                written += len(chunk)
            out.flush()
    if target_size > 0 and written != target_size:
        part.unlink(missing_ok = True)
        raise IOError(f"{dst.name} 下载字节数 {written} != 预期 {target_size}")
    part.replace(dst)
    return str(dst), written


def fetch_repo_files(
    repo: str,
    out_dir: Path,
    subpath: str = "",
    prefix: str = "",
    suffix: str = "",
    exclude_selected: Path | None = None,
    max_files: int = 0,
    workers: int = 4,
) -> dict:
    token = read_hf_token()
    files = hf_list_files(repo = repo, subpath = subpath, token = token)
    excluded = used_shards_from_selected(selected_jsonl = exclude_selected) if exclude_selected else set()
    chosen = []
    for item in sorted(files, key = lambda x: x["path"]):
        name = Path(item["path"]).name
        if prefix and not name.startswith(prefix):
            continue
        if suffix and not name.endswith(suffix):
            continue
        if name in excluded:
            continue
        chosen.append(item)
        if max_files > 0 and len(chosen) >= max_files:
            break

    total_bytes = 0
    errors = {}
    with ThreadPoolExecutor(max_workers = workers) as pool:
        futs = {
            pool.submit(
                download_one,
                url = f"https://huggingface.co/datasets/{repo}/resolve/main/{item['path']}",
                dst = out_dir / item["path"],
                expected_size = item["size"],
                token = token,
            ): item["path"]
            for item in chosen
        }
        for done, fut in enumerate(as_completed(futs), start = 1):
            rel = futs[fut]
            try:
                _, nbytes = fut.result()
                total_bytes += nbytes
            except Exception as err:
                errors[rel] = str(err)
            if done % 5 == 0 or done == len(chosen):
                print(
                    f"[fetch {repo}] {done}/{len(chosen)} 文件，累计 {total_bytes / 1e9:.2f} GB，失败 {len(errors)}",
                    flush = True,
                )
    if errors:
        raise RuntimeError(f"{repo} 下载失败 {len(errors)} 项：{list(errors.items())[:5]}")
    return {"repo": repo, "files": len(chosen), "gb": round(total_bytes / 1e9, 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description = "流式下载 HF 数据集分片或直链压缩包到 F 盘")
    sub = parser.add_subparsers(dest = "cmd", required = True)

    p_hf = sub.add_parser("hf")
    p_hf.add_argument("--repo", required = True)
    p_hf.add_argument("--out-dir", required = True, type = Path)
    p_hf.add_argument("--subpath", default = "")
    p_hf.add_argument("--prefix", default = "")
    p_hf.add_argument("--suffix", default = "")
    p_hf.add_argument("--exclude-selected", type = Path, default = None)
    p_hf.add_argument("--max-files", type = int, default = 0)
    p_hf.add_argument("--workers", type = int, default = 4)

    p_url = sub.add_parser("url")
    p_url.add_argument("--url", required = True)
    p_url.add_argument("--dst", required = True, type = Path)

    args = parser.parse_args()
    if args.cmd == "hf":
        res = fetch_repo_files(
            repo = args.repo,
            out_dir = args.out_dir,
            subpath = args.subpath,
            prefix = args.prefix,
            suffix = args.suffix,
            exclude_selected = args.exclude_selected,
            max_files = args.max_files,
            workers = args.workers,
        )
    else:
        path_str, nbytes = download_one(url = args.url, dst = args.dst, token = read_hf_token())
        res = {"dst": path_str, "gb": round(nbytes / 1e9, 3)}
    print(json.dumps(obj = res, ensure_ascii = False))


if __name__ == "__main__":
    main()
