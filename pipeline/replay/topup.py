"""自生成回放的补充生成（#71，用户 2026-12-01）：为一整轮（v2b 共 317,483 步）的全量微调补足回放数据，使一次训练中
任何回放样本都不重复。生成本身在 Colab 上进行（`pipeline/colab/replay_topup.py`），这里是只用 CPU 的准备与核对：

    python -m pipeline.replay.topup asr-tokens --run-config <已有运行的 train_config.json> --model-dir <2B 融合模型目录> \
        --out <工作目录>/data/T71t/asr_tokens.npy --check-log <同一运行的 replay_log.jsonl>
    python -m pipeline.replay.topup plan --asr-tokens <asr_tokens.npy> --replay-dir $DATASET/text/qwen3.5-asr/replay-noloop \
        --run c-sys=cont_raw=2,free_sys_chat=1,free_sys_chat_think=1 --run c-frmix=free_raw=4,free_chat=1,... --out plan.json
    python -m pipeline.replay.topup prompts --plan plan.json --replay-dir <回放目录> --model <参考模型目录> --out-dir <输出目录>
    python -m pipeline.replay.topup base --replay-dir <回放目录> --groups ... --out base.json
    python -m pipeline.replay.topup check --asr-tokens <asr_tokens.npy> --replay-dir <回放目录> --groups cont_raw=2,... --ratio 0.5

- `asr-tokens`：用训练程序自己的函数算出训练计划（读清单、选训练目标、抽样权重、按时长分批，与分片打包相同），每一步
  ASR 计损失的 token 数 A 是这一步各条样本目标文本的 token 数加 1（纯续写格式结尾的 `<|endoftext|>`，空目标样本只有它），
  与训练时数出的个数相同。给出 `--check-log` 时与那次运行 `replay_log.jsonl` 中记下的逐步个数核对（日志第 s 步对应计划的
  第 s − 1 步），不一致就停止。
- `plan`：按每步的 A 用训练的抽样器（`pipeline.train.replay.ReplaySampler`）模拟一整轮，得到每个运行每组取走的损失 token 数。
  一组不重复的条件是取走的不超过样本池（抽样器每组按打乱的顺序取，取完一遍才重复）。各运行取最大的需求，乘以 1 加余量
  （默认 8%）减去现有样本池，就是这一组要补的损失 token 数；再按现有数据换算成生成目标：无模板两组（cont_raw、free_raw）的
  损失 token 就是生成 token，作为 generate 的保留 token 目标；带系统提示的两组按每种语言均衡的条数给出（每条保留样本的
  平均损失 token 数取自现有数据），提示条数按各语言现有的保留率补到期望保留数比配额多 2.5 个标准差（与 2026-11-28 补提示
  的做法相同）。
- `prompts`：写出补充生成的提示清单 `<组>/train/prompts-<部分>.jsonl`（部分默认 topup1）。cont_raw、free_raw 取原提示清单中
  还没有生成过的行（按原来的顺序，原清单按语言交错排列、文档开头互不相同，free_raw 的第一个 token 已按参考模型的分布抽好），
  只加上 `part` 字段，编号不变；带系统提示的两组按元指令新抽（`prompts.meta_rows`，种子与原清单不同），编号接在原清单之后。
  原有文件都不改动。
- `base`：记下各组 train 划分现有的 raw shard 编号、索引行数和样本数。Colab 上先核对解出的数据与本机相同，补充生成的 shard
  才会接着编号，不与原有的重名。
- `check`：用回放目录中现有的样本（`samples.jsonl` 与补充的 `samples-*.jsonl`）模拟一整轮，列出会重复取样的组。

补充的样本与原有样本用同一个参考模型、同样的采样设置、循环检查和整条丢弃规则、16k 上限、语言识别和 top-32 生成，
存放格式见 `store.py`「补充生成」。
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

# 补充生成的部分名称：提示清单、索引和进度文件都以它为后缀
DEFAULT_PART = "topup1"
DEFAULT_MARGIN = 0.08
# 带系统提示的组补提示时，期望保留数比配额多这么多个标准差（2026-11-28 补提示的做法）
SAFETY_SD = 2.5
NO_TEMPLATE_GROUPS = ("cont_raw", "free_raw")
SYSTEM_GROUPS = ("free_sys_chat", "free_sys_chat_think")


def epoch_asr_tokens(run_config, model_dir, epoch = 0, batch_size = 20000):
    """一整轮中每一步 ASR 计损失的 token 数（int64 数组，下标为计划中的步，从 0 开始）。"""
    from transformers import AutoTokenizer

    from pipeline.colab.pack_shards import plan_settings, training_plan
    from pipeline.tokenizer_fix import check_tokenizer
    from pipeline.train.data import training_targets
    from pipeline.train.shards import plan_batches

    settings = plan_settings(run_config = run_config)
    if getattr(settings, "prompt_format", "chat") != "cpt":
        config = json.loads(s = Path(run_config).read_text(encoding = "utf-8"))
        if config.get("prompt_format") != "cpt":
            raise SystemExit("只支持纯续写格式（cpt）的训练：每条样本计损失的 token 为目标文本加 <|endoftext|>")
    rows, plan = training_plan(settings = settings)
    targets, _ = training_targets(rows = rows, target = settings.target)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code = True)
    check_tokenizer(tokenizer = tokenizer, source = model_dir)
    counts = np.ones(shape = len(targets), dtype = np.int64)
    for start in range(0, len(targets), batch_size):
        chunk = targets[start: start + batch_size]
        encoded = tokenizer(chunk, add_special_tokens = False)["input_ids"]
        counts[start: start + len(chunk)] += np.fromiter((len(ids) for ids in encoded), dtype = np.int64, count = len(chunk))
    # 训练时读取的样本中，目标字数除以时长超过 --max-target-chars-per-second 的跳过（data.TranscriptionDataset），不计入；
    # 读不出的音频（个别损坏的文件）同样跳过，但要解码才知道，这里照常计入，所以算出的数只会比实际略多
    config = json.loads(s = Path(run_config).read_text(encoding = "utf-8"))
    limit = config.get("max_target_chars_per_second", settings.max_target_chars_per_second) or None
    skipped = 0
    if limit is not None:
        for index, (row, text) in enumerate(zip(rows, targets)):
            if len(text) > limit * float(row["duration_s"]):
                counts[index] = 0
                skipped += 1
    steps = {}
    for step, indices in plan_batches(plan = plan, epoch = epoch, grad_accum = settings.grad_accum):
        steps[step] = steps.get(step, 0) + int(counts[indices].sum())
    first = min(steps)
    tokens = np.zeros(shape = max(steps) - first + 1, dtype = np.int64)
    for step, value in steps.items():
        tokens[step - first] = value
    info = {
        "first_step": first,
        "rows": len(rows),
        "skipped_rows": skipped,
        "steps": len(tokens),
        "total": int(tokens.sum()),
    }
    return tokens, info


# 核对时容许的不同：算出的数比日志多（读不出的音频在训练时被跳过），这样的步不超过核对步数的千分之一
MAX_SKIPPED_SHARE = 0.001


def check_against_log(tokens, log_path):
    """与一次运行的 replay_log.jsonl 逐步核对（日志第 s 步是计划的第 s − 1 步）。

    返回 {"steps": 核对的步数, "logged_total", "computed_total", "over": 算出的比日志多的步数与多出的 token 数,
    "error": 不能接受的第一处不同（日志比算出的多，或超出计划的步）或 None}。
    """
    result = {"steps": 0, "logged_total": 0, "computed_total": 0, "over_steps": 0, "over_tokens": 0, "error": None}
    with open(file = log_path, encoding = "utf-8") as handle:
        for line in handle:
            record = json.loads(s = line)
            step = int(record["step"]) - 1
            logged = int(record["asr_tokens"])
            if step >= len(tokens):
                result["error"] = {"step": record["step"], "logged": logged, "computed": None}
                break
            computed = int(tokens[step])
            if logged > computed:
                result["error"] = {"step": record["step"], "logged": logged, "computed": computed}
                break
            if computed != logged:
                result["over_steps"] += 1
                result["over_tokens"] += computed - logged
            result["steps"] += 1
            result["logged_total"] += logged
            result["computed_total"] += computed
    if result["error"] is None and result["over_steps"] > MAX_SKIPPED_SHARE * max(result["steps"], 1):
        result["error"] = f"{result['over_steps']} 步算出的数比日志多，超过核对步数的千分之一"
    return result


def command_asr_tokens(args):
    tokens, info = epoch_asr_tokens(run_config = args.run_config, model_dir = args.model_dir)
    if args.check_log:
        check = check_against_log(tokens = tokens, log_path = args.check_log)
        info["check"] = check
        if check["error"] is not None or check["steps"] == 0:
            print(json.dumps(obj = info, ensure_ascii = False), flush = True)
            raise SystemExit(f"与 {args.check_log} 不一致：{check['error']}")
    out = Path(args.out)
    out.parent.mkdir(parents = True, exist_ok = True)
    np.save(file = out, arr = tokens)
    info["mean"] = round(number = info["total"] / info["steps"], ndigits = 3)
    out.with_suffix(".json").write_text(data = json.dumps(obj = info, ensure_ascii = False, indent = 1) + "\n", encoding = "utf-8")
    print(json.dumps(obj = info, ensure_ascii = False), flush = True)


class _Pool:
    """模拟抽样器用的样本池：只有各样本的损失 token 数。"""

    def __init__(self, losses):
        self.losses = np.asarray(a = losses, dtype = np.int64)


def simulate(asr_tokens, losses, weights, ratio, seed):
    """按每步的 ASR token 数用训练的抽样器取一整轮，返回 {组: 取走的损失 token 数、样本池、是否重复取样}。

    losses 为 {组: 各样本的损失 token 数}，weights 为 {组: 权重}（parse_groups 的结果）。抽样器每组按打乱的顺序取，
    取完一遍才从头再取，所以「重复」就是取完一遍之后又取了样本。
    """
    from pipeline.train.replay import ReplaySampler

    sampler = ReplaySampler(
        groups = {name: _Pool(losses = losses[name]) for name in weights},
        weights = weights,
        ratio = ratio,
        seed = seed,
    )
    for value in np.asarray(a = asr_tokens).tolist():
        sampler.take(asr_tokens = value)
    state = sampler.state
    result = {}
    for name in weights:
        epoch, position = state["epoch"][name], state["position"][name]
        result[name] = {
            "weight": weights[name],
            "tokens": int(state["tokens"][name]),
            "pool": int(np.asarray(a = losses[name]).sum()),
            "samples": len(losses[name]),
            "passes": round(number = epoch + position / max(len(losses[name]), 1), ndigits = 4),
            "repeats": epoch > 1 or (epoch == 1 and position > 0),
        }
    return result


def sample_rows(split_dir):
    """samples.jsonl 与补充的 samples-<部分>.jsonl 的全部行（只取统计用的字段）。"""
    from pipeline.replay.store import index_files

    rows = []
    for path in index_files(directory = split_dir, stem = "samples"):
        with open(path, encoding = "utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                rows.append({
                    "prompt_index": row["prompt_index"],
                    "keep": bool(row["keep"]),
                    "drop_reason": row.get("drop_reason"),
                    "lang": row.get("meta_lang") or row.get("doc_lang"),
                    "origin": bool(row.get("origin")),
                    "pieces": [
                        {"gen": piece["gen"], "keep": int(piece.get("keep", piece["length"]))} if "gen" in piece else {"ids": len(piece["ids"])}
                        for piece in row["pieces"]
                    ],
                })
    return rows


def loss_tokens(pieces):
    """计损失的生成 token 数（与训练相同：无模板组的 text、带模板组的 assistant）。"""
    return sum(piece["keep"] for piece in pieces if piece.get("gen") in ("text", "assistant"))


def kept_gen_tokens(pieces):
    """全部保留的生成 token 数（参考模型的 top-32 要逐个计算的位置，含模型自己写的系统提示、用户消息）。"""
    return sum(piece["keep"] for piece in pieces if "gen" in piece)


def decoded_tokens(raw_dir):
    """raw/ 中各次运行实际解码的 token 数之和（runs.jsonl 与补充的 runs-<部分>.jsonl）。"""
    from pipeline.replay.store import index_files

    total = 0
    for path in index_files(directory = raw_dir, stem = "runs"):
        with open(path, encoding = "utf-8") as handle:
            total += sum(json.loads(line).get("decoded_tokens", 0) for line in handle if line.strip())
    return total


def group_stats(replay_dir, group, split = "train"):
    """现有数据的统计：样本池（与训练读到的相同）、每条提示平均保留的损失 token、解码与保留之比、各语言的保留率。
    返回 (统计, 样本池各样本的损失 token 数)。"""
    from pipeline.replay.store import load_prompts, read_all_records
    from pipeline.train.replay import ReplayGroup

    split_dir = Path(replay_dir) / group / split
    pool = ReplayGroup(root = replay_dir, group = group, split = split)
    rows = sample_rows(split_dir = split_dir)
    kept = [row for row in rows if row["keep"]]
    used = {record["prompt_index"] for record in read_all_records(raw_dir = split_dir / "raw")}
    prompts = load_prompts(split_dir = split_dir)
    generated_loss = sum(loss_tokens(pieces = row["pieces"]) for row in kept if not row["origin"])
    loss = int(pool.losses.sum())
    stats = {
        "pool_samples": len(pool),
        "pool_loss_tokens": loss,
        "pool_kept_gen_tokens": sum(kept_gen_tokens(pieces = row["pieces"]) for row in kept),
        "records": len(rows),
        "prompts": len(prompts),
        "unused_prompts": sum(1 for row in prompts if row["prompt_index"] not in used),
        "loss_per_prompt": loss / max(len(rows), 1),
        "loss_per_kept": loss / max(len(pool), 1),
        "decoded_per_loss": decoded_tokens(raw_dir = split_dir / "raw") / max(generated_loss, 1),
        "longest": int(pool.totals.max()),
    }
    stats["kept_gen_per_loss"] = stats["pool_kept_gen_tokens"] / max(loss, 1)
    if group in SYSTEM_GROUPS:
        from pipeline.replay.meta_prompts import LANGS

        rates = {}
        for lang in LANGS:
            lang_rows = [row for row in rows if row["lang"] == lang]
            # 按配额截掉的样本也算保留（补充生成时同样先生成、再按配额截取）
            ok = sum(row["keep"] or row["drop_reason"] == "lang_quota" for row in lang_rows)
            rates[lang] = ok / max(len(lang_rows), 1)
        stats["keep_rate_by_lang"] = {lang: round(number = rate, ndigits = 4) for lang, rate in rates.items()}
        stats["kept_by_lang"] = {lang: sum(row["keep"] for row in kept if row["lang"] == lang) for lang in LANGS}
    return stats, pool.losses


def prompts_for_quota(quota, rate, safety = SAFETY_SD):
    """保留率为 rate 时，使期望保留数比 quota 多 safety 个标准差所需的最少提示条数。"""
    if quota <= 0:
        return 0
    rate = min(max(rate, 1e-3), 1.0)
    count = math.ceil(quota / rate)
    while count * rate - safety * math.sqrt(count * rate * (1 - rate)) < quota:
        count += 1
    return count


def parse_runs(specs):
    """["名称=组=权重,组=权重", ...] → {名称: 组规格}。"""
    runs = {}
    for spec in specs:
        name, _, groups = spec.partition("=")
        if not groups:
            raise SystemExit(f"--run 应写成「名称=组=权重,...」：{spec}")
        runs[name] = groups
    return runs


def make_plan(asr_tokens, replay_dir, runs, ratio, margin, seed, part = DEFAULT_PART):
    """各运行模拟一整轮，得到每组的需求、缺口和补充生成的目标（见模块说明 plan）。"""
    from pipeline.replay.meta_prompts import LANGS
    from pipeline.train.replay import parse_groups

    specs = {name: parse_groups(spec = groups) for name, groups in runs.items()}
    names = list(dict.fromkeys(group for weights in specs.values() for group in weights))
    stats, losses = {}, {}
    for group in names:
        stats[group], losses[group] = group_stats(replay_dir = replay_dir, group = group)
    plan = {
        "part": part,
        "ratio": ratio,
        "margin": margin,
        "seed": seed,
        "asr_tokens": {"steps": int(len(asr_tokens)), "total": int(np.asarray(a = asr_tokens).sum())},
        "runs": {},
        "groups": {},
    }
    for name, weights in specs.items():
        plan["runs"][name] = {
            "spec": runs[name],
            "groups": simulate(asr_tokens = asr_tokens, losses = losses, weights = weights, ratio = ratio, seed = seed),
        }
    targets, quotas, plan_items, prior = [], [], [], []
    decoded = 0
    teacher_tokens = 0
    for group in names:
        required = max(run["groups"][group]["tokens"] for run in plan["runs"].values() if group in run["groups"])
        stat = stats[group]
        wanted = math.ceil(required * (1 + margin))
        deficit = max(0, wanted - stat["pool_loss_tokens"])
        item = {"required": required, "wanted_pool": wanted, "deficit": deficit, **stat}
        plan["groups"][group] = item
        if deficit == 0:
            continue
        if group in NO_TEMPLATE_GROUPS:
            # 损失 token 就是生成 token（cont_raw 的文档开头是提示，不计入）：直接作为 generate 的保留 token 目标
            item["generate_target"] = deficit
            item["expected_prompts"] = math.ceil(deficit / max(stat["loss_per_prompt"], 1))
            if item["expected_prompts"] * 1.3 > stat["unused_prompts"]:
                raise SystemExit(f"{group} 原提示清单中没有生成过的只有 {stat['unused_prompts']} 条，不够补 {deficit} 个 token")
            targets.append(f"{group}:train@{part}={deficit}")
            prior.append(f"{group}={round(number = stat['loss_per_prompt'])}")
            gen_loss = deficit
        elif group in SYSTEM_GROUPS:
            # 每种语言保留同样多的条数（与原有数据相同），总数按每条保留样本的平均损失 token 换算
            kept = math.ceil(deficit / stat["loss_per_kept"])
            quota = math.ceil(kept / len(LANGS))
            per_lang = {lang: prompts_for_quota(quota = quota, rate = stat["keep_rate_by_lang"][lang]) for lang in LANGS}
            item.update(quota_per_lang = quota, prompts_per_lang = per_lang, prompts_total = sum(per_lang.values()))
            quotas.append(f"{group}:train={quota}")
            # 条数由提示清单决定：目标设得很大，生成在清单用完时结束（2026-11-28 的做法）
            targets.append(f"{group}:train@{part}=1000000000")
            prior.append(f"{group}={700 if group == 'free_sys_chat' else 2800}")
            gen_loss = quota * len(LANGS) * stat["loss_per_kept"]
        else:
            raise SystemExit(f"{group} 不在补充生成的范围内（只支持 {NO_TEMPLATE_GROUPS + SYSTEM_GROUPS}），缺 {deficit} 个 token")
        plan_items.append(f"{group}:train@{part}")
        item["expected_loss_tokens"] = round(number = gen_loss)
        item["expected_decoded_tokens"] = round(number = gen_loss * stat["decoded_per_loss"])
        item["expected_teacher_tokens"] = round(number = gen_loss * stat["kept_gen_per_loss"])
        decoded += item["expected_decoded_tokens"]
        teacher_tokens += item["expected_teacher_tokens"]
    plan["generate"] = {
        "plan": ",".join(plan_items),
        "target": ",".join(targets),
        "lang_quota": ",".join(quotas),
        "prior_mean": ",".join(prior),
    }
    plan["estimate"] = {
        "decoded_tokens": decoded,
        "teacher_tokens": teacher_tokens,
        "teacher_bytes": teacher_tokens * 200,
        "raw_bytes": teacher_tokens * 8,
    }
    return plan


def command_plan(args):
    tokens = np.load(file = args.asr_tokens)
    plan = make_plan(
        asr_tokens = tokens,
        replay_dir = args.replay_dir,
        runs = parse_runs(specs = args.run),
        ratio = args.ratio,
        margin = args.margin,
        seed = args.seed,
        part = args.part,
    )
    out = Path(args.out)
    out.parent.mkdir(parents = True, exist_ok = True)
    out.write_text(data = json.dumps(obj = plan, ensure_ascii = False, indent = 1) + "\n", encoding = "utf-8")
    for group, item in plan["groups"].items():
        print(
            f"{group}：需要 {item['required']:,}（加余量 {item['wanted_pool']:,}），现有 {item['pool_loss_tokens']:,}，"
            f"补 {item['deficit']:,} 个损失 token",
            flush = True,
        )
    print(json.dumps(obj = {"generate": plan["generate"], "estimate": plan["estimate"]}, ensure_ascii = False), flush = True)


def check_prompt_ids(rows, group, tokenizer):
    """取原提示清单中的行作补充提示时核对：cont_raw 的提示就是文档开头按修正后的分词器（#77）重新分词的结果；free_raw 的
    提示是一个换行，第一个生成 token 已经抽好。不一致时停止。"""
    newline = tokenizer("\n", add_special_tokens = False)["input_ids"]
    bad = []
    for row in rows:
        if group == "cont_raw":
            ok = tokenizer(row["prefix_text"], add_special_tokens = False)["input_ids"] == row["prompt_ids"]
        else:
            ok = row["prompt_ids"] == newline and "first" in row
        if not ok:
            bad.append(row["prompt_index"])
    if bad:
        raise SystemExit(f"{group} 有 {len(bad)} 条提示与修正后的分词不一致（例如 {bad[:5]}）")


def topup_prompt_rows(replay_dir, group, plan, tokenizer = None, part = DEFAULT_PART, seed = 0):
    """补充生成的提示（见模块说明 prompts）。"""
    from pipeline.replay.store import load_prompts, read_all_records

    split_dir = Path(replay_dir) / group / "train"
    prompts = load_prompts(split_dir = split_dir)
    if any(row.get("part") == part for row in prompts):
        raise SystemExit(f"{split_dir} 已经有 {part} 的提示")
    used = {record["prompt_index"] for record in read_all_records(raw_dir = split_dir / "raw")}
    if group in NO_TEMPLATE_GROUPS:
        rows = [dict(row, part = part) for row in prompts if row["prompt_index"] not in used]
        if tokenizer is not None:
            check_prompt_ids(rows = rows, group = group, tokenizer = tokenizer)
    elif group in SYSTEM_GROUPS:
        from pipeline.replay.prompts import meta_rows

        per_lang = plan["groups"][group]["prompts_per_lang"]
        rows = meta_rows(
            tokenizer = tokenizer,
            start_ids = prompts[0]["prompt_ids"],
            per_lang = per_lang,
            seed = f"{seed}-{group}-train-{part}",
        )
        first = max(row["prompt_index"] for row in prompts) + 1
        for number, row in enumerate(rows):
            row["prompt_index"] = first + number
            row["part"] = part
    else:
        raise SystemExit(f"{group} 不在补充生成的范围内")
    return rows


def command_prompts(args):
    from pipeline.replay.prompts import write_jsonl

    from transformers import AutoTokenizer

    from pipeline.tokenizer_fix import check_tokenizer

    plan = json.loads(s = Path(args.plan).read_text(encoding = "utf-8"))
    part = plan["part"]
    groups = [group for group, item in plan["groups"].items() if item["deficit"] > 0]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    check_tokenizer(tokenizer = tokenizer, source = args.model)
    summary = {}
    for group in groups:
        rows = topup_prompt_rows(
            replay_dir = args.replay_dir,
            group = group,
            plan = plan,
            tokenizer = tokenizer,
            part = part,
            seed = args.seed,
        )
        path = Path(args.out_dir) / group / "train" / f"prompts-{part}.jsonl"
        write_jsonl(path = path, rows = rows)
        langs = {}
        for row in rows:
            lang = row.get("meta_lang") or row.get("lang") or "-"
            langs[lang] = langs.get(lang, 0) + 1
        summary[group] = {
            "rows": len(rows),
            "first_index": rows[0]["prompt_index"],
            "last_index": rows[-1]["prompt_index"],
            "by_lang": langs,
            "bytes": path.stat().st_size,
        }
        print(f"{path}: {len(rows)} 条，编号 {rows[0]['prompt_index']}–{rows[-1]['prompt_index']}", flush = True)
    (Path(args.out_dir) / "prompts.json").write_text(data = json.dumps(obj = summary, ensure_ascii = False, indent = 1) + "\n", encoding = "utf-8")


def base_info(replay_dir, groups, split = "train"):
    """各组现有数据的概况：raw 与 teacher 的 shard 编号、生成记录数、samples.jsonl 的行数、提示清单的行数。"""
    from pipeline.replay.store import list_shards, read_all_records

    info = {}
    for group in groups:
        split_dir = Path(replay_dir) / group / split
        teacher = sorted({int(path.name.split("-")[1].split(".")[0]) for path in (split_dir / "teacher").glob("shard-*.lp.f32")})
        with open(split_dir / "samples.jsonl", encoding = "utf-8") as handle:
            samples = sum(1 for _ in handle)
        with open(split_dir / "prompts.jsonl", encoding = "utf-8") as handle:
            prompts = sum(1 for _ in handle)
        info[group] = {
            "raw_shards": list_shards(raw_dir = split_dir / "raw"),
            "teacher_shards": teacher,
            "records": len(read_all_records(raw_dir = split_dir / "raw")),
            "samples_lines": samples,
            "prompts_lines": prompts,
        }
    return info


def command_base(args):
    info = base_info(replay_dir = args.replay_dir, groups = args.groups)
    out = Path(args.out)
    out.parent.mkdir(parents = True, exist_ok = True)
    out.write_text(data = json.dumps(obj = info, ensure_ascii = False, indent = 1) + "\n", encoding = "utf-8")
    print(json.dumps(obj = info, ensure_ascii = False), flush = True)


def check_pools(asr_tokens, replay_dir, groups, ratio, seed):
    """用回放目录中现有的全部样本（含补充的）模拟一整轮，返回 simulate 的结果。"""
    from pipeline.train.replay import ReplayGroup, parse_groups

    weights = parse_groups(spec = groups)
    losses = {name: ReplayGroup(root = replay_dir, group = name, split = "train").losses for name in weights}
    return simulate(asr_tokens = asr_tokens, losses = losses, weights = weights, ratio = ratio, seed = seed)


def command_check(args):
    tokens = np.load(file = args.asr_tokens)
    if args.steps:
        tokens = tokens[: args.steps]
    result = check_pools(asr_tokens = tokens, replay_dir = args.replay_dir, groups = args.groups, ratio = args.ratio, seed = args.seed)
    repeated = [name for name, item in result.items() if item["repeats"]]
    print(json.dumps(obj = {"steps": int(len(tokens)), "groups": result, "repeated": repeated}, ensure_ascii = False), flush = True)
    return 1 if repeated else 0


def main(argv = None):
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest = "command", required = True)
    asr = commands.add_parser(name = "asr-tokens", help = "一整轮中每一步 ASR 计损失的 token 数")
    asr.add_argument("--run-config", required = True, help = "已有运行的 train_config.json（取其中决定训练计划的各项）")
    asr.add_argument("--model-dir", required = True, help = "融合模型目录（取分词器）")
    asr.add_argument("--out", required = True, help = "输出的 .npy；旁边另写同名 .json 的概况")
    asr.add_argument("--check-log", default = None, help = "同一训练计划的运行的 replay_log.jsonl，逐步核对")
    plan = commands.add_parser(name = "plan", help = "模拟一整轮的回放取样，算出各组要补的量")
    plan.add_argument("--asr-tokens", required = True)
    plan.add_argument("--replay-dir", required = True)
    plan.add_argument("--run", action = "append", required = True, help = "名称=组=权重,组=权重（与 train.py --replay-groups 相同），可以给多个")
    plan.add_argument("--ratio", type = float, default = 0.5)
    plan.add_argument("--margin", type = float, default = DEFAULT_MARGIN, help = "在最大需求之上多补的比例")
    plan.add_argument("--seed", type = int, default = 1234, help = "训练的种子（只影响各组样本的顺序）")
    plan.add_argument("--part", default = DEFAULT_PART)
    plan.add_argument("--out", required = True)
    prompts = commands.add_parser(name = "prompts", help = "写出补充生成的提示清单 prompts-<部分>.jsonl")
    prompts.add_argument("--plan", required = True, help = "plan 的输出")
    prompts.add_argument("--replay-dir", required = True)
    prompts.add_argument("--model", required = True, help = "参考模型目录（取分词器与 chat template，带系统提示的组用）")
    prompts.add_argument("--out-dir", required = True, help = "写到 <输出目录>/<组>/train/prompts-<部分>.jsonl（不写进回放目录）")
    prompts.add_argument("--seed", type = int, default = 0, help = "与 prompts.py 的 --seed 相同；补充的元指令种子另加部分名称")
    base = commands.add_parser(name = "base", help = "记下各组现有的 shard 编号与行数")
    base.add_argument("--replay-dir", required = True)
    base.add_argument("--groups", nargs = "+", required = True)
    base.add_argument("--out", required = True)
    check = commands.add_parser(name = "check", help = "用现有样本模拟一整轮，列出会重复取样的组（有则退出码 1）")
    check.add_argument("--asr-tokens", required = True)
    check.add_argument("--replay-dir", required = True)
    check.add_argument("--groups", required = True, help = "与 train.py --replay-groups 相同")
    check.add_argument("--ratio", type = float, default = 0.5)
    check.add_argument("--seed", type = int, default = 1234)
    check.add_argument("--steps", type = int, default = 0, help = "只模拟前这么多步（0 为一整轮）")
    args = parser.parse_args(args = argv)
    if args.command == "asr-tokens":
        command_asr_tokens(args = args)
    elif args.command == "plan":
        command_plan(args = args)
    elif args.command == "prompts":
        command_prompts(args = args)
    elif args.command == "base":
        command_base(args = args)
    elif args.command == "check":
        return command_check(args = args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
