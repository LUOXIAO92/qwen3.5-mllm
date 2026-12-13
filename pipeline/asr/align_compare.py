"""打轴结果跨分词对比与统计（纯 CPU）：字符级对齐误差、首尾漂移、零时长比例与时间窗口一致率。"""

from __future__ import annotations

import difflib
import unicodedata
from dataclasses import dataclass

import numpy as np

from pipeline.asr.timestamp_window import build_window_sample
from pipeline.eval import makesense_ts


@dataclass
class CharSpan:
    """单个规范化字符及其估算起止时间戳（秒）。"""

    char: str
    start: float
    end: float


def _keep_unit_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    return not (ch.isspace() or cat.startswith("P") or cat.startswith("S") or cat.startswith("C"))


def expand_tokens_to_chars(tokens: list[dict]) -> list[CharSpan]:
    """将词/子词级 tokens 展开为规范化字符序列，词内按字符位置线性插值起止时间。"""
    chars: list[CharSpan] = []
    for tok in tokens:
        text = unicodedata.normalize("NFKC", str(tok.get("word") or "")).lower()
        kept = [ch for ch in text if _keep_unit_char(ch = ch)]
        if not kept:
            continue
        start = float(tok["start"])
        end = max(start, float(tok["end"]))
        dur = end - start
        n = len(kept)
        for idx, ch in enumerate(kept):
            c_start = start + dur * idx / n
            c_end = start + dur * (idx + 1) / n
            chars.append(CharSpan(char = ch, start = c_start, end = c_end))
    return chars


def align_char_spans(chars_a: list[CharSpan], chars_b: list[CharSpan]) -> list[tuple[int, int, CharSpan, CharSpan]]:
    """按字符序列做全局精确匹配，返回 [(pos_a, pos_b, span_a, span_b), ...]。"""
    seq_a = [c.char for c in chars_a]
    seq_b = [c.char for c in chars_b]
    matcher = difflib.SequenceMatcher(
        isjunk = None,
        a = seq_a,
        b = seq_b,
        autojunk = False,
    )
    pairs: list[tuple[int, int, CharSpan, CharSpan]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            continue
        for off in range(i2 - i1):
            ia = i1 + off
            jb = j1 + off
            pairs.append((ia, jb, chars_a[ia], chars_b[jb]))
    return pairs


def summarize_deltas(values: list[float], threshold_s: float = 0.15) -> dict:
    """计算绝对时间偏差列表的分位数与超阈值比例。"""
    if not values:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p90": None,
            "p99": None,
            "gt_015s_rate": None,
        }
    arr = np.asarray(a = values, dtype = np.float64)
    return {
        "count": int(arr.size),
        "mean": round(number = float(arr.mean()), ndigits = 4),
        "median": round(number = float(np.percentile(a = arr, q = 50)), ndigits = 4),
        "p90": round(number = float(np.percentile(a = arr, q = 90)), ndigits = 4),
        "p99": round(number = float(np.percentile(a = arr, q = 99)), ndigits = 4),
        "gt_015s_rate": round(number = float((arr > threshold_s).mean()), ndigits = 4),
    }


def zero_duration_stats(rows: list[dict]) -> dict:
    """统计打轴输出中起止相等（end <= start）的零时长词比例。"""
    total_tokens = 0
    zero_tokens = 0
    by_group: dict[str, list[int]] = {}
    for row in rows:
        group = str(row.get("split_group") or "all")
        toks = row.get("tokens") or []
        bucket = by_group.setdefault(group, [0, 0])
        for tok in toks:
            total_tokens += 1
            bucket[0] += 1
            if float(tok["end"]) <= float(tok["start"]) + 1e-6:
                zero_tokens += 1
                bucket[1] += 1
    return {
        "total_tokens": total_tokens,
        "zero_tokens": zero_tokens,
        "zero_rate": round(number = zero_tokens / max(total_tokens, 1), ndigits = 4),
        "by_group": {
            g: {
                "total": vals[0],
                "zero": vals[1],
                "zero_rate": round(number = vals[1] / max(vals[0], 1), ndigits = 4),
            }
            for g, vals in sorted(by_group.items())
        },
    }


def _levenshtein(seq_a: list, seq_b: list) -> int:
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, item_a in enumerate(seq_a, start = 1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start = 1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def slice_tokens_in_window(tokens: list[dict], start_s: float, end_s: float) -> list[dict]:
    """按词时间区间中点是否落在 [start_s, end_s] 选出窗口内的词。"""
    selected = []
    for tok in tokens:
        mid = 0.5 * (float(tok["start"]) + float(tok["end"]))
        if start_s - 1e-6 <= mid <= end_s + 1e-6:
            selected.append(tok)
    return selected


def compare_pair(
    ref_rows: dict[str, dict],
    other_rows: dict[str, dict],
    meta_by_id: dict[str, dict],
    seed: int = 1234,
) -> dict:
    """比较两组打轴结果（以 ref 为基准选窗并对齐字符级起止偏差与首尾 25% 漂移）。"""
    dstarts: list[float] = []
    dends: list[float] = []
    by_lang: dict[str, tuple[list[float], list[float]]] = {}
    drift: dict[str, dict[str, list[float]]] = {
        "short_v2b": {"head_start": [], "head_end": [], "tail_start": [], "tail_end": []},
        "long_video_75": {"head_start": [], "head_end": [], "tail_start": [], "tail_end": []},
    }

    win_total = 0
    win_skipped = 0
    win_exact = 0
    win_semiglobal = 0
    win_edit_sims: list[float] = []
    win_by_group: dict[str, list[dict]] = {}

    common_ids = sorted(set(ref_rows) & set(other_rows))
    compared_samples = 0
    for sid in common_ids:
        row_a = ref_rows[sid]
        row_b = other_rows[sid]
        toks_a = row_a.get("tokens") or []
        toks_b = row_b.get("tokens") or []
        if not toks_a or not toks_b:
            continue
        compared_samples += 1

        meta = meta_by_id.get(sid, {})
        lang = row_a["lang"]
        group = str(meta.get("split_group") or "other")
        duration_s = float(meta.get("duration_s") or row_a.get("duration_s") or 0.0)

        chars_a = expand_tokens_to_chars(tokens = toks_a)
        chars_b = expand_tokens_to_chars(tokens = toks_b)
        pairs = align_char_spans(chars_a = chars_a, chars_b = chars_b)
        n_a = max(len(chars_a), 1)
        lang_ds, lang_de = by_lang.setdefault(lang, ([], []))

        for pos_a, _, sa, sb in pairs:
            ds = abs(sa.start - sb.start)
            de = abs(sa.end - sb.end)
            dstarts.append(ds)
            dends.append(de)
            lang_ds.append(ds)
            lang_de.append(de)
            if group in drift:
                rel = pos_a / n_a
                if rel < 0.25:
                    drift[group]["head_start"].append(ds)
                    drift[group]["head_end"].append(de)
                elif rel >= 0.75:
                    drift[group]["tail_start"].append(ds)
                    drift[group]["tail_end"].append(de)

        if duration_s > 0.0:
            try:
                win = build_window_sample(
                    tokens = toks_a,
                    duration_s = duration_s,
                    lang = lang,
                    key = f"{seed}-{sid}",
                )
            except ValueError:
                win_skipped += 1
                continue
            x_s = float(win["start_1dp"])
            y_s = float(win["end_1dp"])
            other_slice = slice_tokens_in_window(tokens = toks_b, start_s = x_s, end_s = y_s)
            other_text = makesense_ts.join_words(
                words = [str(t["word"]) for t in other_slice],
                lang = lang,
            )
            ref_units = makesense_ts.units(text = win["window_text"], lang = lang)
            other_units = makesense_ts.units(text = other_text, lang = lang)
            exact = ref_units == other_units
            semi = makesense_ts.contains(reference = ref_units, hypothesis = other_units)
            dist = _levenshtein(seq_a = ref_units, seq_b = other_units)
            sim = 1.0 - dist / max(len(ref_units), len(other_units), 1)

            win_total += 1
            win_exact += int(exact)
            win_semiglobal += int(semi)
            win_edit_sims.append(sim)
            win_by_group.setdefault(group, []).append(
                {"exact": exact, "semi": semi, "sim": sim}
            )

    return {
        "n_samples": compared_samples,
        "abs_dstart": summarize_deltas(values = dstarts),
        "abs_dend": summarize_deltas(values = dends),
        "by_lang": {
            lang: {
                "abs_dstart": summarize_deltas(values = vals[0]),
                "abs_dend": summarize_deltas(values = vals[1]),
            }
            for lang, vals in sorted(by_lang.items())
        },
        "drift_head_tail_25": {
            grp: {k: summarize_deltas(values = v) for k, v in parts.items()}
            for grp, parts in drift.items()
        },
        "window_agreement": {
            "n_windows": win_total,
            "window_skipped": win_skipped,
            "exact_match_rate": round(number = win_exact / max(win_total, 1), ndigits = 4) if win_total else None,
            "semiglobal_match_rate": round(number = win_semiglobal / max(win_total, 1), ndigits = 4) if win_total else None,
            "mean_edit_similarity": round(number = float(np.mean(win_edit_sims)), ndigits = 4) if win_edit_sims else None,
            "by_group": {
                grp: {
                    "n": len(items),
                    "exact_match_rate": round(number = sum(1 for x in items if x["exact"]) / len(items), ndigits = 4),
                    "semiglobal_match_rate": round(number = sum(1 for x in items if x["semi"]) / len(items), ndigits = 4),
                    "mean_edit_similarity": round(number = float(np.mean([x["sim"] for x in items])), ndigits = 4),
                }
                for grp, items in sorted(win_by_group.items())
            },
        },
    }
