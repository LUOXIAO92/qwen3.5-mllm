"""任务 #86：0.1 秒级 processor 因果包络时间戳量化与 5A/5B 分段选窗器。

严格对齐融合模型的音频时间网格（qwen3.5-0.8b-mllm/processing_qwen3_5_mllm.py 与 audio_video_utils.py）：
- feature_len = max(1, num_samples // 160)；
- 每 100 帧（1.0s）块产生 13 个音频 token（尾块产生 (r - 1) // 8 + 1 个），物理覆盖 [τ_m, τ_m^end]；
- 词级因果边界取最早覆盖 token 的 .1f 桶到最晚覆盖 token 的 .1f 桶 + 0.1（半开上界）；
- 标点从原始带标点转写回贴到强制对齐词序列上，并构造连续单调 0.1s 半开分区。
"""

from __future__ import annotations

import json
import math
import random
import re
import subprocess
from bisect import bisect_left, bisect_right
from pathlib import Path

from pipeline.eval import makesense_ts

SAMPLE_RATE = 16000
HOP_LENGTH = 160
AUDIO_N_WINDOW = 50
CHUNK_FRAMES = AUDIO_N_WINDOW * 2  # 100 帧 = 1.0 秒

SENTENCE_END_CHARS = set(".?!。？！")
CLAUSE_PUNCT_CHARS = set(".?!。？！,，;；:：、…")
OPENING_PUNCT_CHARS = set("([{\"¿¡«“‘（【《「『")
STRIP_PUNCT_CHARS = set(".,?!;:\"'`~()[]{}<>«»“”‘’。？！，；：、…—–-·•【】（）《》「」『』")


def parse_hms_seconds(value: str | float | int) -> float:
    """将 'HH:MM:SS.mmm' 或数值秒解析为浮点秒。"""
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if ":" not in text:
        return float(text)
    parts = [float(p) for p in text.split(":")]
    if len(parts) == 3:
        return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    if len(parts) == 2:
        return parts[0] * 60.0 + parts[1]
    return float(parts[0])


def audio_token_grid(
    num_samples: int,
    origin_shift_s: float = 0.0,
    hop_length: int = HOP_LENGTH,
    sampling_rate: int = SAMPLE_RATE,
    n_window: int = AUDIO_N_WINDOW,
) -> list[dict]:
    """复刻 processor 音频 token 时间网格，返回每个音频 token 的物理覆盖区间与 .1f 桶。"""
    feature_len = max(1, int(num_samples) // int(hop_length))
    chunk_frames = int(n_window) * 2
    grid: list[dict] = []
    shift = float(origin_shift_s)
    idx = 0
    chunk_idx = 0
    while chunk_idx * chunk_frames < feature_len:
        chunk_start = chunk_idx * chunk_frames
        remainder = min(chunk_frames, feature_len - chunk_start)
        n_tokens = (remainder - 1) // 8 + 1
        step_s = (8 * int(hop_length)) / float(sampling_rate)
        chunk_base = shift + float(chunk_idx) * (chunk_frames * int(hop_length) / float(sampling_rate))
        chunk_cap = chunk_base + (chunk_frames * int(hop_length) / float(sampling_rate))
        for k in range(n_tokens):
            tau = chunk_base + step_s * k
            tau_end = min(chunk_cap, chunk_base + step_s * (k + 1))
            grid.append({
                "idx": idx,
                "chunk": chunk_idx,
                "k": k,
                "tau": tau,
                "tau_end": tau_end,
                "bucket": float(f"{tau:.1f}"),
            })
            idx += 1
        chunk_idx += 1
    return grid


def extract_origin_shift_s(video_meta: dict | None = None, av_source_path: Path | None = None) -> float:
    """获取音画起点偏移 max(0.0, audio_pts_s - video_pts0_s)；纯音频或缺失元数据时返回 0.0。"""
    if video_meta is not None and video_meta.get("audio_start_seconds") is not None:
        return max(0.0, float(video_meta["audio_start_seconds"]))
    if av_source_path is None or not Path(av_source_path).exists():
        return 0.0
    try:
        proc = subprocess.run(
            args = [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,start_time",
                "-of",
                "json",
                str(Path(av_source_path)),
            ],
            capture_output = True,
            text = True,
            check = True,
        )
        streams = json.loads(s = proc.stdout).get("streams", [])
        v_starts = [float(s["start_time"]) for s in streams if s.get("codec_type") == "video" and s.get("start_time") is not None]
        a_starts = [float(s["start_time"]) for s in streams if s.get("codec_type") == "audio" and s.get("start_time") is not None]
        if v_starts and a_starts:
            return max(0.0, a_starts[0] - v_starts[0])
    except Exception:
        return 0.0
    return 0.0


def map_words_to_causal_buckets(
    tokens: list[dict],
    num_samples: int,
    origin_shift_s: float = 0.0,
) -> list[dict]:
    """将强制对齐词序列映射到 0.1s 级 processor 因果包络半开区间 [causal_start, causal_end)。"""
    if not tokens:
        return []
    grid = audio_token_grid(num_samples = num_samples, origin_shift_s = origin_shift_s)
    tau_list = [g["tau"] for g in grid]
    tau_end_list = [g["tau_end"] for g in grid]
    shift = float(origin_shift_s)
    n_grid = len(grid)

    mapped: list[dict] = []
    for tok in tokens:
        s_j = float(tok["start"]) + shift
        e_j = max(s_j, float(tok["end"]) + shift)
        m_first = min(bisect_right(tau_end_list, s_j), n_grid - 1)
        if e_j <= s_j:
            m_last = m_first
        else:
            pos = bisect_left(tau_list, e_j)
            m_last = max(m_first, min(n_grid - 1, pos - 1))
        hat_s = grid[m_first]["bucket"]
        hat_e = round(number = grid[m_last]["bucket"] + 0.1, ndigits = 1)
        mapped.append({
            **tok,
            "start": round(number = s_j, ndigits = 3),
            "end": round(number = e_j, ndigits = 3),
            "causal_start": hat_s,
            "causal_end": hat_e,
            "token_first": m_first,
            "token_last": m_last,
        })
    return mapped


def _strip_core(text: str) -> str:
    return "".join(ch for ch in str(text) if not ch.isspace() and ch not in STRIP_PUNCT_CHARS).lower()


def _find_token_span(raw_text: str, pos: int, word: str, max_skip: int = 48) -> tuple[int, int] | None:
    core = _strip_core(text = word)
    if not core:
        return None
    n_raw = len(raw_text)
    limit = min(n_raw, pos + max_skip + len(core) * 3)
    raw_lower = raw_text.lower()

    # 先找核心字符在原料中的首字符位置，再顺序匹配核心字符（允许中间夹带标点或撇号）
    for start_idx in range(pos, min(n_raw, pos + max_skip)):
        if raw_lower[start_idx] != core[0]:
            continue
        cursor = start_idx
        matched = True
        for ch in core:
            while cursor < limit and (raw_lower[cursor].isspace() or raw_lower[cursor] in STRIP_PUNCT_CHARS):
                cursor += 1
            if cursor >= limit or raw_lower[cursor] != ch:
                matched = False
                break
            cursor += 1
        if matched:
            return start_idx, cursor
    return None


def reattach_punctuation(tokens: list[dict], raw_text: str, lang: str = "en") -> list[dict]:
    """把原始带标点转写中的标点、大小写与边界信息精确回贴到对齐词序列上。"""
    if not tokens:
        return []
    text = str(raw_text or "").strip()
    if not text:
        out = []
        for tok in tokens:
            w = str(tok["word"])
            out.append({
                **tok,
                "punct_after": "",
                "has_sentence_end": any(ch in SENTENCE_END_CHARS for ch in w),
                "has_clause_punct": any(ch in CLAUSE_PUNCT_CHARS for ch in w),
                "text_piece": w,
            })
        return out

    n_tok = len(tokens)
    match_spans: list[tuple[int, int] | None] = []
    pos = 0
    matched_count = 0
    for tok in tokens:
        span = _find_token_span(raw_text = text, pos = pos, word = str(tok["word"]))
        match_spans.append(span)
        if span is not None:
            matched_count += 1
            pos = span[1]

    # 若大多数词匹配失败，退回安全拼接模式
    if matched_count * 5 < n_tok * 3:
        out = []
        for tok in tokens:
            w = str(tok["word"])
            out.append({
                **tok,
                "punct_after": "",
                "has_sentence_end": any(ch in SENTENCE_END_CHARS for ch in w),
                "has_clause_punct": any(ch in CLAUSE_PUNCT_CHARS for ch in w),
                "text_piece": w,
            })
        return out

    # 为每个已匹配词切分 [seg_start, seg_end]，同时把尾随标点划给前词、前导开括号/引号留给后词
    seg_starts: list[int | None] = [None] * n_tok
    seg_ends: list[int | None] = [None] * n_tok
    matched_indices = [idx for idx, sp in enumerate(match_spans) if sp is not None]
    first_m = matched_indices[0]
    seg_starts[first_m] = 0

    for k in range(len(matched_indices) - 1):
        cur_idx = matched_indices[k]
        nxt_idx = matched_indices[k + 1]
        _, m_end = match_spans[cur_idx]
        nxt_start, _ = match_spans[nxt_idx]
        gap = text[m_end:nxt_start]
        cut = 0
        while cut < len(gap) and not gap[cut].isspace() and gap[cut] not in OPENING_PUNCT_CHARS:
            cut += 1
        seg_ends[cur_idx] = m_end + cut
        s_next = seg_ends[cur_idx]
        while s_next < nxt_start and text[s_next].isspace():
            s_next += 1
        seg_starts[nxt_idx] = s_next

    last_m = matched_indices[-1]
    seg_ends[last_m] = len(text)

    out = []
    for idx, tok in enumerate(tokens):
        sp = match_spans[idx]
        s_pos = seg_starts[idx]
        e_pos = seg_ends[idx]
        if sp is not None and s_pos is not None and e_pos is not None and e_pos >= s_pos:
            punct_after = text[sp[1]:e_pos].strip()
            piece = text[s_pos:e_pos].strip()
            has_sent = any(ch in SENTENCE_END_CHARS for ch in punct_after)
            has_clause = any(ch in CLAUSE_PUNCT_CHARS for ch in punct_after)
        else:
            w = str(tok["word"])
            punct_after = ""
            piece = w
            has_sent = any(ch in SENTENCE_END_CHARS for ch in w)
            has_clause = any(ch in CLAUSE_PUNCT_CHARS for ch in w)
        out.append({
            **tok,
            "punct_after": punct_after,
            "has_sentence_end": has_sent,
            "has_clause_punct": has_clause,
            "seg_start": s_pos,
            "seg_end": e_pos,
            "text_piece": piece,
        })
    return out


def segment_text_from_tokens(
    tokens: list[dict],
    first: int,
    last: int,
    raw_text: str = "",
    lang: str = "en",
) -> str:
    """提取词跨度 [first, last]（含标点与原始大小写空格）的展示文本。"""
    sub = tokens[first : last + 1]
    if not sub:
        return ""
    if raw_text and sub[0].get("seg_start") is not None and sub[-1].get("seg_end") is not None:
        sliced = raw_text[int(sub[0]["seg_start"]) : int(sub[-1]["seg_end"])].strip()
        if sliced:
            return sliced
    sep = "" if lang in ("zh", "ja") else " "
    return sep.join(str(tok.get("text_piece") or tok["word"]) for tok in sub).strip()


def build_minimal_causal_units(
    mapped_tokens: list[dict],
    total_dur: float,
    raw_text: str = "",
    lang: str = "en",
) -> list[dict]:
    """构造最小 0.1s 因果字/词单元时间轴：仅当相邻两词 0.1s 桶碰撞重叠（hat_s_next < grp_end）时合并，保留停顿时间跳变。"""
    del total_dur
    if not mapped_tokens:
        return []

    spans: list[tuple[int, int, float, float]] = []
    grp_first = 0
    grp_last = 0
    grp_start = float(mapped_tokens[0]["causal_start"])
    grp_end = float(mapped_tokens[0]["causal_end"])

    for idx in range(1, len(mapped_tokens)):
        s_next = float(mapped_tokens[idx]["causal_start"])
        e_next = float(mapped_tokens[idx]["causal_end"])
        if s_next < grp_end - 1e-9:
            grp_last = idx
            grp_start = min(grp_start, s_next)
            grp_end = max(grp_end, e_next)
        else:
            spans.append((grp_first, grp_last, grp_start, grp_end))
            grp_first = idx
            grp_last = idx
            grp_start = s_next
            grp_end = e_next
    spans.append((grp_first, grp_last, grp_start, grp_end))

    units: list[dict] = []
    for i, (first, last, c_start, c_end) in enumerate(spans):
        gap_after = 0.0
        if last + 1 < len(mapped_tokens):
            gap_after = max(0.0, float(mapped_tokens[last + 1]["start"]) - float(mapped_tokens[last]["end"]))
        units.append({
            "idx": i + 1,
            "t0": 0.0 if i == 0 else round(number = c_start, ndigits = 1),
            "t1": round(number = c_end, ndigits = 1),
            "first": first,
            "last": last,
            "text": segment_text_from_tokens(
                tokens = mapped_tokens,
                first = first,
                last = last,
                raw_text = raw_text,
                lang = lang,
            ),
            "speech_start": float(mapped_tokens[first]["start"]),
            "speech_end": float(mapped_tokens[last]["end"]),
            "causal_start": round(number = c_start, ndigits = 1),
            "causal_end": round(number = c_end, ndigits = 1),
            "gap_after_s": round(number = gap_after, ndigits = 3),
        })
    return units


def build_causal_partition(
    mapped_tokens: list[dict],
    spans: list[tuple[int, int]],
    total_dur: float,
    raw_text: str = "",
    lang: str = "en",
) -> list[dict]:
    """基于 0.1s 因果词包络构造连续单调半开分区 [t0, t1), [t1, t2), ...。"""
    if not mapped_tokens or not spans:
        return []
    n_seg = len(spans)
    boundaries = [0.0]
    for i in range(n_seg - 1):
        a_l, b_l = spans[i]
        a_r, b_r = spans[i + 1]
        e_left = max(float(mapped_tokens[j]["causal_end"]) for j in range(a_l, b_l + 1))
        s_right = min(float(mapped_tokens[j]["causal_start"]) for j in range(a_r, b_r + 1))
        t_prev = boundaries[-1]
        if s_right > e_left:
            mid = round(number = (e_left + s_right) / 2.0, ndigits = 1)
            t_next = max(round(number = t_prev + 0.1, ndigits = 1), e_left, mid)
        else:
            t_next = max(round(number = t_prev + 0.1, ndigits = 1), e_left)
        boundaries.append(t_next)

    e_last_all = max(float(mapped_tokens[j]["causal_end"]) for j in range(spans[-1][0], spans[-1][1] + 1))
    t_end = max(
        round(number = boundaries[-1] + 0.1, ndigits = 1),
        e_last_all,
        round(number = float(total_dur), ndigits = 1),
    )
    boundaries.append(t_end)

    segments: list[dict] = []
    for i, (first, last) in enumerate(spans):
        gap_after = 0.0
        if last + 1 < len(mapped_tokens):
            gap_after = max(0.0, float(mapped_tokens[last + 1]["start"]) - float(mapped_tokens[last]["end"]))
        segments.append({
            "idx": i + 1,
            "t0": round(number = boundaries[i], ndigits = 1),
            "t1": round(number = boundaries[i + 1], ndigits = 1),
            "first": first,
            "last": last,
            "text": segment_text_from_tokens(
                tokens = mapped_tokens,
                first = first,
                last = last,
                raw_text = raw_text,
                lang = lang,
            ),
            "speech_start": float(mapped_tokens[first]["start"]),
            "speech_end": float(mapped_tokens[last]["end"]),
            "causal_start": float(mapped_tokens[first]["causal_start"]),
            "causal_end": max(float(mapped_tokens[j]["causal_end"]) for j in range(first, last + 1)),
            "gap_after_s": round(number = gap_after, ndigits = 3),
        })
    return segments


def format_causal_segments(segments: list[dict]) -> str:
    """格式化为 1. [t0, t1): ... 的单调分段列表文本。"""
    return "\n".join(f"{seg['idx']}. [{seg['t0']:.1f}, {seg['t1']:.1f}): {seg['text']}" for seg in segments)


def _split_clauses_5a(tokens: list[dict]) -> list[tuple[int, int]]:
    """5A 分句：按标点或 >= 0.20s 停顿切分为 ~1.5-6.0s 的自然短句。"""
    n_tok = len(tokens)
    if n_tok == 0:
        return []
    spans: list[tuple[int, int]] = []
    seg_first = 0
    for idx in range(n_tok):
        is_last = idx == n_tok - 1
        if is_last:
            spans.append((seg_first, idx))
            break
        cur_dur = float(tokens[idx]["end"]) - float(tokens[seg_first]["start"])
        gap = float(tokens[idx + 1]["start"]) - float(tokens[idx]["end"])
        has_punct = bool(tokens[idx].get("has_clause_punct"))
        is_pause = gap >= 0.20
        should_split = False
        if (has_punct or is_pause) and cur_dur >= 1.5:
            should_split = True
        elif cur_dur >= 6.0 and (has_punct or gap >= 0.10):
            should_split = True
        elif cur_dur >= 8.0 and (idx - seg_first + 1) >= 4:
            should_split = True
        if should_split:
            spans.append((seg_first, idx))
            seg_first = idx + 1

    # 若末段过短 (< 1.2s) 且不跨越长静音间隙，则并入前一段
    if len(spans) >= 2:
        a_last, b_last = spans[-1]
        a_prev, b_prev = spans[-2]
        last_dur = float(tokens[b_last]["end"]) - float(tokens[a_last]["start"])
        gap_between = float(tokens[a_last]["start"]) - float(tokens[b_prev]["end"])
        if last_dur < 1.2 and gap_between < 0.35:
            spans[-2] = (a_prev, b_last)
            spans.pop()
    return spans


def _segment_unit_density_ok(
    mapped: list[dict],
    first: int,
    last: int,
    dur_s: float,
    lang: str,
) -> bool:
    """校验窗口内语速密度是否正常，避免把长时间背景音乐或稀疏对白选作 5A 定位窗口。"""
    if dur_s <= 0.0:
        return False
    sub = mapped[first : last + 1]
    if lang in ("zh", "ja", "ko"):
        chars = sum(len(str(t.get("word") or "").strip()) for t in sub)
        return (chars / dur_s) >= 1.8 and chars >= 5
    words = len(sub)
    return (words / dur_s) >= 1.1 and words >= 4


def _select_5a_arbitrary_word_window(
    mapped: list[dict],
    minimal_units: list[dict],
    clause_segments: list[dict],
    dur_eff: float,
    total_dur: float,
    raw_text: str,
    lang: str,
    key: str,
) -> dict | None:
    """在最小 0.1s 因果单元内部边界中选取 2.5–18.0s 的任意切点窗口，优先至少一端不落子句边界且在 gap < 0.15s 连续语流中切分。"""
    n_u = len(minimal_units)
    if n_u < 2:
        return None
    clause_starts = {seg["first"] for seg in clause_segments}
    clause_ends = {seg["last"] for seg in clause_segments}
    eff = max(float(total_dur), minimal_units[-1]["t1"], dur_eff)

    raw_cands: list[dict] = []
    for ua in range(n_u):
        tx = minimal_units[ua]["t0"]
        first = minimal_units[ua]["first"]
        for ub in range(ua + 1, n_u + 1):
            if ua == 0 and ub == n_u:
                continue
            ty = minimal_units[ub - 1]["t1"]
            win_len = round(number = ty - tx, ndigits = 2)
            if win_len < 2.5:
                continue
            if win_len > 18.0:
                break
            last = minimal_units[ub - 1]["last"]
            if not _segment_unit_density_ok(
                mapped = mapped,
                first = first,
                last = last,
                dur_s = win_len,
                lang = lang,
            ):
                continue

            left_off = first not in clause_starts
            right_off = last not in clause_ends
            if not (left_off or right_off):
                continue
            left_gap = float(mapped[first]["start"]) - float(mapped[first - 1]["end"]) if first > 0 else 9.9
            right_gap = float(mapped[last + 1]["start"]) - float(mapped[last]["end"]) if last + 1 < len(mapped) else 9.9
            left_cont = left_off and (left_gap < 0.15)
            right_cont = right_off and (right_gap < 0.15)
            cov = win_len / max(eff, 1e-6)
            in_cov = (0.15 <= cov <= 0.55) if eff > 36.0 else (0.25 <= cov <= 0.55)

            if left_off and right_off and left_cont and right_cont and in_cov:
                pre_tier = 0
            elif left_off and right_off and (left_cont or right_cont):
                pre_tier = 1
            elif left_cont or right_cont:
                pre_tier = 2
            else:
                pre_tier = 3

            score_dist = abs(win_len - 8.5) / 10.0 + abs(cov - 0.35)
            raw_cands.append({
                "a": ua,
                "b": ub,
                "tx": tx,
                "ty": ty,
                "win_len": win_len,
                "cov": round(number = cov, ndigits = 4),
                "first": first,
                "last": last,
                "pre_tier": pre_tier,
                "score_dist": score_dist,
                "left_off_clause": left_off,
                "right_off_clause": right_off,
            })

    if not raw_cands:
        return None
    raw_cands.sort(key = lambda c: (c["pre_tier"], round(c["score_dist"], 3), c["a"], c["b"]))

    ok_cands: list[dict] = []
    best_tier: int | None = None
    for cand in raw_cands[:250]:
        if best_tier is not None and cand["pre_tier"] > best_tier and len(ok_cands) >= 6:
            break
        cand_q = {
            "first": cand["first"],
            "last": cand["last"],
            "start": cand["tx"],
            "end": cand["ty"],
            "tokens": mapped,
        }
        seg_text = segment_text_from_tokens(
            tokens = mapped,
            first = cand["first"],
            last = cand["last"],
            raw_text = raw_text,
            lang = lang,
        )
        verdict = makesense_ts.judge(
            q = cand_q,
            lang = lang,
            hypothesis = seg_text,
            tau = makesense_ts.BOUNDARY_TOLERANCE,
        )
        if verdict["outcome"] != "ok":
            continue
        sw = makesense_ts.select_words(q = cand_q, tau = makesense_ts.BOUNDARY_TOLERANCE)
        if not all(cand["first"] <= idx <= cand["last"] for idx in sw["required"]):
            continue
        best_tier = cand["pre_tier"] if best_tier is None else min(best_tier, cand["pre_tier"])
        ok_cands.append({**cand, "cand_q": cand_q, "window_text": seg_text, "verdict": verdict})

    if not ok_cands:
        return None
    min_t = min(c["pre_tier"] for c in ok_cands)
    pool = [c for c in ok_cands if c["pre_tier"] == min_t]
    top_k = pool[: min(3, len(pool))]
    return top_k[random.Random(x = key).randrange(len(top_k))]


def build_5a_clauses_and_window(
    tokens: list[dict],
    total_dur: float,
    lang: str,
    num_samples: int | None = None,
    origin_shift_s: float = 0.0,
    raw_text: str = "",
    key: str = "5a",
    split_mode: str = "pause_clause",
) -> dict:
    """5A：构造 0.1s 因果分句表与最小因果单元表，按 split_mode（pause_clause / arbitrary_word）选出 [tx, ty] 窗口。"""
    if split_mode not in ("pause_clause", "arbitrary_word"):
        raise ValueError(f"未知的 5A split_mode：{split_mode}")
    if not tokens:
        raise ValueError(f"{key}：词级时间戳为空")
    samples = int(num_samples) if num_samples is not None else max(1, int(round(float(total_dur) * SAMPLE_RATE)))
    punct_tokens = reattach_punctuation(tokens = tokens, raw_text = raw_text, lang = lang)
    mapped = map_words_to_causal_buckets(
        tokens = punct_tokens,
        num_samples = samples,
        origin_shift_s = origin_shift_s,
    )
    spans = _split_clauses_5a(tokens = mapped)
    segments = build_causal_partition(
        mapped_tokens = mapped,
        spans = spans,
        total_dur = total_dur,
        raw_text = raw_text,
        lang = lang,
    )
    minimal_units = build_minimal_causal_units(
        mapped_tokens = mapped,
        total_dur = total_dur,
        raw_text = raw_text,
        lang = lang,
    )
    n_seg = len(segments)
    dur_eff = max(float(total_dur), segments[-1]["t1"])

    picked = None
    split_mode_used = "pause_clause"
    if split_mode == "arbitrary_word":
        picked = _select_5a_arbitrary_word_window(
            mapped = mapped,
            minimal_units = minimal_units,
            clause_segments = segments,
            dur_eff = dur_eff,
            total_dur = total_dur,
            raw_text = raw_text,
            lang = lang,
            key = key,
        )
        if picked is not None:
            split_mode_used = "arbitrary_word"
        else:
            split_mode_used = "pause_clause_fallback"

    if picked is None:
        all_ok: list[dict] = []
        for a in range(n_seg):
            for b in range(a + 1, n_seg + 1):
                is_proper = a > 0 or b < n_seg
                if n_seg > 1 and not is_proper:
                    continue
                tx = segments[a]["t0"]
                ty = segments[b - 1]["t1"]
                win_len = round(number = ty - tx, ndigits = 2)
                cov = win_len / max(dur_eff, 1e-6)
                first = segments[a]["first"]
                last = segments[b - 1]["last"]
                cand_q = {
                    "first": first,
                    "last": last,
                    "start": tx,
                    "end": ty,
                    "tokens": mapped,
                }
                seg_text = segment_text_from_tokens(
                    tokens = mapped,
                    first = first,
                    last = last,
                    raw_text = raw_text,
                    lang = lang,
                )
                verdict = makesense_ts.judge(
                    q = cand_q,
                    lang = lang,
                    hypothesis = seg_text,
                    tau = makesense_ts.BOUNDARY_TOLERANCE,
                )
                if verdict["outcome"] != "ok":
                    continue

                sw = makesense_ts.select_words(q = cand_q, tau = makesense_ts.BOUNDARY_TOLERANCE)
                no_inside_miss = all(first <= idx <= last for idx in sw["required"])
                left_clean = a == 0 or (float(mapped[first]["start"]) >= tx + 0.05)
                right_clean = b == n_seg or (float(mapped[last]["end"]) <= ty - 0.05)
                clean_bounds = bool(no_inside_miss and left_clean and right_clean)
                dense_ok = _segment_unit_density_ok(
                    mapped = mapped,
                    first = first,
                    last = last,
                    dur_s = win_len,
                    lang = lang,
                )
                in_dur = 2.5 <= win_len <= 18.0
                in_cov = (0.15 <= cov <= 0.55) if dur_eff > 36.0 else (0.25 <= cov <= 0.55)
                strict_internal = n_seg >= 3 and a >= 1 and b < n_seg
                internal_start = n_seg >= 2 and a >= 1

                # 优先级分级：真内部（a>=1 且 b<n_seg） > 内部起点（a>=1） > 其余（a==0 等），均要求 2.5–18.0s 与语速正常
                if strict_internal and in_dur and clean_bounds and dense_ok and in_cov:
                    tier = 0
                elif strict_internal and in_dur and clean_bounds and dense_ok:
                    tier = 1
                elif internal_start and in_dur and clean_bounds and dense_ok:
                    tier = 2
                elif internal_start and in_dur and dense_ok:
                    tier = 3
                elif in_dur and clean_bounds and dense_ok:
                    tier = 4
                else:
                    tier = 5

                score_dist = abs(win_len - 8.5) / 10.0 + abs(cov - 0.35)
                all_ok.append({
                    "a": a,
                    "b": b,
                    "tx": tx,
                    "ty": ty,
                    "win_len": win_len,
                    "cov": round(number = cov, ndigits = 4),
                    "first": first,
                    "last": last,
                    "cand_q": cand_q,
                    "window_text": seg_text,
                    "verdict": verdict,
                    "tier": tier,
                    "score_dist": score_dist,
                })

        if not all_ok:
            a, b = (0, 1)
            tx = segments[0]["t0"]
            ty = segments[0]["t1"]
            first = segments[0]["first"]
            last = segments[0]["last"]
            cand_q = {"first": first, "last": last, "start": tx, "end": ty, "tokens": mapped}
            win_text = segments[0]["text"]
            picked = {
                "a": a,
                "b": b,
                "tx": tx,
                "ty": ty,
                "win_len": round(number = ty - tx, ndigits = 2),
                "cov": round(number = (ty - tx) / max(dur_eff, 1e-6), ndigits = 4),
                "first": first,
                "last": last,
                "cand_q": cand_q,
                "window_text": win_text,
                "verdict": makesense_ts.judge(
                    q = cand_q,
                    lang = lang,
                    hypothesis = win_text,
                    tau = 0.15,
                ),
            }
        else:
            best_tier = min(c["tier"] for c in all_ok)
            pool = [c for c in all_ok if c["tier"] == best_tier]
            pool.sort(key = lambda c: (round(c["score_dist"], 3), c["a"], c["b"]))
            top_k = pool[: min(3, len(pool))]
            picked = top_k[random.Random(x = key).randrange(len(top_k))]

    raw_win_text = makesense_ts.join_words(
        words = [str(mapped[idx]["word"]) for idx in range(picked["first"], picked["last"] + 1)],
        lang = lang,
    )
    return {
        "segments": segments,
        "table_text": format_causal_segments(segments = segments),
        "minimal_units": minimal_units,
        "minimal_table_text": format_causal_segments(segments = minimal_units),
        "tokens": mapped,
        "tx": picked["tx"],
        "ty": picked["ty"],
        "seg_range": [picked["a"], picked["b"]],
        "first": picked["first"],
        "last": picked["last"],
        "coverage": picked["cov"],
        "window_text": picked["window_text"],
        "raw_window_text": raw_win_text,
        "q": picked["cand_q"],
        "verdict_selfcheck": picked["verdict"],
        "split_mode_used": split_mode_used,
    }


def _split_long_span_without_sent_end(tokens: list[dict], first: int, last: int, max_dur_s: float = 28.0) -> list[tuple[int, int]]:
    """对无句末标点且超过 max_dur_s 的长句，在 ,，;； 或停顿处二次切分。"""
    span_dur = float(tokens[last]["end"]) - float(tokens[first]["start"])
    if span_dur <= max_dur_s or last <= first:
        return [(first, last)]

    target_start = float(tokens[first]["start"]) + span_dur * 0.5
    best_split = None
    best_cost = float("inf")
    for idx in range(first, last):
        left_dur = float(tokens[idx]["end"]) - float(tokens[first]["start"])
        right_dur = float(tokens[last]["end"]) - float(tokens[idx + 1]["start"])
        if left_dur < 3.0 or right_dur < 3.0:
            continue
        gap = float(tokens[idx + 1]["start"]) - float(tokens[idx]["end"])
        has_comma = any(ch in ",，;；:：、…" for ch in str(tokens[idx].get("punct_after") or ""))
        if not has_comma and gap < 0.20:
            continue
        bonus = (0.0 if has_comma else 2.0) - min(gap, 1.5)
        cost = abs(float(tokens[idx]["end"]) - target_start) * 0.1 + bonus
        if cost < best_cost:
            best_cost = cost
            best_split = idx

    if best_split is None:
        # 找不到逗号或明显停顿时，在中点附近词边界切分
        mid = (first + last) // 2
        best_split = max(first, min(last - 1, mid))

    return (
        _split_long_span_without_sent_end(tokens = tokens, first = first, last = best_split, max_dur_s = max_dur_s)
        + _split_long_span_without_sent_end(tokens = tokens, first = best_split + 1, last = last, max_dur_s = max_dur_s)
    )


def _split_sentences_5b_with_bounds(tokens: list[dict]) -> list[tuple[int, int, bool, bool]]:
    """5B 整句切分：记录每段是否真正开始新句 / 结束于句末标点（区别于超长句内部逗号切分点）。"""
    n_tok = len(tokens)
    if n_tok == 0:
        return []
    raw_spans: list[tuple[int, int]] = []
    seg_first = 0
    for idx in range(n_tok):
        if idx == n_tok - 1 or tokens[idx].get("has_sentence_end"):
            raw_spans.append((seg_first, idx))
            seg_first = idx + 1

    merged = list(raw_spans)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for i, (a, b) in enumerate(merged):
            dur = float(tokens[b]["end"]) - float(tokens[a]["start"])
            if dur < 1.5:
                gap_prev = float(tokens[a]["start"]) - float(tokens[merged[i - 1][1]]["end"]) if i > 0 else float("inf")
                gap_next = float(tokens[merged[i + 1][0]]["start"]) - float(tokens[b]["end"]) if i + 1 < len(merged) else float("inf")
                if gap_prev <= gap_next and i > 0:
                    merged[i - 1] = (merged[i - 1][0], b)
                    merged.pop(i)
                else:
                    merged[i + 1] = (a, merged[i + 1][1])
                    merged.pop(i)
                changed = True
                break

    out: list[tuple[int, int, bool, bool]] = []
    for a, b in merged:
        span_dur = float(tokens[b]["end"]) - float(tokens[a]["start"])
        if span_dur > 28.0 and not tokens[b].get("has_sentence_end"):
            sub_spans = _split_long_span_without_sent_end(tokens = tokens, first = a, last = b, max_dur_s = 28.0)
            for j, (sa, sb) in enumerate(sub_spans):
                out.append((sa, sb, j == 0, j == len(sub_spans) - 1))
        else:
            out.append((a, b, True, True))
    return out


def _split_sentences_5b(tokens: list[dict]) -> list[tuple[int, int]]:
    """兼容接口：返回 (first, last) 列表。"""
    return [(a, b) for a, b, _, _ in _split_sentences_5b_with_bounds(tokens = tokens)]


def build_5b_sentences_and_query(
    tokens: list[dict],
    total_dur: float,
    lang: str,
    num_samples: int | None = None,
    origin_shift_s: float = 0.0,
    raw_text: str = "",
    key: str = "5b",
) -> dict:
    """5B：按句末标点切句并选出跨边界提问区间 [T_q_start, T_q_end] 与向外对齐到真句界的包络 [t_a, t_b)。"""
    if not tokens:
        raise ValueError(f"{key}：词级时间戳为空")
    samples = int(num_samples) if num_samples is not None else max(1, int(round(float(total_dur) * SAMPLE_RATE)))
    punct_tokens = reattach_punctuation(tokens = tokens, raw_text = raw_text, lang = lang)
    mapped = map_words_to_causal_buckets(
        tokens = punct_tokens,
        num_samples = samples,
        origin_shift_s = origin_shift_s,
    )
    bound_spans = _split_sentences_5b_with_bounds(tokens = mapped)
    spans = [(a, b) for a, b, _, _ in bound_spans]
    sentences = build_causal_partition(
        mapped_tokens = mapped,
        spans = spans,
        total_dur = total_dur,
        raw_text = raw_text,
        lang = lang,
    )
    for seg, (_, _, is_start, is_end) in zip(sentences, bound_spans):
        seg["starts_new_sentence"] = bool(is_start)
        seg["ends_sentence"] = bool(is_end)

    n_sent = len(sentences)
    dur_eff = float(sentences[-1]["t1"])

    def eval_query(q_start: float, q_end: float, grid_step: int) -> dict | None:
        if q_end <= q_start or q_start < 0.0 or q_end > dur_eff + 0.01:
            return None
        active = [i for i, seg in enumerate(sentences) if seg["t1"] > q_start + 1e-6 and seg["t0"] < q_end - 1e-6]
        if not active:
            return None
        a0, b0 = active[0], active[-1] + 1
        a, b = a0, b0
        # 向左外扩到真正的句首边界（starts_new_sentence == True，单侧外扩不超过 45s）
        while a > 0 and not sentences[a]["starts_new_sentence"]:
            if (sentences[a0]["t0"] - sentences[a - 1]["t0"]) > 45.0:
                break
            a -= 1
        # 向右外扩到真正的句末标点边界（ends_sentence == True，单侧外扩不超过 45s）
        while b < n_sent and not sentences[b - 1]["ends_sentence"]:
            if (sentences[b]["t1"] - sentences[b0 - 1]["t1"]) > 45.0:
                break
            b += 1

        t_a = sentences[a]["t0"]
        t_b = sentences[b - 1]["t1"]
        left_cross = q_start - t_a
        right_cross = t_b - q_end
        if left_cross < -1e-6 or right_cross < -1e-6:
            return None
        max_cross = max(left_cross, right_cross)
        both_cross = left_cross >= 2.0 and right_cross >= 2.0
        true_bounds = bool(sentences[a]["starts_new_sentence"] and sentences[b - 1]["ends_sentence"])
        is_proper = a > 0 or b < n_sent
        return {
            "query_start": float(q_start),
            "query_end": float(q_end),
            "t_a": t_a,
            "t_b": t_b,
            "a": a,
            "b": b,
            "left_cross": round(number = left_cross, ndigits = 1),
            "right_cross": round(number = right_cross, ndigits = 1),
            "max_cross": round(number = max_cross, ndigits = 1),
            "both_cross": both_cross,
            "true_bounds": true_bounds,
            "is_proper": is_proper,
            "grid_step": grid_step,
            "num_sents": b - a,
        }

    candidates = []
    max_sec = int(math.floor(dur_eff))
    for grid_step in (60, 30, 10, 5):
        starts = list(range(grid_step, max_sec, grid_step))
        if grid_step <= 10:
            starts = [0] + starts
        for qs in starts:
            for width in range(30, 91, grid_step if grid_step <= 30 else 30):
                qe = qs + width
                if qe > dur_eff:
                    continue
                ev = eval_query(q_start = float(qs), q_end = float(qe), grid_step = grid_step)
                if ev is None or ev["max_cross"] < 2.0:
                    continue
                candidates.append(ev)

    # 优先：起止均落在真句界 + 真子集 + 30–90s + 双侧跨越 >= 2.0s + 整洁步长
    preferred = [c for c in candidates if c["true_bounds"] and c["is_proper"] and c["both_cross"]]
    if not preferred:
        preferred = [c for c in candidates if c["true_bounds"] and c["is_proper"] and c["max_cross"] >= 2.0]
    if not preferred:
        preferred = [c for c in candidates if c["true_bounds"] and c["max_cross"] >= 2.0]
    if not preferred:
        preferred = [c for c in candidates if c["is_proper"] and c["both_cross"]]
    if not preferred:
        preferred = [c for c in candidates if c["is_proper"] and c["max_cross"] >= 2.0]

    if not preferred:
        for qs in range(5, max_sec, 5):
            for qe in range(qs + 20, min(max_sec, qs + 90) + 1, 5):
                ev = eval_query(q_start = float(qs), q_end = float(qe), grid_step = 5)
                if ev is not None and ev["true_bounds"] and ev["max_cross"] >= 2.0:
                    preferred.append(ev)

    if not preferred:
        qs = float(max(0, (int(dur_eff * 0.25) // 5) * 5))
        qe = float(min(max_sec, max(int(qs + 30), (int(dur_eff * 0.75) // 5) * 5)))
        if qe <= qs:
            qs, qe = 0.0, round(number = dur_eff, ndigits = 1)
        picked = eval_query(q_start = qs, q_end = qe, grid_step = 5)
    else:
        preferred.sort(
            key = lambda c: (
                0 if c["true_bounds"] else 1,
                0 if c["is_proper"] else 1,
                0 if c["both_cross"] else 1,
                -c["grid_step"],
                abs(c["num_sents"] - 6),
                -min(c["left_cross"], c["right_cross"]),
                c["query_start"],
            )
        )
        top_k = preferred[: min(3, len(preferred))]
        picked = top_k[random.Random(x = key).randrange(len(top_k))]

    a, b = picked["a"], picked["b"]
    first = sentences[a]["first"]
    last = sentences[b - 1]["last"]
    envelope_text = segment_text_from_tokens(
        tokens = mapped,
        first = first,
        last = last,
        raw_text = raw_text,
        lang = lang,
    )
    minimal_units = build_minimal_causal_units(
        mapped_tokens = mapped,
        total_dur = total_dur,
        raw_text = raw_text,
        lang = lang,
    )
    return {
        "sentences": sentences,
        "table_text": format_causal_segments(segments = sentences),
        "minimal_units": minimal_units,
        "minimal_table_text": format_causal_segments(segments = minimal_units),
        "tokens": mapped,
        "query_start": picked["query_start"],
        "query_end": picked["query_end"],
        "t_a": picked["t_a"],
        "t_b": picked["t_b"],
        "seg_range": [a, b],
        "first": first,
        "last": last,
        "left_cross_s": picked["left_cross"],
        "right_cross_s": picked["right_cross"],
        "envelope_text": envelope_text,
    }


def chunk_timecoded_segments(
    entries: list[dict],
    total_duration_s: float | None = None,
    max_chunk_s: float = 160.0,
    max_est_tokens: int = 6800,
) -> list[dict]:
    """把 >300s 视频（如 FineVideo 的 timecoded_text_to_speech）聚合成 <= 160s 且不超算力预算的子窗打轴任务。"""
    cleaned = []
    for entry in entries:
        txt = str(entry.get("text") or "").strip()
        if not txt:
            continue
        s = parse_hms_seconds(value = entry["start"])
        e = max(s, parse_hms_seconds(value = entry["end"]))
        cleaned.append({"start": s, "end": e, "text": txt})
    if not cleaned:
        return []

    chunks: list[dict] = []
    cur: list[dict] = []
    cur_start = cleaned[0]["start"]

    def flush(group: list[dict]) -> None:
        if not group:
            return
        off = max(0.0, float(group[0]["start"]))
        end = float(group[-1]["end"])
        if total_duration_s is not None:
            end = min(float(total_duration_s), end)
        dur = max(0.5, end - off)
        chunks.append({
            "sub_index": len(chunks),
            "offset_s": round(number = off, ndigits = 3),
            "duration_s": round(number = dur, ndigits = 3),
            "end_s": round(number = off + dur, ndigits = 3),
            "text": " ".join(item["text"] for item in group),
            "add_offset": True,
        })

    for item in cleaned:
        cand = cur + [item]
        cand_dur = item["end"] - (cand[0]["start"])
        cand_words = sum(len(x["text"].split()) + sum(1 for ch in x["text"] if ord(ch) > 127) for x in cand)
        cand_tokens = int(math.ceil(cand_dur * 13.0)) + 3 * cand_words
        prev_ends_sent = bool(cur and cur[-1]["text"][-1] in SENTENCE_END_CHARS)
        # 若超出时长/预算，或已接近 120s 且刚结束一个完整句子，则切分
        if cur and (cand_dur > max_chunk_s or cand_tokens > max_est_tokens or (cand_dur >= 120.0 and prev_ends_sent)):
            flush(group = cur)
            cur = [item]
            cur_start = item["start"]
        else:
            cur = cand
    flush(group = cur)
    return chunks
