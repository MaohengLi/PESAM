"""Grounded options for the structured evidence record. No sample gold labels enter here."""
from __future__ import annotations

from itertools import combinations
import hashlib
import json
from pathlib import Path
import re


FIELD_NAMES = ("spans", "operators", "modality_relation", "history_ref")
MODALITIES = ("text", "audio", "vision")
MAX_OPTIONS = 6
SCHEMA = "structured_atom_v1"

# Precision-oriented weak supervision for written Mandarin. An abstention is
# intentional: many spoken emotion cues are not evaluative phrases in the transcript.
POSITIVE = """高兴 开心 快乐 幸福 快乐 感动 感激 感谢 谢谢 喜欢 满意 精彩 漂亮 好看
美丽 幸好 太好了 美好 棒极了 优秀 出色 温暖 安心 放心 不错 喜悦 舒服 佩服
值得 欣慰 有趣 惊喜 舒心 成功 可爱 厉害 拍手叫好 太棒 喜爱 珍惜 赞同 支持
羡慕 拥护 挺好 顺利 骄傲 赞美 期待 有意思 愉快 好听 迷人 可靠 感人""".split()
NEGATIVE = """失望 伤心 难受 生气 恼火 愤怒 悲伤 痛苦 难过 烦恼 担心 害怕
委屈 讨厌 厌恶 糟糕 糟透了 差劲 可惜 后悔 尴尬 无聊 烦躁 紧张
绝望 沮丧 崩溃 怀疑 郁闷 可恶 可怕 糟心 嫌弃 丢脸 不满 愧疚 惭愧
失落 抱怨 遗憾 焦虑 苦恼 着急 慌张 难看 烂透了 痛心 反感 无奈 疲惫
受不了 够呛 刺耳 可悲 反对 荒唐 仓促 心酸 严重 恐怖 无助 懊恼""".split()
EVALUATION = {word: "positive" for word in POSITIVE}
EVALUATION.update({word: "negative" for word in NEGATIVE})
OPERATORS = {
    "negation": "谈不上 并非 一点也不 根本不 一点都不 并不 从不 不太 不再 不是 没有 毫不 不 没 未".split(),
    "attenuate": "有一点 有那么点 稍稍 稍微 有点 略微 略显 稍显 不怎么 不大 不太".split(),
    "intensify": "格外 特别 非常 极其 相当 十分 实在 太 真是 真 很 超级 更加 挺".split(),
    "contrast": "可是 但是 不过 然而 却 倒是 反倒 只是 可惜 但".split(),
}
ASPECTS = """画面 表演 演技 剧情 故事 结尾 结局 收尾 人物 角色 导演 台词
配音 音乐 声音 效果 演员 电影 电视剧 节目 设计 质量 服务 作品
这件事 这个人 这部片 这部剧 这件事情 做法 态度 想法 表现""".split()


def _literal_pattern(words):
    return re.compile("|".join(map(re.escape, sorted(set(words), key=lambda w: (-len(w), w)))))


EVAL_PATTERN = _literal_pattern(EVALUATION)
OP_BY_WORD = {word: op for op, words in OPERATORS.items() for word in words}
OP_PATTERN = _literal_pattern(OP_BY_WORD)
ASPECT_PATTERN = _literal_pattern(ASPECTS)
CLAUSE = re.compile(r"[^，。！？；、,.!?;\n\r]+")


def _options(prefix, values, preferred, sample_id):
    # Counterbalance positive option positions independently of their weak labels.
    values = list(dict.fromkeys(values))[:MAX_OPTIONS - 1]
    values.sort(key=lambda v: hashlib.sha256(f"{sample_id}|{prefix}|{v}".encode()).digest())
    unknown = "none" if prefix == "history_ref" else "unknown"
    target = 1 + values.index(preferred) if preferred in values else -100
    return [f"{prefix}: {v}" for v in [unknown, *values]], target


def text_evidence(text):
    """Extract exact quoted spans and conservative operator scopes within clauses."""
    cues, operators = [], []
    for clause in CLAUSE.finditer(text):
        segment = clause.group()
        found = list(EVAL_PATTERN.finditer(segment))
        links = list(OP_PATTERN.finditer(segment))
        for match in found:
            start = match.start()
            # Single 自-contained quotation; do not cross clauses or translate.
            adjacent = [op for op in links if op.end() <= start and start - op.end() <= 2]
            quote_start = adjacent[-1].start() if adjacent else start
            quote = segment[quote_start:match.end()]
            aspects = [a for a in ASPECT_PATTERN.finditer(segment[:quote_start])
                       if quote_start - a.end() <= 8]
            aspect = aspects[-1].group() if aspects else None
            value = f"“{quote}”" + (f" about “{aspect}”" if aspect else "")
            if len(cues) < 4:
                cues.append({"value": value, "start": clause.start() + quote_start,
                             "end": clause.start() + match.end(), "base": EVALUATION[match.group()]})
            # Bind to the nearest following cue only. Exclude any intervening
            # predicate. A contrast marker alone does not establish overall valence.
            prev_end = max((m.end() for m in found if m.end() <= start), default=0)
            for op in links:
                if not prev_end <= op.start() < op.end() <= start:
                    continue
                kind = OP_BY_WORD[op.group()]
                max_gap = 9 if kind == "contrast" else 2
                if start - op.end() > max_gap:
                    continue
                value = f"{kind} “{op.group()}” -> “{match.group()}”"
                if value not in [item["value"] for item in operators] and len(operators) < 4:
                    operators.append({"kind": kind, "value": value})
    return {"cues": cues, "operators": operators}


def _modal_pairs(record):
    output = []
    for i, j in combinations(MODALITIES, 2):
        a, b = record["modalities"][i], record["modalities"][j]
        first, second = a["band"], b["band"]
        if "unknown" in (first, second):
            continue
        relation = ("agree" if first == second else
                    "neutral_difference" if "neutral" in (first, second) else "oppose")
        output.append((f"{i}={first}/{j}={second} {relation}", relation,
                       min(a["confidence"], b["confidence"])))
    return output


def modality_prompt(record):
    fields = []
    for name in MODALITIES:
        item = record["modalities"][name]
        fields.append(f"{name}=unavailable" if item["score"] is None else
                      f"{name}={item['band']} (estimate {item['score']:+.2f}, probability {item['confidence']:.2f})")
    return "Independent modality estimates for Step 0: " + ", ".join(fields) + "."


def field_choices(record, sources):
    """Return grounding-constrained alternatives and independent weak targets.

    sources are (negative relative step, role) from the actual C2 router.
    The gold multimodal score and human modality labels are not inputs here.
    """
    cues = [item["value"] for item in record["text_evidence"]["cues"]]
    operators = [item["value"] for item in record["text_evidence"]["operators"]]
    span_choices = list(cues)
    if len(cues) > 1:
        span_choices.append(" + ".join([cues[0], cues[-1]]))
    sid = record["sample_id"]
    span = _options("spans", span_choices, span_choices[-1] if span_choices else None, sid)
    scope_choices = list(operators)
    if len(operators) > 1:
        scope_choices.append(" + ".join([operators[0], operators[-1]]))
    scope = _options("operators", scope_choices, scope_choices[-1] if scope_choices else None, sid)
    pairs = _modal_pairs(record)
    # Prefer the clearest conflict when supported; otherwise cite the reliable pair.
    pair = max(pairs, key=lambda item: (item[1] == "oppose", item[2]), default=None)
    relation = _options("modality_relation", [item[0] for item in pairs], pair[0] if pair else None, sid)
    roles_by_step = {}
    for step, role in sources:
        step = int(step)
        if step >= 0:
            raise ValueError("History provenance must point to an earlier transcript")
        parts = roles_by_step.setdefault(step, [])
        for part in str(role).split("+"):
            if part not in parts:
                parts.append(part)
    steps = [f"Step {s} ({'+'.join(roles_by_step[s])})" for s in sorted(roles_by_step)]
    # This is deterministic provenance, identical across arms. A choice head
    # without a relevance annotation would otherwise produce arbitrary steps.
    reference = (["history_ref: " + (" + ".join(steps) if steps else "none")], -100)
    fields = [span, scope, relation, reference]
    options, targets = [item[0] for item in fields], [item[1] for item in fields]
    if targets[0] >= 0 and targets[1] >= 0:
        allowed = operator_span_compat(options)[targets[0]]
        if not allowed[targets[1]]:
            targets[1] = next((i for i in range(1, len(allowed)) if allowed[i]), -100)
    return options, targets


def operator_span_compat(options):
    """Compatibility matrix over the first two option lists, independent of weak targets."""
    scope_targets = [re.findall(r'-> “([^”]+)”', op) for op in options[1]]
    return [[i == 0 or bool(targets) and all(t in cited for t in targets)
             for i, targets in enumerate(scope_targets)] for cited in options[0]]


def combination_atoms(record):
    """Rule-based signature independent of ablation arm and generated record."""
    types = sorted({item["kind"] for item in record["text_evidence"]["operators"]})
    if not types:
        types = ["no_matched_operator"]
    pairs = _modal_pairs(record)
    ranked = max(pairs, key=lambda p: (p[1] == "oppose", p[2]), default=None)
    return tuple([*(f"op={op}" for op in types), f"pair={ranked[0] if ranked else 'unknown'}"])


def combination_signature(record):
    return "|".join(combination_atoms(record))


def load_atomic_records(path):
    path = Path(path)
    if path.is_dir():
        path = path / "records.jsonl"
    rows = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = row["sample_id"]
            if key in rows or row.get("schema") != SCHEMA:
                raise ValueError(f"Duplicate or incompatible evidence record: {key}")
            rows[key] = row
    return rows
