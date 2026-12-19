"""生成后校验：答案必须可回溯到检索命中的资料，否则视为不可信、走降级。

校验三层：
1. 引用的每一首《诗题》都必须在命中资料内（防编造篇目）；
2. 答案非空、至少引用一个篇目、且引用了主命中（top1）的篇目；
3. 大模型模式下额外要求句子级证据编号 [资料n]，编号必须落在 1..len(hits) 内。
"""
import re

TITLE_RE = re.compile(r"《([^》]{1,30})》")
MARKER_RE = re.compile(r"\[资料\s*(\d+)\]")


def cited_titles(answer):
    return TITLE_RE.findall(answer or "")


_SUFFIX_RE = re.compile(r"（[^）]*）$")
# 题名里的分隔/装饰符：教材写《扬州慢（淮左名都）》，口语常写《扬州慢·淮左名都》，
# 曲牌写【正宫】【端正好】，比对时一律忽略这些符号。
_LOOSE_RE = re.compile(r"[·（）()【】《》〈〉\s]")


def _base(title):
    """去掉“（并序）/（节选）/（其五）/（小住京华）”这类副题后的主名。"""
    t = _SUFFIX_RE.sub("", title or "")
    return re.sub(r"并序$", "", t)


def _loose(title):
    return _LOOSE_RE.sub("", title or "")


def resolve_title(title, titles):
    """把《琵琶行》《离骚》《饮酒》这类常见简称归一到语料里的规范篇目名。

    只做无歧义归一：候选与简称主名相同、或以“·/（”接续简称，或忽略
    “·/（）/【】”后完全相同（《扬州慢·淮左名都》≈《扬州慢（淮左名都）》）。
    同词牌多首（如《念奴娇》对应赤壁怀古/过洞庭）不猜，交由调用方按未收录处理。
    """
    if not title:
        return title
    if title in titles:
        return title
    loose = _loose(title)
    for cand in titles:
        if not cand:
            continue
        if _loose(cand) == loose:
            return cand
        if cand.startswith(title) and cand[len(title):len(title) + 1] in ("·", "（"):
            return cand
        if len(title) > len(cand) and title.endswith(cand) \
                and title[-len(cand) - 1] in ("·", "（"):
            return cand
        base = _base(title)
        if base and _base(cand) == base:
            return cand
    return title


def _canonical(title, pool):
    """把模型写出的篇目名归一到资料内的规范篇目名。

    兼容常见写法（不算幻觉引用）：
    - 只写词牌/前半段/去掉副题：《水调歌头》→《水调歌头（明月几时有）》、《琵琶行》→《琵琶行并序》
    - 带上出处前缀：《诗经·关雎》→《关雎》
    pool 按优先级排序（命中篇目在前），重名时优先取命中篇目。
    """
    return resolve_title(title, pool)


def cited_markers(answer):
    """返回答案里出现过的 [资料n] 编号集合（去重、升序）。"""
    return sorted({int(x) for x in MARKER_RE.findall(answer or "")})


def _eligible(hits):
    """有实际相关得分的命中才算合法证据（零分噪声篇目不进白名单）。"""
    return [h for h in hits if h.get("bm25", 0) > 0 or h.get("dense", 0) > 0]


def context_titles(hits):
    """资料本身提到的篇目（考点里常出现"与《某某》比较"这类交叉引用）。

    引用校验只约束"模型不许引入资料外的篇目"，
    资料内自带的交叉引用不算越界。
    """
    buf = []
    for h in _eligible(hits):
        p = h["poem"]
        buf.append(p.get("content", ""))
        buf.append(p.get("notes", ""))
        buf.append(p.get("translation", ""))
        buf.append(p.get("appreciation", ""))
        buf.extend(p.get("exam_points", []))
        buf.extend(p.get("misconceptions", []))
        buf.extend(p.get("teaching_points", []))
    return set(TITLE_RE.findall("\n".join(buf)))


def check(answer, hits, require_markers=False, extra_titles=()):
    """校验答案。

    require_markers=True 用于大模型生成（要求句子级证据编号）；
    extra_titles 是用户在问题里点名、但知识库明确告知“未收录”的篇目：
    模型在答句里说明“《X》未收录”不算幻觉引用。
    """
    answer = (answer or "").strip()
    eligible = _eligible(hits)
    allowed = {h["poem"]["title"] for h in eligible}
    supported = allowed | context_titles(hits) | set(extra_titles)
    # 先归一简称/带出处的写法，再判白名单与主命中引用；
    # 优先按命中顺序归一，避免同词牌多首时映射到非命中篇目
    ordered = [h["poem"]["title"] for h in eligible] + sorted(context_titles(hits)) \
        + list(extra_titles)
    # 教材式署名本身带书名号（如《诗经·秦风》《古诗十九首》），
    # 答案里写“《关雎》（《诗经·周南》）”属于出处标注，不是引用资料外篇目。
    author_keys = {_loose(h["poem"].get("author", "")) for h in eligible} - {""}
    cited = [_canonical(t, ordered) for t in cited_titles(answer)
             if _loose(t) not in author_keys]
    unsupported = [t for t in cited if t not in supported]
    markers = cited_markers(answer)
    bad_markers = [m for m in markers if m < 1 or m > len(hits)]
    top_title = hits[0]["poem"]["title"] if hits else None

    reasons = []
    if not answer:
        reasons.append("空答案")
    if not cited:
        reasons.append("未引用任何篇目")
    if not eligible:
        reasons.append("无有效命中")
    if cited and top_title and top_title not in cited:
        reasons.append(f"未引用主命中《{top_title}》")
    if unsupported:
        reasons.append("引用了资料外篇目：" + "、".join(unsupported))
    if require_markers:
        if not markers:
            reasons.append("缺少证据编号 [资料n]")
        if bad_markers:
            reasons.append(
                "证据编号越界：" + "、".join(f"[资料{m}]" for m in bad_markers)
            )

    return {
        "ok": not reasons,
        "reasons": reasons,
        "cited": cited,
        "unsupported": unsupported,
        "markers": markers,
        "allowed": sorted(allowed),
    }


def downgrade(hits):
    """校验不通过时的降级答案：只回原文与注释，不作文本生成。"""
    if not hits:
        return ""
    p = hits[0]["poem"]
    return (
        "【已降级为原文直出】生成的答案未通过引用校验，已按规约丢弃。\n\n"
        f"《{p['title']}》 {p['dynasty']}·{p['author']}\n"
        f"原文：{p['content']}\n"
        f"注释：{p.get('notes', '')}\n"
        f"考点：{'；'.join(p.get('exam_points', []))}\n"
        f"易错点：{'；'.join(p.get('misconceptions', []))}"
    )
