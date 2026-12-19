"""分词：优先 jieba，未安装时退化为"单字 + 相邻二字"切分。

中文短文本（诗题、人名、诗句）用字级 bigram 做 BM25 召回是可用的，
这样即使一个第三方库都没装，检索链路也能跑起来。
"""
import re

_HAN = re.compile(r"[\u4e00-\u9fa5]")
_PUNCT = re.compile(r"[，。！？；：、“”‘’（）《》〈〉…—·,.!?;:\"'()\[\]{}<>/\\|]")

try:
    import jieba

    jieba.setLogLevel(20)
    HAS_JIEBA = True
except Exception:  # pragma: no cover - 环境差异
    HAS_JIEBA = False


def normalize(text):
    text = (text or "").strip().lower()
    text = _PUNCT.sub(" ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text):
    text = normalize(text)
    if not text:
        return []
    if HAS_JIEBA:
        return [t for t in jieba.lcut(text) if t.strip() and t not in _STOP]
    chars = _HAN.findall(text)
    grams = [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
    return [t for t in chars + grams if t not in _STOP]


# 停用词：除虚词外，必须包含"诗/作者/表达/感情/特点"这类泛化词。
# 原因：这类词几乎每道题都会出现，jieba 切分后个别篇目恰好切出独立词形，
# 会拿到很高的 IDF，把作者名（如"杜甫"）等真正的检索信号挤到后面。
_STOP = {
    "的", "了", "是", "在", "和", "与", "及", "或", "把", "被", "让", "给", "对",
    "从", "到", "向", "于", "以", "为", "之", "其", "而", "则", "也", "都", "还",
    "又", "就", "很", "太", "最", "更", "不", "没", "有", "个", "首", "这", "那",
    "哪", "吗", "呢", "啊", "吧", "呀", "哦", "么", "我", "你", "他", "她", "它",
    "我们", "你们", "他们", "请", "问", "请问", "一下", "应该", "可以", "能", "会",
    "要", "想", "说", "讲", "帮", "帮我", "解释", "分析", "讲解", "赏析", "鉴赏",
    "理解", "概括", "总结", "什么", "怎么", "怎样", "怎么样", "什么样", "为什么",
    "如何", "哪些", "哪里", "哪个", "多少", "是否", "有没有", "是不是", "这首",
    "那首", "一首", "一篇", "这个", "那个", "诗句", "句子", "作品", "内容", "意思",
    "什么意思", "含义", "作用", "好处", "妙处", "效果", "特点", "特色", "手法",
    "修辞", "表达", "感情", "情感", "主题", "思想", "主旨", "作者", "诗人", "诗",
    "词", "曲", "文", "课文", "诗歌", "古诗", "古诗词", "初中", "高中", "学生",
    "老师", "学段", "年级", "谁", "哪位", "哪些人", "大家", "人民",
    "一张", "一个", "一位", "一只", "一本", "一件", "一条", "一次", "一段",
}


def split_sentences(text):
    parts = re.split(r"(?<=[。！？；])", text or "")
    return [p.strip() for p in parts if p.strip()]
