"""语料读取与检索块拼装。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_POEMS = os.path.join(ROOT, "data", "poems.json")


def build_retrieve_text(poem):
    """检索块 = 诗题 + 作者 + 朝代 + 原文 + 考点 + 教学要点 + 学段 + 注释。

    父块（整条 JSON）只用于生成，检索块单独拼，命中后回填父块，
    避免诗句被截断成半句。
    """
    fields = [
        poem.get("title", ""),
        poem.get("author", ""),
        poem.get("dynasty", ""),
        poem.get("content", ""),
        " ".join(poem.get("exam_points", [])),
        " ".join(poem.get("teaching_points", [])),
        poem.get("stage", ""),
        poem.get("grade", ""),
        poem.get("notes", ""),
    ]
    return " ".join(f for f in fields if f)


def load_poems(path=None):
    path = path or DEFAULT_POEMS
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    poems = data["poems"] if isinstance(data, dict) else data
    for poem in poems:
        poem["retrieve_text"] = build_retrieve_text(poem)
    if not poems:
        raise ValueError(f"语料为空：{path}")
    return poems


def load_testset(path=None):
    path = path or os.path.join(ROOT, "data", "testset.json")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["cases"] if isinstance(data, dict) else data
