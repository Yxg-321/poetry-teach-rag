"""语料 / 评测集静态校验（不依赖第三方库）。

用法：
    python scripts/validate_data.py

检查项：
- 语料：必填字段非空、id / 诗题唯一、学段合法、原文与标点规范、列表字段非空、赏析/译文长度上限；
- 评测集：id 唯一、expect_ids 必须存在于语料、应拒答题不得带 expect_ids、
  可答题的 key_points 非空、问题非空。
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

REQUIRED = [
    "id", "title", "author", "dynasty", "stage", "grade", "content",
    "notes", "translation", "appreciation", "exam_points", "misconceptions",
    "teaching_points",
]
LIST_FIELDS = ["exam_points", "misconceptions", "teaching_points"]
FULLWIDTH_PUNCT = "，。！？；：、“”‘’（）《》〈〉…—·"
ASCII_PUNCT_RE = re.compile(r"[,.!?;:\"']")


def validate_poems(path):
    errors = []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    poems = data["poems"] if isinstance(data, dict) else data
    ids, titles = set(), set()
    for p in poems:
        pid = p.get("id", "<无id>")
        for field in REQUIRED:
            if field not in p or p[field] in ("", None):
                errors.append(f"{pid}: 字段缺失或为空 {field}")
        if pid in ids:
            errors.append(f"{pid}: id 重复")
        ids.add(pid)
        title = p.get("title")
        if title in titles:
            errors.append(f"{pid}: 诗题重复《{title}》")
        titles.add(title)
        if p.get("stage") not in ("初中", "高中"):
            errors.append(f"{pid}: stage 非法 {p.get('stage')!r}")
        content = p.get("content", "")
        if content and content.rstrip("”’\"")[-1] not in "。！？":
            errors.append(f"{pid}: 原文结尾不是全角 。！？")
        bad = ASCII_PUNCT_RE.findall(content + p.get("translation", ""))
        if bad:
            errors.append(f"{pid}: 译文/原文含半角标点 {sorted(set(bad))}")
        for lf in LIST_FIELDS:
            v = p.get(lf)
            if not isinstance(v, list) or not v:
                errors.append(f"{pid}: {lf} 必须是非空数组")
            elif any(not isinstance(x, str) or not x.strip() for x in v):
                errors.append(f"{pid}: {lf} 含空元素")
        # 《琵琶行并序》含小序约 871 字，为全库最长；上限放到 1000 字
        if len(content) > 1000:
            errors.append(f"{pid}: 原文过长 {len(content)} 字（超过 1000）")
        if len(p.get("appreciation", "")) > 200:
            errors.append(f"{pid}: 赏析超过 200 字")
    return poems, errors


def validate_testset(path, poems):
    errors = []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cases = data["cases"] if isinstance(data, dict) else data
    poem_ids = {p["id"] for p in poems}
    poem_titles = {p["title"] for p in poems}
    ids = set()
    for c in cases:
        cid = c.get("id", "<无id>")
        if cid in ids:
            errors.append(f"{cid}: id 重复")
        ids.add(cid)
        if not (c.get("question") or "").strip():
            errors.append(f"{cid}: question 为空")
        expect_abstain = bool(c.get("expect_abstain"))
        expect_ids = c.get("expect_ids", [])
        for pid in expect_ids:
            if pid not in poem_ids:
                errors.append(f"{cid}: expect_ids 含不存在的 {pid}")
        if expect_abstain and expect_ids:
            errors.append(f"{cid}: 应拒答用例不应带 expect_ids")
        if not expect_abstain and not expect_ids:
            errors.append(f"{cid}: 可答用例必须给 expect_ids")
        if not expect_abstain and not c.get("key_points"):
            errors.append(f"{cid}: 可答用例缺少 key_points")
        if re.search(r"[?？]", (c.get("question") or "")) is None:
            pass  # 不强制问号
        _ = poem_titles
    return cases, errors


def main():
    poems_path = os.path.join(ROOT, "data", "poems.json")
    testset_path = os.path.join(ROOT, "data", "testset.json")
    poems, errs = validate_poems(poems_path)
    cases, cerrs = validate_testset(testset_path, poems)
    all_errs = errs + cerrs
    by_stage = {}
    for p in poems:
        by_stage[p["stage"]] = by_stage.get(p["stage"], 0) + 1
    by_type = {}
    for c in cases:
        by_type[c.get("type", "未分类")] = by_type.get(c.get("type", "未分类"), 0) + 1
    print(f"语料 {len(poems)} 首：{by_stage}")
    print(f"评测集 {len(cases)} 条：{by_type}")
    if all_errs:
        print(f"\n发现 {len(all_errs)} 个问题：")
        for e in all_errs:
            print(" -", e)
        sys.exit(1)
    print("校验通过")


if __name__ == "__main__":
    main()
