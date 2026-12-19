"""评测：在 data/testset.json 上跑指标。

指标口径（写简历时只用这里真算出来的数）：
- Recall@3       正确篇目是否落在检索前 3
- Top1准确率     检索第 1 位是否就是正确篇目
- MRR@3          正确篇目在前 3 中名次的倒数均值（越接近 1 排得越靠前）
- 要点覆盖率     答案中出现了多少比例的参考答案采分点（关键词级，粗略）
- 引用准确率     答案引用的《诗题》是否都在命中结果内（即未被校验降级）
- 拒答准确率     应拒答的题是否拒答；同时看"误拒答数"（该答却拒了）
- 降级数         校验未通过、被丢弃生成并降级为原文直出的条数
- 校验重试数     生成成功但校验未过、带失败原因重写一次（重试后仍可能降级）
- 模型调用失败数 大模型调用异常（超时/鉴权/计费）后回落离线抽取的条数

用法：
    python evaluate.py                 # 按当前 .env 配置的模式评测（有 Key 即 LLM 模式）
    python evaluate.py --no-vector
    python evaluate.py --compare       # 离线抽取 vs 大模型 双模式对比；
                                       # 写 eval/compare.json，并回写 README 对比表
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.env import load_env  # noqa: E402
from src.pipeline import QA  # noqa: E402
from src.store import load_testset  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
README = os.path.join(ROOT, "README.md")
COMPARE_START = "<!-- EVAL_COMPARE_START -->"
COMPARE_END = "<!-- EVAL_COMPARE_END -->"

METRIC_ROWS = [
    "语料篇目数", "检索模式", "测试用例数", "Recall@3", "Top1准确率",
    "MRR@3", "要点覆盖率", "引用准确率", "拒答准确率", "误拒答数",
    "降级数", "校验重试数", "模型调用失败数", "平均耗时ms", "输入tokens",
    "输出tokens", "合计tokens", "合计费用元",
]


def run_eval(qa, cases, k=4, verbose=True):
    rows = []
    for case in cases:
        res = qa.ask(case["question"], stage=case.get("stage", "初中"), k=k)
        top3 = [h["title"] for h in res["hits"][:3]]
        expect_titles = []
        for pid in case.get("expect_ids", []):
            for p in qa.poems:
                if p["id"] == pid:
                    expect_titles.append(p["title"])

        recall = any(t in top3 for t in expect_titles) if expect_titles else None
        rank = (
            next((i + 1 for i, t in enumerate(top3) if t in expect_titles), None)
            if expect_titles else None
        )
        points = case.get("key_points", [])
        covered = sum(1 for kp in points if kp in res["answer"])
        coverage = covered / len(points) if points else None
        usage = res.get("usage") or {}
        rows.append(
            {
                "id": case["id"],
                "type": case.get("type", ""),
                "question": case["question"],
                "expect": expect_titles,
                "top3": top3,
                "recall@3": recall,
                "top1": (top3[0] in expect_titles) if (expect_titles and top3) else (
                    False if expect_titles else None
                ),
                "mrr@3": (1.0 / rank if rank else 0.0) if expect_titles else None,
                "point_coverage": coverage,
                "citation_ok": res["verify"]["ok"] if res.get("verify") else False,
                "abstained": bool(res["abstained"]),
                "abstain_correct": bool(res["abstained"]) == bool(case.get("expect_abstain")),
                "downgraded": bool(res.get("downgraded")),
                "verify_retried": bool(res.get("verify_retried")),
                "verify_reasons": (res.get("verify") or {}).get("reasons", []),
                "answer": res["answer"],
                "llm_error": res.get("llm_error"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "cost_cny": usage.get("cost_cny"),
                "latency_ms": res["latency_ms"],
            }
        )
        flag = "OK " if (recall is not False and rows[-1]["abstain_correct"]) else "!! "
        if verbose:
            print(
                f"{flag}{case['id']} {case.get('type', '')} | top3={top3} | "
                f"abstain={rows[-1]['abstained']} | {res['latency_ms']}ms"
            )
    return rows


def summarize(qa, rows):
    answerable = [r for r in rows if r["recall@3"] is not None]
    abstainable = [r for r in rows if r["abstained"] or r["recall@3"] is None]
    covered_rows = [r for r in rows if r["point_coverage"] is not None]
    answered_rows = [r for r in rows if not r["abstained"]]

    metrics = {
        "语料篇目数": len(qa.poems),
        "检索模式": qa.retriever.mode,
        "生成模式": qa.mode,
        "测试用例数": len(rows),
        "Recall@3": round(
            sum(1 for r in answerable if r["recall@3"]) / max(1, len(answerable)), 3
        ),
        "Top1准确率": round(
            sum(1 for r in answerable if r.get("top1")) / max(1, len(answerable)), 3
        ),
        "MRR@3": round(
            statistics.mean([r["mrr@3"] for r in answerable if r.get("mrr@3") is not None]),
            3,
        ) if answerable else None,
        "要点覆盖率": round(
            statistics.mean([r["point_coverage"] for r in covered_rows]), 3
        ) if covered_rows else None,
        "引用准确率": round(
            sum(1 for r in answered_rows if r["citation_ok"]) / max(1, len(answered_rows)), 3
        ),
        "拒答准确率": round(
            sum(1 for r in abstainable if r["abstain_correct"]) / max(1, len(abstainable)), 3
        ) if abstainable else None,
        "误拒答数": sum(1 for r in answerable if r["abstained"]),
        "降级数": sum(1 for r in answered_rows if r["downgraded"]),
        "校验重试数": sum(1 for r in answered_rows if r.get("verify_retried")),
        "模型调用失败数": sum(1 for r in rows if r["llm_error"]),
        "平均耗时ms": int(statistics.mean([r["latency_ms"] for r in rows])),
    }
    totals = [r["total_tokens"] for r in rows if r["total_tokens"]]
    if totals:
        metrics["输入tokens"] = sum(r["prompt_tokens"] or 0 for r in rows)
        metrics["输出tokens"] = sum(r["completion_tokens"] or 0 for r in rows)
        metrics["合计tokens"] = sum(totals)
    costs = [r["cost_cny"] for r in answered_rows if r["cost_cny"] is not None]
    if costs:
        metrics["合计费用元"] = round(sum(costs), 6)
    return metrics


def _fmt(key, value):
    if value is None:
        return "—"
    if key in ("输入tokens", "输出tokens", "合计tokens"):
        return f"{int(value):,}"
    if key == "合计费用元":
        return f"{value:.4f} 元"
    if key == "平均耗时ms":
        return f"{int(value)} ms"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def render_compare(m_off, m_llm, model, generated_at):
    lines = [
        f"> 由 `python evaluate.py --compare` 自动生成（{generated_at}）。",
        f"> 语料 {m_llm.get('语料篇目数', '—')} 首、用例 {m_llm.get('测试用例数', '—')} 条，"
        "指标只证明链路有效，不代表真实教学效果；"
        "要点覆盖率为关键词粗匹配，正式报数前需人工抽检；"
        "大模型输出有随机性，单次评测存在波动（可多跑几次取均值）。",
        "",
        f"| 指标 | 离线抽取模式 | 大模型模式（{model}） |",
        "|---|---|---|",
    ]
    for key in METRIC_ROWS:
        lines.append(f"| {key} | {_fmt(key, m_off.get(key))} | {_fmt(key, m_llm.get(key))} |")
    return "\n".join(lines)


def update_readme(block):
    """把对比表写入 README 的两个标记之间；标记不存在时返回 False。"""
    if not os.path.exists(README):
        return False
    with open(README, encoding="utf-8") as f:
        text = f.read()
    if COMPARE_START not in text or COMPARE_END not in text:
        return False
    pre = text.split(COMPARE_START, 1)[0]
    post = text.split(COMPARE_END, 1)[1]
    new_text = pre + COMPARE_START + "\n" + block + "\n" + COMPARE_END + post
    with open(README, "w", encoding="utf-8") as f:
        f.write(new_text)
    return True


def write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--no-vector", action="store_true")
    parser.add_argument("--out", default=os.path.join(ROOT, "eval", "latest.json"))
    parser.add_argument("--compare", action="store_true",
                        help="离线抽取 vs 大模型 双模式对比，并回写 README")
    parser.add_argument("--extractive", action="store_true",
                        help="强制离线抽取模式（不调用大模型，适合跑检索消融）")
    args = parser.parse_args()
    load_env()  # 读取项目根目录 .env（有 Key 则按大模型模式评测）

    cases = load_testset()
    use_vector = not args.no_vector

    if args.compare:
        from src import generator
        if not generator.llm_available():
            print("未配置 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL，无法进行双模式对比。"
                  "请先在 .env 中填入。")
            sys.exit(1)
        qa_off = QA(use_vector=use_vector, verbose=False, mode="extractive")
        print("=== 离线抽取模式 ===")
        rows_off = run_eval(qa_off, cases, k=args.k)
        m_off = summarize(qa_off, rows_off)
        print("\n=== 大模型模式 ===")
        qa_llm = QA(use_vector=use_vector, verbose=False, mode="llm")
        rows_llm = run_eval(qa_llm, cases, k=args.k)
        m_llm = summarize(qa_llm, rows_llm)

        model = os.environ.get("LLM_MODEL", "llm")
        generated_at = time.strftime("%Y-%m-%d %H:%M")
        block = render_compare(m_off, m_llm, model, generated_at)
        print("\n=== 对比 ===")
        print(block)
        write_json(os.path.join(ROOT, "eval", "compare.json"), {
            "generated_at": generated_at,
            "model": model,
            "offline": {"metrics": m_off, "rows": rows_off},
            "llm": {"metrics": m_llm, "rows": rows_llm},
        })
        write_json(args.out, {"metrics": m_llm, "rows": rows_llm})
        if update_readme(block):
            print(f"\n对比表已写入 README（{os.path.relpath(README, ROOT)}），"
                  f"明细见 eval/compare.json")
        else:
            print("\n[警告] README 中未找到对比表标记，未自动回写；"
                  "请手动粘贴上面的表格。")
        return

    qa = QA(use_vector=use_vector,
            mode="extractive" if args.extractive else None)
    rows = run_eval(qa, cases, k=args.k)
    metrics = summarize(qa, rows)

    print("\n=== 指标 ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    write_json(args.out, {"metrics": metrics, "rows": rows})
    print(f"\n明细已写入 {args.out}")


if __name__ == "__main__":
    main()
