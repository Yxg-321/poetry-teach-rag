"""命令行入口。

用法：
    python cli.py -q "大漠孤烟直，长河落日圆好在哪里" --stage 初中
    python cli.py            # 进入交互模式
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.env import load_env  # noqa: E402
from src.pipeline import QA  # noqa: E402


def show(res):
    print("-" * 60)
    print(f"问题：{res['question']}")
    print(f"学段：{res['stage']}｜模式：{res['mode']}｜耗时：{res['latency_ms']} ms")
    print("\n命中篇目：")
    if not res["hits"]:
        print("  （无）")
    for i, h in enumerate(res["hits"], 1):
        print(f"  {i}. 《{h['title']}》{h['author']}（{h['dynasty']}·{h['stage']}{h['grade']}）"
              f" score={h['score']} coverage={h['coverage']}")
    print("\n答案：")
    print(res["answer"])
    if res.get("llm_error"):
        print(f"\n大模型调用失败，已降级离线抽取：{res['llm_error']}")
    if res.get("usage"):
        u = res["usage"]
        cost = f"｜估算费用 {u['cost_cny']} 元" if u.get("cost_cny") is not None else ""
        print(f"\nToken：输入 {u['prompt_tokens']} / 输出 {u['completion_tokens']}{cost}")
    if res.get("verify"):
        ok = "通过" if res["verify"]["ok"] else "未通过（已降级）"
        print(f"\n引用校验：{ok}｜引用 {res['verify']['cited']}")


def main():
    load_env()  # 读取项目根目录 .env（不存在或未填 Key 则保持离线抽取模式）
    parser = argparse.ArgumentParser(description="古诗词教学知识库问答 Demo")
    parser.add_argument("-q", "--question", help="单次提问")
    parser.add_argument("--stage", default="初中", choices=["初中", "高中"])
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--no-vector", action="store_true", help="强制只用 BM25")
    args = parser.parse_args()

    qa = QA(use_vector=not args.no_vector)

    if args.question:
        show(qa.ask(args.question, stage=args.stage, k=args.k))
        return

    print("交互模式：输入问题回车，输入 q 退出。")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q in {"q", "quit", "exit"}:
            break
        if not q:
            continue
        show(qa.ask(q, stage=args.stage, k=args.k))


if __name__ == "__main__":
    main()
