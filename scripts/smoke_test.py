"""冒烟测试：不起服务器，直接用 Flask 测试客户端验证接口。

    python scripts/smoke_test.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app  # noqa: E402


def main():
    client = app.test_client()

    health = client.get("/api/health").get_json()
    print("health:", health)
    assert health["ok"] is True

    page = client.get("/")
    print("GET / ->", page.status_code, len(page.data), "bytes")
    assert page.status_code == 200

    cases = [
        ("大漠孤烟直，长河落日圆好在哪里？", "初中"),
        ("《声声慢》开头为什么连用叠字", "高中"),
        ("《静夜思》唐代版本和今天有什么差异", "初中"),
    ]
    for question, stage in cases:
        res = client.post("/api/ask", json={"question": question, "stage": stage}).get_json()
        head = (res["answer"] or "").splitlines()[0]
        print(f"\nQ: {question}\n  abstained={res['abstained']} "
              f"verify_ok={res['verify']['ok'] if res['verify'] else None}\n  {head}")

    empty = client.post("/api/ask", json={"question": "  "})
    print("\n空问题 ->", empty.status_code)
    assert empty.status_code == 400
    print("\n冒烟测试通过")


if __name__ == "__main__":
    main()
