"""用本地 Mock 服务器验证大模型分支（不需要真实 API Key、不花钱）。

覆盖：
1. 正常链路：Prompt 带 [资料n] → 模型回答带编号 → 引用校验通过 → usage/耗时入库
1b. 校验失败重试：首次漏编号 → 带失败原因重写一次 → 通过，usage 合并
2. 幻觉篇目：回答引用资料外《燕歌行》→ 校验不通过 → 降级为原文直出
3. 缺证据编号：只有诗题没有 [资料n] → 校验不通过 → 降级
4. 接口 500：重试 1 次后仍失败 → 降级到离线抽取，不抛异常
5. 闸门优先：应拒答的问题不调用大模型
6. 校验单元：空答案 / 缺编号 / 编号越界 / 资料外篇目 / 简称归一 / extra_titles
7. 部分未收录提示（离线模式）
8. 检索闸门：名句未收录拒答、作者查询无零分噪声

运行：python scripts/mock_llm_test.py
"""
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

STATE = {"mode": "good", "calls": 0, "last_request": None}

GOOD_ANSWER = (
    "① 结论：《使至塞上》的“直”“圆”两个极简几何形态，写出边塞的雄浑与静穆。[资料1]\n"
    "② 原文依据：“大漠孤烟直，长河落日圆。”（《使至塞上》 王维）[资料1]\n"
    "③ 讲解：先让学生在纸上画一条竖线和一条圆，再回读诗句，体会画面的开阔与静止。[资料1]\n"
    "④ 易错提醒：不要把“圆”只理解成“落日很圆”，要落到边塞的壮阔与诗人的孤寂。[资料1]"
)
BAD_TITLE_ANSWER = (
    "① 结论：《使至塞上》写出了边塞的雄浑，与《燕歌行》可以对照阅读。[资料1]\n"
    "② 原文依据：“大漠孤烟直，长河落日圆。”[资料1]"
)
NO_MARKER_ANSWER = (
    "① 结论：《使至塞上》的“直”“圆”写出了边塞的雄浑与静穆。\n"
    "② 原文依据：“大漠孤烟直，长河落日圆。”"
)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # 静音访问日志
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        STATE["calls"] += 1
        STATE["last_request"] = {
            "path": self.path,
            "auth": self.headers.get("Authorization"),
            "body": json.loads(raw.decode("utf-8")),
        }
        mode = STATE["mode"]
        if mode == "error500":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error":"boom"}')
            return
        if mode == "flaky":  # 第一次漏编号，重试后守格式：验证“校验失败重试一次”
            content = NO_MARKER_ANSWER if STATE["calls"] == 1 else GOOD_ANSWER
        else:
            content = {
                "good": GOOD_ANSWER,
                "bad_title": BAD_TITLE_ANSWER,
                "no_marker": NO_MARKER_ANSWER,
            }[mode]
        body = {
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1234, "completion_tokens": 321, "total_tokens": 1555},
        }
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    saved_env = dict(os.environ)
    # Mock 在本机，不走系统 HTTP_PROXY（否则和 selenium 那次一样会被代理拦截）
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        os.environ.pop(key, None)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    os.environ["LLM_BASE_URL"] = f"http://127.0.0.1:{port}"
    os.environ["LLM_API_KEY"] = "test-key"
    os.environ["LLM_MODEL"] = "mock-model"
    os.environ["LLM_PRICE_IN"] = "1"
    os.environ["LLM_PRICE_OUT"] = "2"

    try:
        from src import verify
        from src.pipeline import QA

        qa = QA(use_vector=False, verbose=False)
        assert qa.mode == "llm", qa.mode

        q = "给初二学生讲《使至塞上》的直和圆"

        # 1. 正常链路
        STATE.update(mode="good", calls=0)
        res = qa.ask(q, stage="初中")
        assert res["mode"] == "llm" and not res["abstained"]
        assert res["downgraded"] is False, res["verify"]
        assert res["verify"]["ok"] is True, res["verify"]
        assert res["llm_error"] is None
        assert res["usage"]["prompt_tokens"] == 1234
        assert res["usage"]["completion_tokens"] == 321
        assert res["usage"]["total_tokens"] == 1555
        assert res["usage"]["cost_cny"] == round((1234 * 1 + 321 * 2) / 1_000_000, 6)
        req = STATE["last_request"]
        assert req["path"] == "/chat/completions"
        assert req["auth"] == "Bearer test-key"
        assert req["body"]["model"] == "mock-model"
        assert req["body"]["temperature"] == 0.2
        system_msg = req["body"]["messages"][0]["content"]
        user_msg = req["body"]["messages"][1]["content"]
        assert "来源编号" in system_msg and "[资料1]" in system_msg
        assert "[资料1]" in user_msg and "【资料】" in user_msg
        assert "面向初中生" in system_msg  # 学段分层生效
        print("PASS 1 正常链路：Prompt/usage/费用/校验均通过")

        # 1b. 首次缺编号 → 带失败原因重试一次 → 第二次通过，usage 合并
        STATE.update(mode="flaky", calls=0)
        res = qa.ask(q)
        assert STATE["calls"] == 2, STATE["calls"]
        assert res["downgraded"] is False and res["verify"]["ok"] is True
        assert res["verify_retried"] is True
        assert res["usage"]["total_tokens"] == 1555 * 2, res["usage"]
        retry_msg = STATE["last_request"]["body"]["messages"][1]["content"]
        assert "【重试要求】" in retry_msg and "证据编号" in retry_msg
        print("PASS 1b 校验失败重试：带失败原因重写一次 → 通过且 usage 合并")

        # 2. 引用资料外篇目 → 降级
        STATE.update(mode="bad_title", calls=0)
        res = qa.ask(q)
        assert res["verify"]["ok"] is False
        assert res["downgraded"] is True
        assert "燕歌行" in res["verify"]["unsupported"]
        assert res["answer"].startswith("【已降级为原文直出】")
        assert res["usage"] is not None  # 模型确实被调用并消耗了 token
        print("PASS 2 幻觉篇目：未通过校验 → 降级为原文直出")

        # 3. 有诗题但缺证据编号 → 降级
        STATE.update(mode="no_marker", calls=0)
        res = qa.ask(q)
        assert res["verify"]["ok"] is False
        assert res["downgraded"] is True
        assert any("证据编号" in r for r in res["verify"]["reasons"])
        assert res["answer"].startswith("【已降级为原文直出】")
        print("PASS 3 缺证据编号：未通过校验 → 降级")

        # 4. 接口 500 → 重试 1 次 → 降级到离线抽取，不抛异常
        STATE.update(mode="error500", calls=0)
        t0 = time.time()
        res = qa.ask(q)
        took = time.time() - t0
        assert STATE["calls"] == 2, STATE["calls"]
        assert res["llm_error"] and "500" in res["llm_error"]
        assert res["abstained"] is False
        assert "离线抽取模式" in res["answer"]
        assert res["verify"]["ok"] is True
        assert res["downgraded"] is False
        assert took >= 0.9  # 说明发生了 1 秒退避重试
        print(f"PASS 4 接口 500：调用 {STATE['calls']} 次、耗时 {took:.1f}s → 降级离线抽取")

        # 5. 闸门优先：应拒答时不调用大模型
        STATE.update(mode="good", calls=0)
        res = qa.ask("床前明月光是什么诗")
        assert res["abstained"] is True and res["hits"] == []
        assert STATE["calls"] == 0
        print("PASS 5 拒答闸门：未调用大模型直接拒答")

        # 6. verify 单元断言
        hits = qa.retriever.search("大漠孤烟直，长河落日圆", k=2)
        assert hits and hits[0]["poem"]["title"] == "使至塞上"
        assert verify.check("", hits)["ok"] is False
        assert verify.check("这是一首描写边塞景色的诗。", hits)["ok"] is False
        assert verify.check("《使至塞上》写边塞，没有编号。", hits)["ok"] is True
        assert verify.check("《使至塞上》写边塞，没有编号。", hits, require_markers=True)["ok"] is False
        assert verify.check("《使至塞上》写边塞。[资料9]", hits, require_markers=True)["ok"] is False
        assert verify.check("《使至塞上》写边塞。[资料1]", hits, require_markers=True)["ok"] is True
        # extra_titles：问题点名但未收录的篇目允许出现在“未收录”说明里，不视为幻觉引用
        partial = "《使至塞上》写边塞；《静夜思》未收录。[资料1]"
        assert verify.check(partial, hits, require_markers=True)["ok"] is False
        assert verify.check(partial, hits, require_markers=True, extra_titles=("静夜思",))["ok"] is True

        # 篇目简称归一：词牌简称、带出处前缀不算幻觉引用；真正的外篇目仍拦截
        def _fake_hit(title):
            return {"bm25": 1.0, "dense": 0.0, "poem": {
                "title": title, "content": "", "notes": "", "appreciation": "",
                "exam_points": [], "misconceptions": [], "teaching_points": [],
            }}

        h1 = [_fake_hit("水调歌头·明月几时有")]
        assert verify.check("《水调歌头》是苏轼的词。[资料1]", h1, require_markers=True)["ok"] is True
        h2 = [_fake_hit("关雎")]
        assert verify.check("《诗经·关雎》用比兴。[资料1]", h2, require_markers=True)["ok"] is True
        assert verify.check("《诗经·静女》用比兴。[资料1]", h2, require_markers=True)["ok"] is False
        print("PASS 6 校验单元：空答案/无引用/缺编号/编号越界/资料外篇目均拦截")

        # 7. 部分未收录提示（离线模式单独验证）
        for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
            os.environ.pop(k, None)
        qa_off = QA(use_vector=False, verbose=False)
        assert qa_off.mode == "extractive"
        res = qa_off.ask("《静夜思》和《春望》分别写了什么")
        assert res["abstained"] is False
        assert res["hits"][0]["title"] == "春望"
        assert res["answer"].startswith("（说明：本知识库未收录《静夜思》")
        assert res["verify"]["ok"] is True
        print("PASS 7 部分未收录提示：如实说明并只对收录篇目作答")

        # 8. 离线抽取回归：噪声篇目不再出现
        res = qa_off.ask("床前明月光是什么诗")
        assert res["abstained"] is True and res["hits"] == []
        res = qa_off.ask("杜甫的诗有什么特点")
        assert res["abstained"] is False
        assert res["hits"][0]["author"] == "杜甫"
        # 语料扩到 60 首后，杜甫篇目不止两首：断言命中均为杜甫且得分有效
        assert all(h["author"] == "杜甫" for h in res["hits"])
        assert all(h["score"] > 0 and h["coverage"] > 0 for h in res["hits"])
        print("PASS 8 检索闸门：名句未收录拒答、作者查询命中杜甫诗且无零分噪声")

        print("\n大模型分支 Mock 测试全部通过")
    finally:
        server.shutdown()
        os.environ.clear()
        os.environ.update(saved_env)


if __name__ == "__main__":
    main()
