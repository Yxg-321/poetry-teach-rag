"""本地 Web 服务：网页问答 + JSON 接口。

启动：
    python app.py            # http://127.0.0.1:5000
"""
import os
import sys

from flask import Flask, jsonify, request, send_from_directory

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.env import load_env  # noqa: E402
load_env()  # 须在实例化 QA 之前加载，决定生成模式（llm / extractive）

from src.pipeline import QA  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(BASE, "web"), static_url_path="/static")

USE_VECTOR = os.environ.get("USE_VECTOR", "1") != "0"
qa = QA(use_vector=USE_VECTOR)


@app.get("/")
def index():
    return send_from_directory(os.path.join(BASE, "web"), "index.html")


@app.get("/api/health")
def health():
    return jsonify(
        {
            "ok": True,
            "poems": len(qa.poems),
            "retrieval": qa.retriever.mode,
            "generation": qa.mode,
        }
    )


@app.post("/api/ask")
def ask():
    body = request.get_json(silent=True) or {}
    question = (body.get("question") or "").strip()
    stage = body.get("stage") or "初中"
    if not question:
        return jsonify({"error": "question 不能为空"}), 400
    res = qa.ask(question, stage=stage)
    return jsonify(res)


if __name__ == "__main__":
    print(f"[app] 语料 {len(qa.poems)} 首｜检索 {qa.retriever.mode}｜生成 {qa.mode}")
    app.run(host="127.0.0.1", port=5000, debug=False)
