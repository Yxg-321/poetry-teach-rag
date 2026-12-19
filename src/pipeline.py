"""问答主链路：意图护栏 → 检索 → 生成 → 校验（失败降级）。"""
import time

from . import generator, prompt, verify
from .retriever import Retriever
from .store import load_poems

# 面向中学生，先拦下"代写作业"类请求，不进入检索
HOMEWORK_ACTIONS = ("帮我写", "代写", "替我写", "直接写", "写一篇", "帮我答", "完成作业", "给我写")
HOMEWORK_OBJECTS = ("作文", "作业", "读后感", "赏析文章", "小论文", "演讲稿")

# 阈值在 99 首语料 + 48 条评测集上复标：停用词清洗后，仅凭作者名（"苏轼"等）也能过闸；
# 向量相似度在域外问句上可达 0.57（如"床前明月光"），故 MIN_DENSE 取 0.60 的保守值，
# 避免语义通道绕过拒答。扩语料或换 embedding 模型后需重新标定。
MIN_BM25 = 1.2     # BM25 原始分下限（零分文档已在检索层剔除）
MIN_DENSE = 0.60   # 向量余弦相似度下限（仅启用向量检索时生效，需按模型校准）


def _is_homework(question):
    q = question or ""
    return any(a in q for a in HOMEWORK_ACTIONS) and any(o in q for o in HOMEWORK_OBJECTS)


class QA:
    def __init__(self, poems=None, use_vector=True, verbose=True, mode=None):
        self.poems = poems or load_poems()
        self.retriever = Retriever(self.poems, use_vector=use_vector, verbose=verbose)
        # mode 可显式指定（评测做离线/在线对比时用），默认按环境变量自动判断
        if mode not in (None, "llm", "extractive"):
            raise ValueError(f"未知 mode：{mode}")
        self.mode = mode or ("llm" if generator.llm_available() else "extractive")

    def ask(self, question, stage="初中", k=4):
        start = time.time()
        question = (question or "").strip()
        if not question:
            return self._pack(question, stage, [], prompt.ABSTAIN_TEXT, None, start, True)

        if _is_homework(question):
            return self._pack(question, stage, [], prompt.HOMEWORK_TEXT, None, start, True)

        # 问题里点到《某诗》但语料没收 → 不让检索硬凑
        # 《琵琶行》《离骚》《饮酒》等简称先归一到规范篇目名（含副题的全名）
        mentioned_raw = verify.cited_titles(question)
        known_list = [p["title"] for p in self.poems]
        known = set(known_list)
        mentioned = [verify.resolve_title(t, known_list) for t in mentioned_raw]
        missing = [t for t in mentioned if t not in known]
        if mentioned and len(missing) == len(mentioned):
            msg = (
                f"本知识库未收录《{missing[0]}》，无法给出有依据的讲解。\n"
                f"目前共收录 {len(self.poems)} 首初高中必背篇目，"
                "扩充方式见 README 的“扩充语料”一节。"
            )
            return self._pack(question, stage, [], msg, None, start, True)
        # 同时点名了收录与未收录篇目：如实说明，只对收录部分作答
        notice = ""
        if missing:
            names = "、".join(f"《{t}》" for t in missing)
            notice = f"（说明：本知识库未收录{names}，以下仅针对已收录篇目作答。）\n\n"

        hits = self.retriever.search(question, k=k)
        # 明确点名了某首诗 → 把它提到第一位，避免被别的篇目挤掉
        if mentioned:
            hits.sort(key=lambda h: 0 if h["poem"]["title"] in mentioned else 1)
        top = hits[0] if hits else None
        max_bm25 = max((h["bm25"] for h in hits), default=0.0)
        max_dense = max((h.get("dense", 0.0) for h in hits), default=0.0)
        # BM25 命中的词还必须落在诗歌本体（题名/作者/原文）上：只命中注释里
        # “京华：北京”这类释义词，不足以判定问题在问诗（如“订去北京的机票”）。
        bm25_on_poem = any(
            h["bm25"] >= MIN_BM25 and h.get("primary", 0.0) > 0 for h in hits
        )
        low_conf = (
            top is None
            or (not bm25_on_poem and max_dense < MIN_DENSE)
        )
        if low_conf:
            return self._pack(question, stage, hits, prompt.ABSTAIN_TEXT, None, start, True)

        usage = None
        llm_error = None
        verify_retried = False
        if self.mode == "llm":
            try:
                answer, usage = generator.call_llm(question, hits, stage)
                report = verify.check(
                    answer, hits, require_markers=True, extra_titles=missing
                )
                # 生成成功但未过校验（多为模型漏写《诗题》或 [资料n]）→ 带原因重试一次，
                # 避免采样偶发导致的降级；仍不过才降级为原文直出。
                if not report["ok"] and "无有效命中" not in report["reasons"]:
                    verify_retried = True
                    note = (
                        "上一次作答未通过引用校验（"
                        + "；".join(report["reasons"])
                        + "）。请严格按四段格式重写：答案中至少出现一处完整的《诗题》"
                        "（照抄【资料】里的写法），每段句末标注 [资料n]，"
                        "不得引用【资料】以外的篇目。"
                    )
                    answer2, usage2 = generator.call_llm(
                        question, hits, stage, note=note
                    )
                    usage = generator.merge_usage(usage, usage2)
                    report2 = verify.check(
                        answer2, hits, require_markers=True, extra_titles=missing
                    )
                    if report2["ok"] or len(report2["reasons"]) <= len(report["reasons"]):
                        answer, report = answer2, report2
                report["downgraded"] = not report["ok"]
                if not report["ok"]:
                    answer = verify.downgrade(hits)
            except Exception as exc:
                # 模型不可用（网络/超时/鉴权）→ 降级到离线抽取，不中断服务
                llm_error = f"{type(exc).__name__}: {exc}"
                answer = generator.extractive_answer(question, hits, stage)
                report = verify.check(answer, hits, extra_titles=missing)
                report["downgraded"] = False
        else:
            answer = generator.extractive_answer(question, hits, stage)
            report = verify.check(answer, hits, extra_titles=missing)
            report["downgraded"] = False

        if notice:
            answer = notice + answer
        return self._pack(
            question, stage, hits, answer, report, start, False,
            usage=usage, llm_error=llm_error, verify_retried=verify_retried,
        )

    def _pack(self, question, stage, hits, answer, report, start, abstained,
              usage=None, llm_error=None, verify_retried=False):
        return {
            "question": question,
            "stage": stage,
            "mode": self.mode,
            "abstained": abstained,
            "answer": answer,
            "verify": report,
            "downgraded": bool(report.get("downgraded")) if report else False,
            "verify_retried": verify_retried,
            "usage": usage,
            "llm_error": llm_error,
            "latency_ms": int((time.time() - start) * 1000),
            "hits": [
                {
                    "title": h["poem"]["title"],
                    "author": h["poem"]["author"],
                    "dynasty": h["poem"]["dynasty"],
                    "stage": h["poem"]["stage"],
                    "grade": h["poem"]["grade"],
                    "content": h["poem"]["content"],
                    "exam_points": h["poem"].get("exam_points", []),
                    "score": h["score"],
                    "coverage": h["coverage"],
                }
                for h in hits
            ],
        }
