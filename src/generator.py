"""生成层：有 API Key 走大模型，没有就走离线抽取模式（保证零配置可跑）。

大模型调用做了三件事：
- 超时 30s、失败重试 1 次；4xx 配置类错误（Key/模型名不对）不重试；
- 解析 usage（prompt/completion tokens），按 LLM_PRICE_IN / LLM_PRICE_OUT
  （元/百万 tokens，可选）估算单次费用；
- 任何失败都抛 LLMError，由 pipeline 捕获后降级到离线抽取，不中断服务。
"""
import json
import os
import time
import urllib.error
import urllib.request

from .prompt import build_messages


class LLMError(RuntimeError):
    """大模型调用失败（网络、超时、鉴权、返回格式异常等）。"""


def llm_available():
    return all(
        os.environ.get(k) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
    )


def _prices():
    """返回 (输入单价, 输出单价)，单位：元 / 百万 tokens；未配置则为 0。"""
    try:
        return (
            float(os.environ.get("LLM_PRICE_IN") or 0),
            float(os.environ.get("LLM_PRICE_OUT") or 0),
        )
    except ValueError:
        return 0.0, 0.0


def _parse_usage(raw):
    raw = raw or {}
    pt = int(raw.get("prompt_tokens") or 0)
    ct = int(raw.get("completion_tokens") or 0)
    pi, po = _prices()
    cost = round((pt * pi + ct * po) / 1_000_000, 6) if (pi or po) else None
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": pt + ct,
        "cost_cny": cost,
    }


def _post(url, payload, api_key, timeout):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def merge_usage(a, b):
    """合并两次调用的 usage（校验失败重试时用），字段与 _parse_usage 一致。"""
    if not a:
        return b
    if not b:
        return a
    out = {
        k: int((a.get(k) or 0) + (b.get(k) or 0))
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    ca, cb = a.get("cost_cny"), b.get("cost_cny")
    out["cost_cny"] = (
        round((ca or 0.0) + (cb or 0.0), 6) if (ca is not None or cb is not None) else None
    )
    return out


def call_llm(question, hits, stage="初中", timeout=30, retries=1, temperature=0.2,
             note=None):
    """OpenAI 兼容接口（DeepSeek / 豆包 / 千问 / 本地 vLLM / Ollama 均可）。

    note：校验失败重试时附带的修正要求（如“必须出现《诗题》并标注 [资料n]”）。
    返回 (answer, usage)；失败抛出 LLMError。
    """
    system, user = build_messages(question, hits, stage, note=note)
    payload = {
        "model": os.environ["LLM_MODEL"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": 1800,  # 高中 350 字讲解 + 四段格式；800/1200 都曾截断导致校验降级
    }
    url = os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
    api_key = os.environ["LLM_API_KEY"]

    last_exc = None
    for attempt in range(retries + 1):
        try:
            data = _post(url, payload, api_key, timeout)
            content = (data["choices"][0]["message"].get("content") or "").strip()
            if not content:
                raise LLMError("模型返回空内容")
            return content, _parse_usage(data.get("usage"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            # 400/401/402/403/404 属配置/计费/参数错误，重试无意义；429/5xx 允许重试
            if exc.code in (400, 401, 402, 403, 404):
                break
        except Exception as exc:  # URLError / TimeoutError / JSON 解析失败 等
            last_exc = exc
        if attempt < retries:
            time.sleep(1.0)
    raise LLMError(f"大模型调用失败：{last_exc}")


def extractive_answer(question, hits, stage="初中"):
    """离线模式：不做生成，直接把命中的知识库字段按四段格式组装。

    这样即使没配大模型，也能验证“检索命中得对不对、资料全不全”，
    评测里的 Recall@3 与提示词质量都能先跑通。
    """
    if not hits:
        return ""
    p = hits[0]["poem"]
    head = (
        "【离线抽取模式】未配置大模型 API，以下内容由知识库命中结果直接组装，"
        "不含模型生成。\n\n"
    )
    lines = [
        head + f"① 结论：命中《{p['title']}》（{p['dynasty']}·{p['author']}，"
        f"{p['stage']}{p['grade']}），下面给出它的原文、考点与易错点。",
        f"② 原文依据：{p['content']}",
        f"③ 讲解：{p.get('translation', '')} "
        f"{p.get('appreciation', '')} 考点：{'；'.join(p.get('exam_points', []))}",
        f"④ 易错提醒：{'；'.join(p.get('misconceptions', []))}",
    ]
    if hits[1:]:
        others = "、".join(f"《{h['poem']['title']}》" for h in hits[1:3])
        lines.append(f"（相关篇目，可用于对比讲解：{others}）")
    return "\n".join(lines)
