"""Prompt 组装：学段分层 + 只依据资料 + 必须标出处。"""

STAGE_GUIDE = {
    "初中": (
        "面向初中生：先讲画面和直白的情感，术语要少，"
        "比喻和生活例子优先；讲解控制在 200 字内。"
    ),
    "高中": (
        "面向高中生：要讲手法（炼字、用典、意象、结构）、情感层次，"
        "并指出它在考卷上通常怎么问、答案怎么组织；讲解可到 350 字。"
    ),
}

# 全文篇幅上限（用于防止输出超标被截断，截断会导致篇目/证据编号丢失、校验降级）
STAGE_LIMIT = {"初中": 320, "高中": 600}

RULES = """你是一位{stage}语文助教，正在使用一个古诗词教学知识库回答学生或教师的问题。

必须遵守：
1. 只能依据【资料】作答。资料里没有的史实、版本、考据，一律不许补充。
2. 答案中提到的每一首诗都要用《诗题》标出，诗题必须来自【资料】、并完整照抄【资料】里的写法（如《水调歌头（明月几时有）》，不要简写成《水调歌头》）；答案里至少要出现一处《诗题》。
3. 每一段结论句的末尾必须标注来源编号，格式为 [资料1] 或 [资料1][资料2]；编号只能取自【资料】中出现的编号，不得自造，也不得省略。
4. 如果【资料】不足以回答，直接说“本知识库未收录该考点”，并说明可以改用哪个角度提问。
5. 学生要求代写作文、代做作业时，不提供可抄的成品，改为给思路和示范片段。
6. 面向未成年人，语言干净，不输出与学习无关的内容。

输出格式（四段，用 ①②③④ 开头，不要用 Markdown 表格，全文不超过 {limit} 字）：
① 结论：一句话直接回答，句末标注 [资料n]
② 原文依据：引用相关诗句，注明《诗题》与作者，句末标注 [资料n]
③ 讲解：{guide}，句末标注 [资料n]
④ 易错提醒：指出学生最常答错的那一点，句末标注 [资料n]"""

ABSTAIN_TEXT = (
    "本知识库未收录与该问题直接相关的篇目或考点，无法给出有依据的回答。\n"
    "你可以换一种问法：直接给出一句诗（如“大漠孤烟直”）、一个诗题，"
    "或一个具体考点（如“炼字”“用典”），我会据此检索讲解。"
)

HOMEWORK_TEXT = (
    "这个请求是让我代写作业/作文，我不提供可直接提交的成品。\n"
    "可以这样用我：\n"
    "① 你先写一段自己的赏析，我指出哪里没有落到采分点；\n"
    "② 你给出这首诗，我列出可以展开的三个角度和对应的诗句依据；\n"
    "③ 我示范一个 100 字左右的段落，你照这个结构自己写完全篇。"
)


def format_hits(hits):
    blocks = []
    for i, hit in enumerate(hits, 1):
        p = hit["poem"]
        blocks.append(
            f"[资料{i}]《{p['title']}》 {p['dynasty']}·{p['author']}"
            f"（{p['stage']}{p['grade']}）\n"
            f"原文：{p['content']}\n"
            f"注释：{p.get('notes', '')}\n"
            f"译文：{p.get('translation', '')}\n"
            f"赏析：{p.get('appreciation', '')}\n"
            f"考点：{'；'.join(p.get('exam_points', []))}\n"
            f"易错点：{'；'.join(p.get('misconceptions', []))}\n"
            f"教学建议：{'；'.join(p.get('teaching_points', []))}"
        )
    return "\n\n".join(blocks)


def build_messages(question, hits, stage="初中", note=None):
    stage = stage if stage in STAGE_GUIDE else "初中"
    system = RULES.format(
        stage=stage, guide=STAGE_GUIDE[stage], limit=STAGE_LIMIT[stage]
    )
    user = f"【资料】\n{format_hits(hits)}\n\n【问题】{question}\n\n请按四段格式作答。"
    if note:
        user += f"\n\n【重试要求】{note}"
    return system, user
