"""检索层：BM25（必备）+ 向量（可选），RRF 融合。"""
from . import text
from .bm25 import BM25
from .vector import VectorIndex


def rrf(rank_lists, k=60):
    """Reciprocal Rank Fusion：只看名次不看分数，无需调权重。"""
    fused = {}
    for ranks in rank_lists:
        for pos, idx in enumerate(ranks):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + pos + 1)
    return sorted(fused.items(), key=lambda kv: -kv[1])


def _coverage(query_tokens, doc_tokens):
    q = {t for t in query_tokens if len(t) >= 1}
    if not q:
        return 0.0
    hit = sum(1 for t in q if t in doc_tokens)
    return hit / len(q)


class Retriever:
    def __init__(self, poems, use_vector=True, verbose=True):
        self.poems = poems
        self.docs = [p["retrieve_text"] for p in poems]
        self.doc_tokens = [text.tokenize(d) for d in self.docs]
        self.doc_token_sets = [set(t) for t in self.doc_tokens]
        # 主字段（题名+作者+原文）token：闸门用它确认查询确实命中了诗歌本体，
        # 避免“北京”只命中注释里的地名解释就把订机票类域外问句放进来。
        self.primary_token_sets = [
            set(text.tokenize(p["title"] + " " + p["author"] + " " + p["content"]))
            for p in poems
        ]
        self.bm25 = BM25(self.doc_tokens)
        self.vec = VectorIndex.build(self.docs) if use_vector else None
        self.mode = "hybrid(bm25+vector)" if self.vec else "bm25"
        if verbose:
            print(f"[retriever] 语料 {len(poems)} 首，模式 {self.mode}，"
                  f"分词 {'jieba' if text.HAS_JIEBA else 'char-bigram'}")

    def search(self, query, k=5, candidate=10):
        q_tokens = text.tokenize(query)
        # 查询侧丢弃单字 token：单字（如“写”“去”“绝”）散落在几乎所有文档里，
        # 极容易把域外问题拉出伪命中；仅当查询只剩单字时才保留。
        multi = [t for t in q_tokens if len(t) > 1]
        if multi:
            q_tokens = multi
        if not q_tokens:
            return []
        sparse_scores = self.bm25.scores(q_tokens)
        # 只保留 BM25 > 0 的文档：零分文档不编入名次，否则会作为噪声进入 top-k，
        # 污染大模型上下文、放大 verify 的合法引用集合。
        order_sparse = [
            i for i in sorted(range(len(sparse_scores)), key=lambda i: -sparse_scores[i])
            if sparse_scores[i] > 0
        ][:candidate]
        rank_lists = []
        if order_sparse:
            rank_lists.append(order_sparse)

        dense_sims = {}
        if self.vec:
            order_dense, sims = self.vec.search(query, k=max(candidate, k))
            dense_sims = {idx: sim for idx, sim in zip(order_dense, sims)}
            if order_dense:
                rank_lists.append(order_dense)
        if not rank_lists:
            return []

        fused = rrf(rank_lists, k=60)[:k]
        hits = []
        for idx, score in fused:
            poem = self.poems[idx]
            hits.append(
                {
                    "index": idx,
                    "score": round(score, 5),
                    "bm25": round(sparse_scores[idx], 3),
                    "dense": round(dense_sims.get(idx, 0.0), 4),
                    "coverage": round(_coverage(q_tokens, self.doc_token_sets[idx]), 3),
                    "primary": round(_coverage(q_tokens, self.primary_token_sets[idx]), 3),
                    "poem": poem,
                }
            )
        return hits
