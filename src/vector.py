"""向量索引（可选增强）。

- 装了 sentence-transformers 才启用，否则自动跳过，检索退化为 BM25 单路；
- 语料只有百来条，直接用 numpy 矩阵乘法，不需要 faiss；
  语料上千条后再换 faiss.IndexFlatIP 即可，接口不变。
"""
import os

import numpy as np

MODEL_NAME = os.environ.get("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
# bge v1.5 系列：查询侧必须加这段指令前缀，文档侧不加
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
DIM_HINT = 512

_MODEL_CACHE = {}


def _load_model():
    """优先从本地缓存加载（避免每次启动都要联网校验/镜像抖动），未缓存再下载。"""
    if MODEL_NAME in _MODEL_CACHE:
        return _MODEL_CACHE[MODEL_NAME]
    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(MODEL_NAME, local_files_only=True)
    except Exception:
        model = SentenceTransformer(MODEL_NAME)
    _MODEL_CACHE[MODEL_NAME] = model
    return model


class VectorIndex:
    def __init__(self, matrix, model):
        self.matrix = matrix
        self.model = model

    @classmethod
    def build(cls, docs):
        try:
            model = _load_model()
            matrix = model.encode(
                docs, normalize_embeddings=True, batch_size=16, show_progress_bar=False
            ).astype("float32")
        except ImportError:
            return None
        except Exception as exc:  # 模型下载失败等，降级而不是崩
            print(f"[vector] 跳过向量检索：{exc}")
            return None
        return cls(matrix, model)

    def search(self, query, k=10):
        qv = self.model.encode(
            [QUERY_PREFIX + query], normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")[0]
        sims = self.matrix @ qv
        order = np.argsort(-sims)[:k]
        return order.tolist(), sims[order].tolist()
