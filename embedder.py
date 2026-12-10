"""Sentence-embedding feature extractor that plugs into a scikit-learn Pipeline.

    Pipeline([("emb", EmbeddingVectorizer()), ("clf", LogisticRegression())])

Why it matters: TF-IDF only matches exact words ("online" != "internet"), while a
sentence-embedding model maps sentences with similar MEANING to nearby vectors, so
it handles paraphrases much better. Needs:  pip install sentence-transformers
(first run downloads the ~90 MB model, then works offline).
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_MODELS = {}   # model_name -> loaded SentenceTransformer (shared, never pickled)
_CACHE = {}    # (model_name, text) -> vector  (speeds up cross-validation a lot)


class EmbeddingVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, model_name=DEFAULT_MODEL, batch_size=64):
        self.model_name = model_name
        self.batch_size = batch_size

    def _model(self):
        if self.model_name not in _MODELS:
            from sentence_transformers import SentenceTransformer
            _MODELS[self.model_name] = SentenceTransformer(self.model_name)
        return _MODELS[self.model_name]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = list(X)
        missing = [t for t in dict.fromkeys(texts) if (self.model_name, t) not in _CACHE]
        if missing:
            vecs = self._model().encode(missing, batch_size=self.batch_size,
                                        normalize_embeddings=True, show_progress_bar=False)
            for t, v in zip(missing, vecs):
                _CACHE[(self.model_name, t)] = np.asarray(v, dtype=np.float32)
        return np.vstack([_CACHE[(self.model_name, t)] for t in texts])


def embeddings_available():
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False
