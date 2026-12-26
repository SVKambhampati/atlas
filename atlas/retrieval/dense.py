"""Dense branch: query encoder (bge-small, CPU) + the custom C++ HNSW index. No FAISS here."""
import numpy as np

import atlas


class Dense:
    def __init__(self, index_path, n_rows: int):
        self.index = atlas.Index.load(str(index_path))
        if len(self.index) != n_rows:
            raise ValueError(f"index has {len(self.index)} vectors, catalog has {n_rows}")
        self._encoder = None

    @staticmethod
    def build(vectors: np.ndarray, keys: list[str], path, hnsw: dict):
        idx = atlas.Index.build("hnsw", np.ascontiguousarray(vectors, dtype=np.float32), keys, metric="cosine",
                                M=hnsw["M"], ef_construction=hnsw["ef_construction"], ef_search=hnsw["ef_search"])
        idx.save(str(path))
        return idx

    def attach_encoder(self, model, instruction: str):
        self._encoder, self._instruction = model, instruction

    def encode(self, text: str) -> np.ndarray:
        v = self._encoder.encode([self._instruction + text], normalize_embeddings=True, convert_to_numpy=True)
        return np.ascontiguousarray(v[0], dtype=np.float32)

    def search(self, qvec: np.ndarray, k: int, ef: int) -> list[tuple[int, float]]:
        ids, scores, _ = self.index.search(qvec, k=k, ef_search=ef)
        return list(zip(ids.tolist(), scores.tolist()))
