"""BM25 over Tantivy (the single lexical backend). Field-weighted term queries built programmatically
(no query-parser syntax errors on user text), plus an exact identifier field (raw tokenizer) that
keeps model numbers like "wd-40", "rtx3080", "B07X..." intact and boosts exact matches.

BM25 per (field, term) is summed with field weights: a BM25F-style approximation.
"""
import re
from pathlib import Path

import tantivy

TOKEN = re.compile(r"[^\W_]+")  # Tantivy's default tokenizer: split on non-alphanumeric, lowercase
IDENT = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")
FIELD_WEIGHTS = {"title": 3.0, "brand": 2.0, "color": 1.0, "bullets": 1.0, "description": 0.5}
IDENT_BOOST = 6.0


def tokens(text: str) -> list[str]:
    return list(dict.fromkeys(t for t in TOKEN.findall(text.lower()) if len(t) <= 40))


def identifiers(text: str) -> set[str]:
    """Identifier-like tokens: contain a digit and either a letter or >= 4 digits, length >= 3.
    Both the punctuated form and the squashed form are indexed ("wd-40" -> "wd-40", "wd40")."""
    out = set()
    for t in IDENT.findall(text.lower()):
        if len(t) < 3 or not any(c.isdigit() for c in t):
            continue
        if not any(c.isalpha() for c in t) and sum(c.isdigit() for c in t) < 4:
            continue
        out.add(t)
        out.add(re.sub(r"[-./]", "", t))
    return out


class Lexical:
    def __init__(self, path: Path):
        self.index = tantivy.Index.open(str(path))
        self.index.reload()
        self.searcher = self.index.searcher()
        self.schema = self.index.schema

    @staticmethod
    def build(catalog, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        sb = tantivy.SchemaBuilder()
        sb.add_unsigned_field("row", stored=True, indexed=False)
        for f in FIELD_WEIGHTS:
            sb.add_text_field(f, stored=False)
        sb.add_text_field("ident", stored=False, tokenizer_name="raw", index_option="basic")
        idx = tantivy.Index(sb.build(), path=str(path))
        w = idx.writer(heap_size=256_000_000, num_threads=4)
        for row, r in enumerate(catalog.itertuples()):
            doc = tantivy.Document()
            doc.add_unsigned("row", row)
            for f in FIELD_WEIGHTS:
                doc.add_text(f, getattr(r, f) or "")
            for t in identifiers(f"{r.title} {r.brand}"):
                doc.add_text("ident", t)
            w.add_document(doc)
        w.commit()
        w.wait_merging_threads()

    def query(self, text: str):
        Occur, Q = tantivy.Occur, tantivy.Query
        clauses = [(Occur.Should, Q.boost_query(Q.term_query(self.schema, f, t), wt))
                   for t in tokens(text) for f, wt in FIELD_WEIGHTS.items()]
        clauses += [(Occur.Should, Q.boost_query(Q.term_query(self.schema, "ident", t), IDENT_BOOST))
                    for t in identifiers(text)]
        return Q.boolean_query(clauses) if clauses else None

    def search(self, text: str, k: int) -> list[tuple[int, float]]:
        """Returns [(row, bm25_score)] best first. Rows index the catalog / vector order."""
        q = self.query(text)
        if q is None:
            return []
        hits = self.searcher.search(q, limit=k, count=False).hits
        return [(self.searcher.doc(addr)["row"][0], score) for score, addr in hits]
