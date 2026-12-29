import os
import psycopg2
from psycopg2.extras import execute_values
from pgvector.psycopg2 import register_vector
from dotenv import load_dotenv

load_dotenv()


class PGVectorStore:
    def __init__(self, db_url: str | None = None, dim: int = 384):
        self.db_url = db_url or os.getenv("DATABASE_URL")
        if not self.db_url:
            raise ValueError("DATABASE_URL is not set in environment or .env")

        self.dim = dim
        self.conn = psycopg2.connect(self.db_url)
        self.conn.autocommit = True
        self._init_schema()
        register_vector(self.conn)

    def _init_schema(self):
        with self.conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id BIGSERIAL PRIMARY KEY,
                    doc_name TEXT NOT NULL,
                    sentence_index INT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector({self.dim}) NOT NULL,
                    UNIQUE (doc_name, sentence_index)
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
                ON document_chunks
                USING hnsw (embedding vector_cosine_ops);
            """)
            cur.execute("""
                ALTER TABLE document_chunks
                ADD COLUMN IF NOT EXISTS tsv tsvector
                GENERATED ALWAYS AS (to_tsvector('english', content)) STORED;
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
                ON document_chunks
                USING gin (tsv);
            """)

    def upsert_document(self, doc_name: str, sentences: list[str], embeddings) -> int:
        """Replaces existing chunks for doc_name and inserts new sentence embeddings."""
        rows = [
            (doc_name, idx, sent, emb.tolist())
            for idx, (sent, emb) in enumerate(zip(sentences, embeddings))
        ]
        with self.conn.cursor() as cur:
            cur.execute("DELETE FROM document_chunks WHERE doc_name = %s;", (doc_name,))
            execute_values(
                cur,
                """
                INSERT INTO document_chunks (doc_name, sentence_index, content, embedding)
                VALUES %s
                """,
                rows,
            )
        return len(rows)

    def search_best_match_with_window(self, query_embedding) -> dict | None:
        """
        Finds the closest sentence across all indexed documents using cosine similarity,
        and returns its 3-sentence window (idx-1, idx, idx+1) for Stage 2 NLI verification.
        """
        query_vec = query_embedding.tolist()
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT doc_name, sentence_index, content, 1 - (embedding <=> %s::vector) AS similarity
                FROM document_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT 1;
                """,
                (query_vec, query_vec),
            )
            best = cur.fetchone()
            if not best:
                return None

            doc_name, sent_idx, best_content, similarity = best

            cur.execute(
                """
                SELECT content
                FROM document_chunks
                WHERE doc_name = %s
                  AND sentence_index BETWEEN %s AND %s
                ORDER BY sentence_index ASC;
                """,
                (doc_name, max(0, sent_idx - 1), sent_idx + 1),
            )
            window_sentences = [row[0] for row in cur.fetchall()]

        return {
            "doc_name": doc_name,
            "sentence_index": sent_idx,
            "closest_sentence": best_content,
            "similarity": float(similarity),
            "nli_window": " ".join(window_sentences),
        }
        
    def retrieve_context(self, query_embedding, top_k: int = 8) -> list[dict]:
        """Retrieves the top-k most relevant chunks across all ingested documents for RAG generation."""
        query_vec = query_embedding.tolist()
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT doc_name, sentence_index, content, 1 - (embedding <=> %s::vector) AS similarity
                FROM document_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (query_vec, query_vec, top_k),
            )
            rows = cur.fetchall()

        return [
            {
                "doc_name": r[0],
                "sentence_index": r[1],
                "content": r[2],
                "similarity": float(r[3]),
            }
            for r in rows
        ]
        
    def _get_window(self, cur, doc_name: str, sent_idx: int, radius: int = 1) -> str:
        cur.execute(
            """
            SELECT content
            FROM document_chunks
            WHERE doc_name = %s
              AND sentence_index BETWEEN %s AND %s
            ORDER BY sentence_index ASC;
            """,
            (doc_name, max(0, sent_idx - radius), sent_idx + radius),
        )
        return " ".join(row[0] for row in cur.fetchall())

    def get_doc_titles(self) -> dict[str, str]:
        """Grabs the opening text (usually title/authors) of each ingested document."""
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT DISTINCT ON (doc_name) doc_name, LEFT(content, 200)
                FROM document_chunks
                ORDER BY doc_name, sentence_index ASC;
                """
            )
            return {row[0]: row[1] for row in cur.fetchall()}

    def retrieve_hybrid_per_document(
        self,
        query_text: str,
        query_embedding,
        per_doc_k: int = 4,
        pool_per_doc: int = 20,
    ) -> list[dict]:
        """
        Checks every ingested document using Hybrid Search (pgvector cosine + Postgres FTS)
        fused with Reciprocal Rank Fusion (k=60), returning top per_doc_k windows per document.
        """
        query_vec = query_embedding.tolist()
        doc_titles = self.get_doc_titles()

        with self.conn.cursor() as cur:
            cur.execute(
                """
                WITH params AS (
                    SELECT
                        (
                            SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery
                            FROM unnest(to_tsvector('english', %s))
                        ) AS q,
                        %s::vector AS v
                ),
                semantic AS (
                    SELECT
                        id,
                        doc_name,
                        ROW_NUMBER() OVER (
                            PARTITION BY doc_name
                            ORDER BY embedding <=> (SELECT v FROM params), id
                        ) AS sem_rnk
                    FROM document_chunks
                ),
                semantic_top AS (
                    SELECT id, doc_name, sem_rnk
                    FROM semantic
                    WHERE sem_rnk <= %s
                ),
                lexical AS (
                    SELECT
                        c.id,
                        c.doc_name,
                        ROW_NUMBER() OVER (
                            PARTITION BY c.doc_name
                            ORDER BY ts_rank(c.tsv, p.q) DESC, c.id
                        ) AS lex_rnk
                    FROM document_chunks c, params p
                    WHERE p.q IS NOT NULL AND c.tsv @@ p.q
                ),
                lexical_top AS (
                    SELECT id, doc_name, lex_rnk
                    FROM lexical
                    WHERE lex_rnk <= %s
                ),
                fused AS (
                    SELECT
                        COALESCE(s.id, l.id) AS id,
                        COALESCE(s.doc_name, l.doc_name) AS doc_name,
                        COALESCE(1.0 / (60 + s.sem_rnk), 0.0) +
                        COALESCE(1.0 / (60 + l.lex_rnk), 0.0) AS rrf_score
                    FROM semantic_top s
                    FULL OUTER JOIN lexical_top l ON s.id = l.id
                ),
                ranked_per_doc AS (
                    SELECT
                        f.id,
                        f.doc_name,
                        f.rrf_score,
                        ROW_NUMBER() OVER (
                            PARTITION BY f.doc_name
                            ORDER BY f.rrf_score DESC, f.id
                        ) AS doc_rnk
                    FROM fused f
                )
                SELECT
                    c.doc_name,
                    c.sentence_index,
                    c.content,
                    1 - (c.embedding <=> (SELECT v FROM params)) AS similarity,
                    r.rrf_score
                FROM ranked_per_doc r
                JOIN document_chunks c ON c.id = r.id
                WHERE r.doc_rnk <= %s
                ORDER BY c.doc_name, r.doc_rnk;
                """,
                (query_text, query_vec, pool_per_doc, pool_per_doc, per_doc_k),
            )
            rows = cur.fetchall()

            results = []
            for doc_name, sent_idx, content, similarity, rrf_score in rows:
                results.append(
                    {
                        "doc_name": doc_name,
                        "doc_title": doc_titles.get(doc_name, doc_name),
                        "sentence_index": sent_idx,
                        "content": content,
                        "similarity": float(similarity),
                        "rrf_score": float(rrf_score),
                        "window": self._get_window(cur, doc_name, sent_idx, radius=2),
                    }
                )
        return results

    def search_top_matches_with_windows(
        self, query_embedding, top_k: int = 8, doc_name: str | None = None
    ) -> list[dict]:
        """Top-k cosine matches (optionally scoped to a cited doc) with 3-sentence NLI windows."""
        query_vec = query_embedding.tolist()
        with self.conn.cursor() as cur:
            if doc_name:
                cur.execute(
                    """
                    SELECT doc_name, sentence_index, content, 1 - (embedding <=> %s::vector) AS similarity
                    FROM document_chunks
                    WHERE LOWER(doc_name) = LOWER(%s)
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (query_vec, doc_name, query_vec, top_k),
                )
            else:
                cur.execute(
                    """
                    SELECT doc_name, sentence_index, content, 1 - (embedding <=> %s::vector) AS similarity
                    FROM document_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s;
                    """,
                    (query_vec, query_vec, top_k),
                )
            rows = cur.fetchall()

            matches = []
            for d_name, sent_idx, content, similarity in rows:
                matches.append(
                    {
                        "doc_name": d_name,
                        "sentence_index": sent_idx,
                        "closest_sentence": content,
                        "similarity": float(similarity),
                        "nli_window": self._get_window(cur, d_name, sent_idx, radius=1),
                    }
                )
        return matches

    def close(self):
        self.conn.close()
