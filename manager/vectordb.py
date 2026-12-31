# manager/vectordb.py
"""
SQLite-vec vector database wrapper.

Manages schema, document upserts, search, and stale cleanup. A document is
stored whole and searched by passage: each passage has a vector (sqlite-vec)
and a full-text row (FTS5).
"""
import json
import logging
import math
import sqlite3
import struct
from pathlib import Path

import sqlite_vec

from manager.passages import Passage

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2

# How many passages each search method contributes before the two are merged.
CANDIDATES = 200
# Passages returned per document, so one long page cannot fill the results.
PER_DOCUMENT = 2
# Reciprocal rank fusion constant: the usual value, which stops a single
# first place from outweighing agreement between the two methods.
RRF_K = 60


class SchemaVersionError(RuntimeError):
    """Raised when the database schema version cannot be handled by this code."""


class MigrationError(RuntimeError):
    """Raised when a schema migration cannot be completed or verified."""


def _serialize_vec(vec: list[float]) -> bytes:
    """Serialize float vector to bytes for sqlite-vec."""
    return struct.pack(f"{len(vec)}f", *vec)


def _fts_query(text: str) -> str:
    """Turn free text into an FTS5 query that matches any of its words.

    Each word is quoted, so FTS5 operators in the text are plain text, and a
    word with punctuation (CVE-2024-1234, Java.perform) must match in sequence.
    """
    words = [w for w in text.split() if any(c.isalnum() for c in w)]
    return " OR ".join('"' + w.replace('"', '""') + '"' for w in words)


def _verify_migration(conn: sqlite3.Connection) -> None:
    """Verify a v0 -> v1 migration before anything legacy is dropped.

    Runs after both copies and before the legacy tables are dropped. Raises
    MigrationError unless count(documents_v1) == count(documents) and
    count(doc_vectors) == count(documents_v1). The second check means every
    legacy document got its vector: a document without one would never be
    re-embedded (its hash still matches), so it would stay unsearchable
    forever.
    """
    n_legacy = conn.execute("SELECT count(*) FROM documents").fetchone()[0]
    n_v1 = conn.execute("SELECT count(*) FROM documents_v1").fetchone()[0]
    n_vecs = conn.execute("SELECT count(*) FROM doc_vectors").fetchone()[0]
    if n_v1 != n_legacy or n_vecs != n_v1:
        raise MigrationError(
            f"v0 -> v1 migration check failed: {n_legacy} legacy documents, "
            f"{n_v1} copied to documents_v1, {n_vecs} vectors"
        )


class VectorDB:
    """SQLite-vec backed vector database for document retrieval."""

    def __init__(self, db_path: str):
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.enable_load_extension(True)
        sqlite_vec.load(self._conn)
        self._conn.enable_load_extension(False)

    def init_schema(self) -> None:
        """Create or verify the schema, dispatching on the stored version.

        A fresh database is created at SCHEMA_VERSION, and one already there
        gets its index re-asserted. A legacy v0 database (one that predates the
        version stamp) is migrated to v1 and then v2, a v1 database to v2: each
        step once, after a backup, in one transaction. An unknown newer version
        is refused outright.
        """
        has_documents = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'documents'"
        ).fetchone() is not None
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]

        if version == 0 and not has_documents:
            self._create_schema()
        elif version == 0:
            self._migrate_v0_to_v1()
            self._migrate_v1_to_v2()
        elif version == 1:
            self._migrate_v1_to_v2()
        elif version == SCHEMA_VERSION:
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_collection_file_path"
                " ON documents(collection, file_path)"
            )
            self._conn.commit()
        else:
            raise SchemaVersionError(f"unknown schema version {version}")

    def _create_schema(self) -> None:
        """Create the current schema. This DDL is the contract the
        migration copies into place (see the phase 2 plan, Task 4).

        Documents are keyed by (collection, id): the same relative path can
        exist in several collections. doc_vectors.rowid = passages.pk — the
        vec rowid space is shared across partitions, so it must be globally
        unique, which passages.pk (a rowid alias) is while documents.id is
        only unique per collection.
        """
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS collections (
                id          TEXT PRIMARY KEY,
                source_dir  TEXT NOT NULL,
                doc_type    TEXT NOT NULL,
                created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                include     TEXT
            );

            CREATE TABLE documents (
                pk          INTEGER PRIMARY KEY,
                collection  TEXT NOT NULL REFERENCES collections(id),
                id          TEXT NOT NULL,
                name        TEXT NOT NULL,
                metadata    TEXT,
                summary     TEXT NOT NULL,
                content     TEXT NOT NULL,
                file_path   TEXT NOT NULL,
                file_hash   TEXT NOT NULL,
                updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(collection, id)
            );

            CREATE VIRTUAL TABLE doc_vectors USING vec0(
                collection TEXT PARTITION KEY,
                embedding  float[768]
            );

            CREATE INDEX idx_documents_collection_file_path
                ON documents(collection, file_path);
        """)
        self._create_passage_tables()
        self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._conn.commit()

    def _create_passage_tables(self) -> None:
        """The v2 additions, shared by a fresh database and the migration."""
        self._conn.execute("""
            CREATE TABLE passages (
                pk          INTEGER PRIMARY KEY,
                doc_pk      INTEGER NOT NULL,
                collection  TEXT NOT NULL,
                heading     TEXT NOT NULL,
                start_line  INTEGER NOT NULL,
                end_line    INTEGER NOT NULL,
                text        TEXT NOT NULL
            )
        """)
        self._conn.execute("CREATE INDEX idx_passages_doc_pk ON passages(doc_pk)")
        self._conn.execute(
            "CREATE VIRTUAL TABLE passages_fts USING fts5(title, heading, text)"
        )

    def _back_up(self, bak_path: str) -> None:
        """Copy the database to bak_path, unless an earlier attempt did.

        An existing file can only come from an attempt that rolled back, so it
        already holds the state from before the migration.
        """
        if Path(bak_path).exists():
            return
        # Written under another name first: a copy cut short must not be
        # mistaken for a finished backup next time.
        partial = f"{bak_path}.partial"
        Path(partial).unlink(missing_ok=True)
        bak_conn = sqlite3.connect(partial)
        try:
            self._conn.backup(bak_conn)
        finally:
            bak_conn.close()
        Path(partial).rename(bak_path)

    def _migrate_v1_to_v2(self) -> None:
        """Add passages, after a backup, in one transaction.

        Every document starts with one passage, its summary, which is what its
        existing vector was made from. So it stays searchable until it is
        re-indexed. Clearing the hash is what makes the next full scan do that;
        skills are embedded the same way as before and keep theirs.
        """
        bak_path = f"{self._db_path}.pre-v2.bak"
        self._back_up(bak_path)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute("ALTER TABLE collections ADD COLUMN include TEXT")
            self._create_passage_tables()
            self._conn.execute("""
                INSERT INTO passages
                    (pk, doc_pk, collection, heading, start_line, end_line, text)
                SELECT pk, pk, collection, '', 0, 0, summary FROM documents
            """)
            self._conn.execute("""
                INSERT INTO passages_fts (rowid, title, heading, text)
                SELECT pk, name, '', summary FROM documents
            """)
            unmatched = self._conn.execute(
                "SELECT count(*) FROM passages"
                " WHERE pk NOT IN (SELECT rowid FROM doc_vectors)"
            ).fetchone()[0]
            if unmatched:
                raise MigrationError(
                    f"v1 -> v2 migration check failed: {unmatched} documents have no vector"
                )
            self._conn.execute("""
                UPDATE documents SET file_hash = ''
                WHERE collection IN (SELECT id FROM collections WHERE doc_type != 'skill')
            """)
            self._conn.execute("PRAGMA user_version = 2")
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        logger.info("skills.db schema migrated v1 -> v2; backup at %s", bak_path)

    def _migrate_v0_to_v1(self) -> None:
        """Migrate a legacy v0 database to schema v1, backed up first.

        The order is the invariant:
        1. Back up the legacy DB to {db_path}.pre-v1.bak. If the backup file
           already exists, leave it alone: it can only have been written by an
           earlier attempt that rolled back, so it is the legacy DB. If the
           backup raises, the error propagates and nothing is migrated.
        2. Run the migration in one transaction. An explicit BEGIN IMMEDIATE
           is required: Python's sqlite3 does not open a transaction for DDL,
           so without it every CREATE/DROP would autocommit on its own.
        3. Any exception in the transaction runs ROLLBACK and re-raises,
           leaving the legacy database untouched.

        The v1 DDL is frozen here; _migrate_v1_to_v2 takes it from there.
        """
        bak_path = f"{self._db_path}.pre-v1.bak"
        self._back_up(bak_path)

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            # New documents table (v1 DDL), then copy every legacy row,
            # letting pk be assigned.
            self._conn.execute("""
                CREATE TABLE documents_v1 (
                    pk          INTEGER PRIMARY KEY,
                    collection  TEXT NOT NULL REFERENCES collections(id),
                    id          TEXT NOT NULL,
                    name        TEXT NOT NULL,
                    metadata    TEXT,
                    summary     TEXT NOT NULL,
                    content     TEXT NOT NULL,
                    file_path   TEXT NOT NULL,
                    file_hash   TEXT NOT NULL,
                    updated_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(collection, id)
                )
            """)
            self._conn.execute("""
                INSERT INTO documents_v1
                    (collection, id, name, metadata, summary, content,
                     file_path, file_hash, updated_at)
                SELECT collection, id, name, metadata, summary, content,
                       file_path, file_hash, updated_at
                FROM documents
            """)
            # New vec table (v1 DDL), then copy the vectors keyed by pk.
            self._conn.execute("""
                CREATE VIRTUAL TABLE doc_vectors USING vec0(
                    collection TEXT PARTITION KEY,
                    embedding  float[768]
                )
            """)
            self._conn.execute("""
                INSERT INTO doc_vectors (rowid, collection, embedding)
                SELECT d.pk, d.collection, v.embedding
                FROM documents_v1 d JOIN documents_vec v ON v.id = d.id
            """)
            # Verify before anything legacy is dropped.
            _verify_migration(self._conn)
            # Drop the legacy tables (documents' index goes with it), rename,
            # and create the index.
            self._conn.execute("DROP TABLE documents_vec")
            self._conn.execute("DROP TABLE documents")
            self._conn.execute("ALTER TABLE documents_v1 RENAME TO documents")
            self._conn.execute(
                "CREATE INDEX idx_documents_collection_file_path"
                " ON documents(collection, file_path)"
            )
            # Stamp the version, then commit.
            self._conn.execute("PRAGMA user_version = 1")
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

        n_docs = self._conn.execute("SELECT count(*) FROM documents").fetchone()[0]
        n_vecs = self._conn.execute("SELECT count(*) FROM doc_vectors").fetchone()[0]
        logger.info(
            "skills.db schema migrated v0 -> v1: %d documents, %d vectors; backup at %s",
            n_docs, n_vecs, bak_path,
        )

    def upsert_collection(
        self, id: str, source_dir: str, doc_type: str, include: list[str] | None = None,
    ) -> None:
        """Insert or update a collection, rolling back on any exception."""
        try:
            self._conn.execute(
                """INSERT INTO collections (id, source_dir, doc_type, include)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET source_dir=excluded.source_dir,
                     doc_type=excluded.doc_type, include=excluded.include""",
                (id, source_dir, doc_type, None if include is None else json.dumps(include)),
            )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def upsert_document(
        self,
        doc_id: str,
        collection: str,
        name: str,
        metadata: dict,
        summary: str,
        content: str,
        file_path: str,
        file_hash: str,
        embedding: list[float] | None = None,
        passages: list[tuple[Passage, list[float]]] | None = None,
    ) -> None:
        """Insert or update a document and its passages, in one transaction.

        Give passages with their vectors, or a single embedding of the summary,
        which is then the document's only passage.

        Rolls back on any exception before re-raising: a vector insert that
        fails must not leave the document row in an open transaction, where the
        next write's commit() would store it with its hash and no vector —
        unfindable by search forever (its hash would never change, so no
        reindex would re-embed it).
        """
        meta_json = json.dumps(metadata)
        if passages is None:
            passages = [(Passage(summary), embedding)]
        try:
            pk = self._conn.execute(
                """INSERT INTO documents (collection, id, name, metadata, summary, content, file_path, file_hash, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                   ON CONFLICT(collection, id) DO UPDATE SET
                     name=excluded.name, metadata=excluded.metadata,
                     summary=excluded.summary, content=excluded.content, file_path=excluded.file_path,
                     file_hash=excluded.file_hash, updated_at=CURRENT_TIMESTAMP
                   RETURNING pk""",
                (collection, doc_id, name, meta_json, summary, content, file_path, file_hash),
            ).fetchone()[0]
            self._delete_passages(collection, pk)
            for passage, vector in passages:
                passage_pk = self._conn.execute(
                    """INSERT INTO passages
                         (doc_pk, collection, heading, start_line, end_line, text)
                       VALUES (?, ?, ?, ?, ?, ?) RETURNING pk""",
                    (pk, collection, passage.heading, passage.start_line,
                     passage.end_line, passage.text),
                ).fetchone()[0]
                self._conn.execute(
                    "INSERT INTO doc_vectors (rowid, collection, embedding) VALUES (?, ?, ?)",
                    (passage_pk, collection, _serialize_vec(vector)),
                )
                self._conn.execute(
                    "INSERT INTO passages_fts (rowid, title, heading, text) VALUES (?, ?, ?, ?)",
                    (passage_pk, name, passage.heading, passage.text),
                )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def _delete_passages(self, collection: str, doc_pk: int) -> None:
        """Delete a document's passages everywhere. The caller owns the transaction."""
        rows = self._conn.execute(
            "SELECT pk FROM passages WHERE doc_pk = ?", (doc_pk,)
        ).fetchall()
        for row in rows:
            self._conn.execute(
                "DELETE FROM doc_vectors WHERE collection = ? AND rowid = ?",
                (collection, row["pk"]),
            )
            self._conn.execute("DELETE FROM passages_fts WHERE rowid = ?", (row["pk"],))
        self._conn.execute("DELETE FROM passages WHERE doc_pk = ?", (doc_pk,))

    def search(
        self,
        collection: str,
        query_embedding: list[float],
        limit: int = 5,
        tags: list[str] | None = None,
        query_text: str | None = None,
    ) -> list[dict]:
        """Find the best passages in a collection, best first.

        With query_text, passages found by meaning and passages found by their
        words are merged by rank. `score` is always the cosine similarity, so
        with query_text the scores need not descend.
        """
        # sqlite-vec requires k= or LIMIT directly on the vec0 table — JOINs with WHERE
        # clauses confuse the query planner. The collection partition key keeps the KNN
        # inside one collection, but the tag and per-document limits still run
        # afterwards, so we keep a broad candidate set.
        k = max(limit * 20, CANDIDATES)
        by_meaning = [row["rowid"] for row in self._conn.execute(
            """SELECT rowid, distance
               FROM doc_vectors
               WHERE embedding MATCH ?
               AND k = ?
               AND collection = ?
               ORDER BY distance""",
            (_serialize_vec(query_embedding), k, collection),
        )]
        rankings = [by_meaning]
        words = _fts_query(query_text or "")
        if words:
            rankings.append([row["pk"] for row in self._conn.execute(
                """SELECT p.pk AS pk
                   FROM passages_fts JOIN passages p ON p.pk = passages_fts.rowid
                   WHERE passages_fts MATCH ? AND p.collection = ?
                   ORDER BY bm25(passages_fts), p.pk LIMIT ?""",
                (words, collection, k),
            )])
        merged: dict[int, float] = {}
        for ranking in rankings:
            for rank, pk in enumerate(ranking, 1):
                merged[pk] = merged.get(pk, 0.0) + 1.0 / (RRF_K + rank)

        results: list[dict] = []
        per_document: dict[int, int] = {}
        seen: set[str] = set()  # the same text can sit in several places
        # sorted() is stable, so ties keep the order of the vector ranking.
        for pk in sorted(merged, key=merged.__getitem__, reverse=True):
            if len(results) >= limit:
                break
            row = self._conn.execute(
                """SELECT p.doc_pk, p.heading, p.start_line, p.end_line, p.text,
                          d.id, d.name, d.collection, d.summary, d.metadata
                   FROM passages p JOIN documents d ON d.pk = p.doc_pk
                   WHERE p.pk = ? AND p.collection = ?""",
                (pk, collection),
            ).fetchone()
            if row is None or per_document.get(row["doc_pk"], 0) >= PER_DOCUMENT:
                continue
            if query_text is not None and row["text"] in seen:
                continue
            meta = json.loads(row["metadata"]) if row["metadata"] else {}
            doc_tags = meta.get("tags", [])
            if tags and not set(tags).intersection(set(doc_tags)):
                continue
            seen.add(row["text"])
            per_document[row["doc_pk"]] = per_document.get(row["doc_pk"], 0) + 1
            results.append({
                "id": row["id"],
                "name": row["name"],
                "collection": row["collection"],
                "summary": row["summary"],
                "tags": doc_tags,
                "score": self._cosine(collection, pk, query_embedding),
                "passage": row["text"],
                "heading": row["heading"],
                "lines": [row["start_line"], row["end_line"]] if row["start_line"] else None,
            })
        return results

    def _cosine(self, collection: str, pk: int, query_embedding: list[float]) -> float:
        """Cosine similarity of a stored passage to the query."""
        blob = self._conn.execute(
            "SELECT embedding FROM doc_vectors WHERE collection = ? AND rowid = ?",
            (collection, pk),
        ).fetchone()[0]
        stored = struct.unpack(f"{len(blob) // 4}f", blob)
        norm = math.hypot(*stored) * math.hypot(*query_embedding)
        if norm == 0:
            return 0.0
        return sum(a * b for a, b in zip(stored, query_embedding)) / norm

    def get_document(self, collection: str, doc_id: str) -> dict | None:
        """Get full document by collection and ID."""
        row = self._conn.execute(
            "SELECT id, name, collection, summary, content, metadata FROM documents WHERE collection = ? AND id = ?",
            (collection, doc_id),
        ).fetchone()
        if row is None:
            return None
        meta = json.loads(row["metadata"]) if row["metadata"] else {}
        return {
            "id": row["id"],
            "name": row["name"],
            "collection": row["collection"],
            "summary": row["summary"],
            "content": row["content"],
            "metadata": meta,
        }

    def texts(self, collection: str, word: str = "") -> list[tuple[str, str]]:
        """(id, content) of the documents that have `word`, ignoring ASCII case."""
        rows = self._conn.execute(
            """SELECT id, content FROM documents
               WHERE collection = ? AND instr(lower(content), lower(?)) ORDER BY id""",
            (collection, word),
        ).fetchall()
        return [(row["id"], row["content"]) for row in rows]

    def get_hash(self, collection: str, file_path: str) -> str | None:
        """Get stored hash for a file path within a collection, or None if not indexed."""
        row = self._conn.execute(
            "SELECT file_hash FROM documents WHERE collection = ? AND file_path = ?",
            (collection, file_path),
        ).fetchone()
        return row["file_hash"] if row else None

    def children(self, collection: str, skill_doc_id: str) -> list[dict]:
        """Get child workflow documents for a SKILL.md document.

        A child is any document in the same collection whose ID literally
        starts with the skill's parent path prefix (e.g., Security/Recon/SKILL
        -> Security/Recon/Workflows/*). The prefix is compared literally, not
        with LIKE, so a '_' in a directory name is not a wildcard.
        """
        parent_prefix = skill_doc_id.rsplit("/", 1)[0] + "/"
        rows = self._conn.execute(
            """SELECT id, name, summary FROM documents
               WHERE collection = ? AND substr(id, 1, ?) = ? AND id != ?""",
            (collection, len(parent_prefix), parent_prefix, skill_doc_id),
        ).fetchall()
        return [{"id": r["id"], "name": r["name"], "summary": r["summary"]} for r in rows]

    def file_paths(self, collection: str) -> list[str]:
        """The file of every document in the collection."""
        rows = self._conn.execute(
            "SELECT file_path FROM documents WHERE collection = ?", (collection,)
        ).fetchall()
        return [row["file_path"] for row in rows]

    def delete_stale(self, collection: str, keep_paths: set[str]) -> int:
        """Delete documents whose file_path is not in keep_paths. Returns count removed.

        One transaction, rolled back on any exception before re-raising.
        """
        rows = self._conn.execute(
            "SELECT pk, file_path FROM documents WHERE collection = ?",
            (collection,),
        ).fetchall()
        removed = 0
        try:
            for row in rows:
                if row["file_path"] not in keep_paths:
                    self._delete_passages(collection, row["pk"])
                    self._conn.execute("DELETE FROM documents WHERE pk = ?", (row["pk"],))
                    removed += 1
            if removed:
                self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return removed

    def delete_collection(self, collection: str) -> int:
        """Delete a collection's vector rows, document rows and its own row.

        Returns the number of documents removed. One transaction, rolled back
        on any exception before re-raising.
        """
        rows = self._conn.execute(
            "SELECT pk FROM documents WHERE collection = ?",
            (collection,),
        ).fetchall()
        try:
            for row in rows:
                self._delete_passages(collection, row["pk"])
                self._conn.execute("DELETE FROM documents WHERE pk = ?", (row["pk"],))
            self._conn.execute("DELETE FROM collections WHERE id = ?", (collection,))
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return len(rows)

    def list_collections(self) -> list[dict]:
        """List all collections with document counts."""
        rows = self._conn.execute(
            """SELECT c.id, c.source_dir, c.doc_type, c.include,
                      (SELECT COUNT(*) FROM documents d WHERE d.collection = c.id) as doc_count
               FROM collections c ORDER BY c.id"""
        ).fetchall()
        return [
            {"id": r["id"], "source_dir": r["source_dir"], "doc_type": r["doc_type"],
             "include": json.loads(r["include"]) if r["include"] else None,
             "doc_count": r["doc_count"]}
            for r in rows
        ]

    def close(self):
        """Close the database connection."""
        self._conn.close()
