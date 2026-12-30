"""Documents are searched by passage, over their whole text."""
import re
from unittest.mock import AsyncMock

import pytest

from manager.collections import index_collection
from manager.passages import (
    CONTEXT_CHARS, MAX_CHARS, Passage, embedding_input, split_passages,
)
from manager.embeddings import EmbeddingsClient
from manager.vectordb import CANDIDATES, MigrationError, PER_DOCUMENT, SCHEMA_VERSION, VectorDB
from tests.fake_embeddings import route_to_embed_text
from tests.test_schema_migration import _schema, user_version

DIM = 768


def unit(i):
    v = [0.0] * DIM
    v[i] = 1.0
    return v


def topic_embeddings(*words):
    """Fake embedding: one axis per word present, so meaning is testable."""
    async def embed(text):
        v = [0.0] * DIM
        v[-1] = 0.1
        for i, w in enumerate(words):
            if w in text.lower():
                v[i] = 1.0
        return v
    client = AsyncMock()
    client.embed_text = AsyncMock(side_effect=embed)
    return route_to_embed_text(client)


@pytest.fixture
def db(tmp_path):
    d = VectorDB(str(tmp_path / "idx.db"))
    d.init_schema()
    yield d
    d.close()


async def index(src, db, embeddings, **kw):
    return await index_collection(
        collection_id="vault", source_dir=str(src),
        doc_type=kw.pop("doc_type", "markdown"), db=db, embeddings=embeddings, **kw,
    )


def counts(db):
    """Rows per search structure; they must always match."""
    return {t: db._conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("passages", "doc_vectors", "passages_fts")}


# --- splitting ---------------------------------------------------------------

MESSY = "\n".join([
    "Intro before any heading.", "", "# Title", "", "## Empty parent", "### Child",
    "Body text. " * 30, "", "```bash", "# not a heading", "", "frida -U -f app", "```", "",
    "## Long", "", "word " * 900, "", "x" * 5000, "", "short tail", "",
    "\n\n".join(f"Paragraph {i}. " + "filler " * 40 for i in range(12)),
    "", "## Leaf heading", "", "~~~", "unclosed fence", "", "still inside",
])


def test_no_text_is_lost_and_every_passage_fits():
    passages = split_passages(MESSY)
    text = "".join(p.text for p in passages)
    headings = " ".join(p.heading for p in passages)
    for word in set(re.findall(r"[^\s#]+", MESSY)):
        assert word in text or word in headings, word[:60]
    assert all(0 < len(p.text) <= MAX_CHARS for p in passages)
    assert all(len(embedding_input("T" * 999, p)) <= MAX_CHARS + CONTEXT_CHARS + 2
               for p in passages)


def test_line_ranges_point_at_the_passage():
    lines = MESSY.split("\n")
    for p in split_passages(MESSY, first_line=1):
        source = "\n".join(lines[p.start_line - 1:p.end_line])
        assert p.text.split("\n")[0][:80] in source
        assert p.text.split("\n")[-1][-80:] in source


def test_code_is_kept_whole_with_its_heading_path():
    [p] = [p for p in split_passages(MESSY) if "frida -U" in p.text]
    assert "```bash\n# not a heading\n\nfrida -U -f app\n```" in p.text
    assert p.heading == "Title > Empty parent > Child"


# --- searching ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_fact_near_the_end_of_a_long_document_is_found(tmp_path, db):
    src = tmp_path / "v"
    src.mkdir()
    filler = "\n\n".join(f"## Part {i}\n\nGeneral remarks number {i}." for i in range(60))
    (src / "long.md").write_text(
        f"---\ntitle: Guide\n---\n# Guide\n\nAn overview.\n\n{filler}\n\n"
        "## Keystore\n\nHook the keystore before the cipher starts.\n")
    for i in range(5):
        (src / f"other{i}.md").write_text(f"# Other {i}\n\nAn overview.\n")
    emb = topic_embeddings("keystore")
    await index(src, db, emb)

    top = db.search("vault", await emb.embed_query("keystore"), limit=1)[0]

    assert top["id"] == "long" and "before the cipher" in top["passage"]
    assert top["heading"] == "Guide > Keystore"
    file_lines = (src / "long.md").read_text().split("\n")
    assert file_lines[top["lines"][0] - 1].startswith("Hook the keystore")


@pytest.mark.parametrize("query", [
    "CVE-2024-31337", "what is CVE-2024-31337 about", 'say "CVE-2024-31337" AND (NOT x*',
])
@pytest.mark.asyncio
async def test_an_exact_identifier_is_found_when_meaning_does_not_help(tmp_path, db, query):
    src = tmp_path / "v"
    src.mkdir()
    for i in range(300):
        (src / f"n{i}.md").write_text(f"# N{i}\n\nAdvisory CVE-2024-{i}.\n")
    (src / "zz.md").write_text("# ZZ\n\nAdvisory CVE-2024-31337.\n")
    emb = topic_embeddings()
    await index(src, db, emb)

    hits = db.search("vault", unit(0), limit=3, query_text=query)
    assert hits[0]["id"] == "zz"


@pytest.mark.parametrize("query", ["", "???", '"', "* AND", "NEAR("])
def test_odd_queries_do_not_raise(db, query):
    db.upsert_collection("vault", "/v", "markdown")
    assert db.search("vault", unit(0), query_text=query) == []


def test_word_search_stays_inside_the_collection(db):
    for c in ("vault", "other"):
        db.upsert_collection(c, f"/{c}", "markdown")
    db.upsert_document("secret", "other", "S", {}, "s", "c", "/other/s.md", "h",
                       passages=[(Passage("frida gadget"), unit(1))])
    assert db.search("vault", unit(1), query_text="frida gadget") == []


def test_a_busy_collection_does_not_crowd_out_word_matches(db):
    for c in ("vault", "other"):
        db.upsert_collection(c, f"/{c}", "markdown")
    db.upsert_document("big", "other", "B", {}, "s", "c", "/other/b.md", "h", passages=[
        (Passage("frida"), unit(1)) for _ in range(CANDIDATES + 5)])
    for i in range(CANDIDATES + 5):      # closer in meaning, so only words find "hit"
        db.upsert_document(f"n{i}", "vault", "N", {}, "s", "c", f"/v/{i}.md", "h",
                           passages=[(Passage(f"note {i}"), unit(0))])
    db.upsert_document("hit", "vault", "H", {}, "s", "c", "/v/hit.md", "h",
                       passages=[(Passage("a longer note that mentions frida once"), unit(2))])
    assert "hit" in [r["id"] for r in db.search("vault", unit(0), limit=5, query_text="frida")]


@pytest.mark.asyncio
async def test_the_model_is_told_which_side_of_the_search_a_text_is_on(monkeypatch):
    client = EmbeddingsClient("http://unused")
    sent = []

    async def post(url, json, timeout):
        sent.append(json["input"])
        raise ConnectionError

    monkeypatch.setattr(client._client, "post", post)
    for call in (client.embed_documents(["a", "b"]), client.embed_query("q")):
        with pytest.raises(ConnectionError):
            await call
    await client.close()
    assert sent == [["search_document: a", "search_document: b"], "search_query: q"]


def test_one_document_cannot_fill_the_results(db):
    db.upsert_collection("vault", "/v", "markdown")
    db.upsert_document("big", "vault", "Big", {}, "s", "c", "/v/big.md", "h",
                       passages=[(Passage(f"frida {i}"), unit(0)) for i in range(50)])
    db.upsert_document("small", "vault", "Small", {}, "s", "c", "/v/small.md", "h",
                       passages=[(Passage("other"), unit(1))])
    ids = [r["id"] for r in db.search("vault", unit(0), limit=5, query_text="frida")]
    assert ids == ["big"] * PER_DOCUMENT + ["small"]


def test_a_repeated_passage_is_returned_once(db):
    db.upsert_collection("vault", "/v", "markdown")
    for d in ("a", "b"):
        db.upsert_document(d, "vault", d, {}, "s", "c", f"/v/{d}.md", "h",
                           passages=[(Passage("frida"), unit(0)), (Passage("frida"), unit(0))])
    assert len(db.search("vault", unit(0), query_text="frida")) == 1


# --- keeping the three structures together ------------------------------------

@pytest.mark.asyncio
async def test_update_and_delete_leave_nothing_behind(tmp_path, db):
    src = tmp_path / "v"
    src.mkdir()
    note = src / "n.md"
    note.write_text("\n\n".join(f"## H{i}\n\noldword {i}" for i in range(9)))
    emb = topic_embeddings()
    await index(src, db, emb)
    assert set(counts(db).values()) == {9}

    note.write_text("## Only\n\nnewword")
    await index(src, db, emb)
    assert set(counts(db).values()) == {1}
    assert "oldword" not in str(db.search("vault", unit(0), query_text="oldword"))

    note.unlink()
    await index(src, db, emb)
    assert set(counts(db).values()) == {0}


@pytest.mark.asyncio
async def test_a_failure_part_way_keeps_the_old_passages(tmp_path, db):
    src = tmp_path / "v"
    src.mkdir()
    note = src / "n.md"
    note.write_text("## A\n\noldword")
    emb = topic_embeddings()
    await index(src, db, emb)

    note.write_text("\n\n".join(f"## H{i}\n\nnewword {i}" for i in range(20)))
    good = emb.embed_documents.side_effect
    calls = 0

    async def fails_second(texts):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("embeddings server went away")
        return await good(texts)

    emb.embed_documents.side_effect = fails_second
    assert (await index(src, db, emb))["errors"] == 1
    assert db.search("vault", unit(0), query_text="oldword")[0]["passage"] == "oldword"

    # Same promise when it is the database write that fails: a bad last vector.
    with pytest.raises(Exception):
        db.upsert_document("n", "vault", "n", {}, "s", "c", str(note), "h2", passages=[
            (Passage("newword"), unit(0)), (Passage("newword"), [0.0] * 4)])
    assert db.search("vault", unit(0), query_text="oldword")[0]["passage"] == "oldword"
    assert set(counts(db).values()) == {1}


# --- what belongs to a collection ----------------------------------------------

@pytest.mark.asyncio
async def test_excluded_folders_are_never_indexed_by_either_path(tmp_path, db):
    src = tmp_path / "v"
    for d in ("articles", "articles-old", "_channels"):
        (src / d).mkdir(parents=True)
        (src / d / "x.md").write_text(f"# X\n\nfrom {d}")
    emb = topic_embeddings()
    include = ["articles", "notes"]
    await index(src, db, emb)                                       # everything
    assert counts(db)["passages"] == 3

    stats = await index(src, db, emb, include=include)              # full scan
    assert stats["removed"] == 2
    stats = await index(src, db, emb, include=include,              # by path
                        paths=[str(src / "_channels/x.md"), str(src / "articles-old/x.md"),
                               str(src / "articles/x.md")])
    assert (stats["new"], stats["unchanged"]) == (0, 1)
    assert db.get_document("vault", "_channels/x") is None


@pytest.mark.parametrize("include", [[], ["../elsewhere"], "articles", [""]])
@pytest.mark.asyncio
async def test_a_bad_include_deletes_nothing(tmp_path, db, include):
    src = tmp_path / "v"
    src.mkdir()
    (src / "a.md").write_text("# A\n\ntext")
    await index(src, db, topic_embeddings())
    with pytest.raises(ValueError):
        await index(src, db, topic_embeddings(), include=include)
    assert counts(db)["passages"] == 1


def test_include_reaches_the_reindex_endpoint(db):
    """POST /reindex builds its indexer from list_collections."""
    db.upsert_collection("vault", "/v", "markdown", ["articles"])
    db.upsert_collection("skills", "/s", "skill")
    assert {c["id"]: c["include"] for c in db.list_collections()} == {
        "vault": ["articles"], "skills": None}


@pytest.mark.asyncio
async def test_skills_are_still_searched_by_their_description(tmp_path, db):
    src = tmp_path / "s"
    src.mkdir()
    (src / "SKILL.md").write_text("---\ndescription: Recon helper\n---\n# R\n\nLong body\n")
    emb = topic_embeddings()
    await index(src, db, emb, doc_type="skill")
    emb.embed_text.assert_awaited_once_with("Recon helper")
    emb.embed_documents.assert_not_awaited()


# --- migration from v1 -----------------------------------------------------------

def downgrade_to_v1(path):
    db = VectorDB(str(path))
    db._conn.executescript("""
        DROP TABLE passages; DROP TABLE passages_fts;
        ALTER TABLE collections DROP COLUMN include;
        PRAGMA user_version = 1;
    """)
    db.close()


@pytest.fixture
def v1(tmp_path):
    path = tmp_path / "v1.db"
    db = VectorDB(str(path))
    db.init_schema()
    db.upsert_collection("vault", "/v", "markdown")
    db.upsert_collection("skills", "/s", "skill")
    db.upsert_document("a", "vault", "A", {}, "about frida", "c", "/v/a.md", "ha", unit(0))
    db.upsert_document("b", "skills", "B", {}, "sb", "c", "/s/b.md", "hb", unit(1))
    db.close()
    downgrade_to_v1(path)
    return path


def test_v1_stays_searchable_and_only_the_vault_is_reindexed(v1, tmp_path):
    db = VectorDB(str(v1))
    db.init_schema()
    try:
        assert db.search("vault", unit(0), query_text="frida")[0]["id"] == "a"
        assert db.search("skills", unit(1))[0]["score"] == pytest.approx(1.0)
        assert db.get_hash("vault", "/v/a.md") == ""
        assert db.get_hash("skills", "/s/b.md") == "hb"
    finally:
        db.close()
    assert user_version(v1) == SCHEMA_VERSION
    assert user_version(f"{v1}.pre-v2.bak") == 1
    fresh = VectorDB(str(tmp_path / "fresh.db"))
    fresh.init_schema()
    fresh.close()
    assert _schema(v1) == _schema(tmp_path / "fresh.db")


def test_a_failed_v2_migration_changes_nothing(v1):
    db = VectorDB(str(v1))
    db._conn.execute("DELETE FROM doc_vectors WHERE collection = 'vault'")
    db._conn.commit()
    before = _schema(v1)
    with pytest.raises(MigrationError):
        db.init_schema()
    assert not db._conn.in_transaction
    db.close()
    assert user_version(v1) == 1 and _schema(v1) == before
