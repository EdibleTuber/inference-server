# manager/collections.py
"""
Collection indexing pipeline.

Scans configured directories for markdown files, splits them into passages,
generates embeddings, and stores documents in the vector database.
"""
import asyncio
import hashlib
import json
import logging
import os
import re
from pathlib import Path

import yaml

from manager.embeddings import EmbeddingsClient
from manager.passages import Passage, embedding_input, split_passages
from manager.vectordb import VectorDB

logger = logging.getLogger(__name__)

# Passages sent to the embedding server per request, so that a long document
# is several short requests rather than one that times out.
EMBED_BATCH = 8


def parse_frontmatter(content: str) -> tuple[dict, str]:
    """Parse YAML frontmatter from markdown content.

    Returns (metadata_dict, body_without_frontmatter).
    """
    if not content.startswith("---"):
        return {}, content

    parts = content.split("---", 2)
    if len(parts) < 3:
        return {}, content

    try:
        meta = yaml.safe_load(parts[1]) or {}
    except yaml.YAMLError:
        return {}, content

    return meta, parts[2]


def extract_summary(frontmatter: dict, body: str, doc_type: str) -> str:
    """Extract a summary string based on document type.

    For skills: uses frontmatter description.
    For workflows: uses first ## Purpose section or first paragraph.
    For markdown/telos: uses first paragraph after any heading.
    """
    if doc_type == "skill" and "description" in frontmatter:
        return frontmatter["description"]

    if doc_type == "skill" and "purpose" in frontmatter:
        return frontmatter["purpose"]

    # Look for a ## Purpose section
    purpose_match = re.search(
        r"^## Purpose\s*\n+(.+?)(?=\n##|\n\n\n|\Z)",
        body,
        re.MULTILINE | re.DOTALL,
    )
    if purpose_match:
        text = purpose_match.group(1).strip()
        words = text.split()
        return " ".join(words[:200])

    # Fall back to first paragraph after any heading
    para_match = re.search(
        r"^#[^\n]*\n+([^\n#].+?)(?=\n\n|\n#|\Z)",
        body,
        re.MULTILINE | re.DOTALL,
    )
    if para_match:
        text = para_match.group(1).strip()
        words = text.split()
        return " ".join(words[:200])

    # Last resort: first 200 words
    words = body.split()
    return " ".join(words[:200])


def derive_tags(file_path: str, source_dir: str, frontmatter: dict) -> list[str]:
    """Derive tags from directory path and frontmatter.

    Path segments become lowercase tags. Frontmatter 'tags' field is merged.
    USE WHEN patterns in description are parsed for trigger keywords.
    """
    tags = set()

    # Tags from path segments (between source_dir and filename)
    rel = Path(file_path).relative_to(source_dir)
    for part in rel.parent.parts:
        tags.add(part.lower())

    # Tags from frontmatter: a string counts as a one-item list;
    # non-string items in a list are skipped. Never raises.
    raw_tags = frontmatter.get("tags")
    if isinstance(raw_tags, str):
        raw_tags = [raw_tags]
    if isinstance(raw_tags, list):
        for tag in raw_tags:
            if isinstance(tag, str):
                tags.add(tag.lower())

    # Parse USE WHEN pattern from description
    desc = frontmatter.get("description", "")
    use_when_match = re.search(r"USE WHEN\s+(.+?)(?:\.|$)", desc, re.IGNORECASE)
    if use_when_match:
        triggers = [t.strip().lower() for t in use_when_match.group(1).split(",")]
        tags.update(triggers)

    # Remove empty strings
    tags.discard("")

    return sorted(tags)


def make_doc_id(file_path: str, source_dir: str) -> str:
    """Generate document ID from file path relative to source directory."""
    rel = Path(file_path).relative_to(source_dir)
    return str(rel.with_suffix(""))


def included_dirs(source: Path, include: list[str] | None) -> list[Path]:
    """The directories a collection covers: include paths, or all of source.

    Raises ValueError for an include that is empty or leaves source. Indexing
    nothing would delete the whole collection, so a bad list must not run.
    """
    if include is None:
        return [source]
    if (
        not isinstance(include, list)
        or not include
        or not all(isinstance(i, str) and i for i in include)
    ):
        raise ValueError("'include' must be a non-empty list of paths")
    dirs = [(source / i).resolve() for i in include]
    for given, full in zip(include, dirs):
        if not full.is_relative_to(source):
            raise ValueError(f"'include' path is outside the collection: {given}")
    return dirs


def scan_collection(source_dir: str, include: list[str] | None = None) -> list[dict]:
    """Scan a directory for .md files. Returns list of {file_path, file_hash}."""
    results = []
    source = Path(source_dir).resolve()
    if not source.exists():
        logger.warning("Collection source_dir does not exist: %s", source_dir)
        return results

    # A set, because include paths may overlap.
    for md_file in sorted({f for d in included_dirs(source, include) for f in d.rglob("*.md")}):
        content = md_file.read_bytes()
        file_hash = hashlib.sha256(content).hexdigest()
        results.append({
            "file_path": str(md_file.resolve()),
            "file_hash": file_hash,
        })

    return results


def get_children(db: VectorDB, collection: str, skill_doc_id: str) -> list[dict]:
    """Get child workflow documents for a SKILL.md document.

    A child is any document in the same collection whose ID shares the
    skill's parent path prefix (e.g., Security/Recon/SKILL ->
    Security/Recon/Workflows/*).
    """
    return db.children(collection, skill_doc_id)


def _is_gone(path: str) -> bool:
    """True only if the file is known not to exist, not if it cannot be read."""
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return False


async def _embed_passages(
    title: str, content: str, body: str, summary: str, embeddings: EmbeddingsClient,
) -> list[tuple[Passage, list[float]]]:
    """Split a document into passages and embed each with its context."""
    first_line = content[: len(content) - len(body)].count("\n") + 1
    # A document with no text is still findable by its title.
    passages = split_passages(body, first_line) or [Passage(summary)]
    vectors: list[list[float]] = []
    for i in range(0, len(passages), EMBED_BATCH):
        batch = passages[i:i + EMBED_BATCH]
        vectors += await embeddings.embed_documents(
            [embedding_input(title, p) for p in batch]
        )
    return list(zip(passages, vectors, strict=True))


async def index_collection(
    collection_id: str,
    source_dir: str,
    doc_type: str,
    db: VectorDB,
    embeddings: EmbeddingsClient,
    paths: list[str] | None = None,
    include: list[str] | None = None,
) -> dict:
    """Index a collection. When `include` is given, only files under those
    directories belong to the collection, in either mode below.

    With `paths`, only those absolute file paths under source_dir are indexed,
    and every document whose file no longer exists is removed: a caller that
    moved a file may name only its new path. Without, all files are scanned and
    every document not found is removed.

    Returns stats dict {new, updated, removed, unchanged, errors}.
    A document that fails to index is counted in `errors`, left out of the
    database (so the next run retries it), and never aborts the collection.
    """
    stats = {"new": 0, "updated": 0, "removed": 0, "unchanged": 0, "errors": 0}

    # Checked before anything is written or deleted.
    covered = included_dirs(Path(source_dir).resolve(), include)

    db.upsert_collection(collection_id, source_dir, doc_type, include)

    if paths is None:
        files = scan_collection(source_dir, include)
    else:
        # Scoped mode: only process paths under source_dir that exist on disk.
        source = Path(source_dir).resolve()
        files = []
        for p in paths:
            full = Path(p).resolve()
            if not full.is_file():
                continue
            try:
                full.relative_to(source)
            except ValueError:
                continue  # path outside source_dir
            if not any(full.is_relative_to(d) for d in covered):
                continue
            content = full.read_bytes()
            files.append({
                "file_path": str(full),
                "file_hash": hashlib.sha256(content).hexdigest(),
            })

    seen_paths = set()

    processed = 0
    for file_info in files:
        file_path = file_info["file_path"]
        file_hash = file_info["file_hash"]
        seen_paths.add(file_path)

        # Yield to the event loop every 50 files, whether or not the file
        # changed, so a long unchanged pass cannot block the loop.
        processed += 1
        if processed % 50 == 0:
            await asyncio.sleep(0)

        existing_hash = db.get_hash(collection_id, file_path)
        if existing_hash == file_hash:
            stats["unchanged"] += 1
            continue

        is_new = existing_hash is None

        try:
            content = Path(file_path).read_text(encoding="utf-8")
            frontmatter, body = parse_frontmatter(content)

            doc_id = make_doc_id(file_path, source_dir)
            name = frontmatter.get("name", Path(file_path).stem)
            summary = extract_summary(frontmatter, body, doc_type)
            tags = derive_tags(file_path, source_dir, frontmatter)
            metadata = {"tags": tags}

            if "category" not in metadata and doc_type == "skill":
                parts = Path(file_path).relative_to(source_dir).parts
                if parts:
                    metadata["category"] = parts[0]

            # A skill is chosen by its description, so that is all it is
            # searched by. Anything else is searched by its full text.
            if doc_type == "skill":
                embedding, passages = await embeddings.embed_text(summary), None
            else:
                title = str(frontmatter.get("title") or name)
                embedding, passages = None, await _embed_passages(
                    title, content, body, summary, embeddings,
                )

            db.upsert_document(
                doc_id=doc_id,
                collection=collection_id,
                name=name,
                metadata=metadata,
                summary=summary,
                content=content,
                file_path=file_path,
                file_hash=file_hash,
                embedding=embedding,
                passages=passages,
            )

            if is_new:
                stats["new"] += 1
            else:
                stats["updated"] += 1
        except Exception:
            # One bad document must not abort the collection: the path is
            # already in seen_paths (no stale-deletion) and its hash is not
            # stored, so the next run retries it.
            logger.exception(
                "Failed to index document %s in collection '%s'; skipping",
                file_path, collection_id,
            )
            stats["errors"] += 1

    if not Path(source_dir).is_dir():
        # Perhaps an unmounted disk, so not a reason to empty the index.
        logger.warning("Nothing removed from '%s': %s is missing", collection_id, source_dir)
    elif paths is None:
        stats["removed"] = db.delete_stale(collection_id, seen_paths)
    else:
        stats["removed"] = db.delete_stale(
            collection_id,
            {p for p in db.file_paths(collection_id) if not _is_gone(p)},
        )

    return stats


def load_collections_config(config_path: str) -> list[dict]:
    """Load collection definitions from JSON config file.

    Returns list of {id, source_dir, doc_type} dicts. An entry may also have
    `include`: the only directories under source_dir to index.
    Returns empty list if file doesn't exist.
    """
    path = Path(config_path)
    if not path.exists():
        logger.warning("Collections config not found: %s", config_path)
        return []

    with open(path) as f:
        return json.load(f)
