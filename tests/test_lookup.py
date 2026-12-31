# tests/test_lookup.py
"""Name lookup and document outlines."""
import pytest

from manager.lookup import lookup, outline

NOTES = ("sources/release", """---
title: Thing.old is in the frontmatter
---
# Version 17.0.0

## Static APIs

Some are breaking. The following static Module methods are now gone:

- Module.ensureInitialized()
- Module.findExportByName()

## Other

`retval.replace()` is called often. Module.findExportByNameAsync is another name.
""")
REFERENCE = ("sources/reference", """# API

### Module

- `findExportByName(name)`, `getExportByName(name)`: returns the address
- `size`: size in bytes

### Socket

- `getExportByName(name)`: not the one on Module
""")
USES = ("sources/uses", """# Old page

First Module.findExportByName, then attach.

```js
# not a heading
Module.findExportByName(null, "open");
Module.findExportByName(null, "read");
```

## Next

- Tested before 17.0.0, with 17.0.01 and 117.0.0
""")
DOCS = [NOTES, REFERENCE, USES]


def places(result, group):
    return [(p["id"], p["line"]) for p in result[group]]


def test_a_name_is_sorted_into_changed_documented_used_and_mentioned():
    r = lookup("Module.findExportByName()", DOCS)
    assert places(r, "changed") == [("sources/release", 11)]
    assert places(r, "documented") == [("sources/reference", 5)]
    assert places(r, "used") == [("sources/uses", 7)]
    assert r["used"][0]["more_lines"] == [8]
    assert places(r, "mentioned") == [("sources/uses", 3)]


def test_a_change_in_a_list_is_shown_with_the_sentence_above_it():
    [place] = lookup("Module.findExportByName", DOCS)["changed"]
    assert "are now gone: - Module.findExportByName()" in place["text"]
    assert place["heading"] == "Version 17.0.0 > Static APIs"


def test_a_member_counts_only_under_its_own_class():
    r = lookup("Module.getExportByName", DOCS)
    assert places(r, "documented") == [("sources/reference", 5)]
    assert places(lookup("getExportByName", DOCS), "documented") == [
        ("sources/reference", 5), ("sources/reference", 10)]


def test_a_call_named_replace_is_not_a_change():
    r = lookup("retval.replace", DOCS)
    assert not r["changed"] and places(r, "mentioned") == [("sources/release", 15)]
    r = lookup("Child.removed", [("a", "It calls Child.removed when done.")])
    assert not r["changed"] and places(r, "mentioned") == [("a", 1)]


@pytest.mark.parametrize("name", ["findExport", "Thing.old", "0.0", "7.0.0", "17.0"])
def test_part_of_a_name_and_frontmatter_do_not_match(name):
    assert not any(lookup(name, DOCS)["counts"].values())


def test_a_version_matches_only_itself():
    r = lookup("17.0.0", DOCS)
    assert places(r, "documented") == [("sources/release", 4)]
    assert places(r, "mentioned") == [("sources/uses", 13)]


def test_other_ways_to_write_a_name():
    docs = [("a", "Call `Module#load()` first.")]
    assert places(lookup("Module.load", docs), "mentioned") == [("a", 1)]
    assert places(lookup("`module.LOAD()`", docs), "mentioned") == [("a", 1)]


def test_limit_keeps_the_real_counts():
    docs = [(f"d{i}", "see frida-compile here") for i in range(9)]
    r = lookup("frida-compile", docs, limit=2)
    assert len(r["mentioned"]) == 2 and r["counts"]["mentioned"] == 9


def test_outline_gives_whole_sections_and_skips_code():
    r = outline(USES[1])
    assert r["sections"] == [
        {"level": 1, "heading": "Old page", "lines": [1, 13]},
        {"level": 2, "heading": "Next", "lines": [11, 13]},
    ]
    assert [s["lines"] for s in outline(NOTES[1])["sections"]] == [[4, 15], [6, 12], [13, 15]]
    assert outline("no headings\n") == {"total_lines": 1, "sections": []}
    assert outline("") == {"total_lines": 1, "sections": []}


def test_endpoints(collection_client):
    c = collection_client
    doc_id = c.post("/collections/skills/search", json={"query": "recon"}).json()["results"][0]["id"]
    r = c.get(f"/collections/skills/outline/{doc_id}")
    assert r.status_code == 200 and r.json()["id"] == doc_id and "sections" in r.json()
    assert c.get("/collections/skills/outline/nope").status_code == 404

    text = c.get(f"/collections/skills/docs/{doc_id}").json()["content"]
    word = next(w for line in text.split("---")[-1].splitlines() for w in line.split() if w.isalpha())
    for name in (word, word.swapcase()):
        r = c.post("/collections/skills/lookup", json={"name": name, "limit": 50})
        assert r.status_code == 200
        assert doc_id in {
            p["id"] for g in ("changed", "documented", "used", "mentioned") for p in r.json()[g]}
    assert c.post("/collections/nope/lookup", json={"name": "x"}).status_code == 404


@pytest.mark.parametrize("body", [
    {}, [], {"name": ""}, {"name": "()"}, {"name": 5}, {"name": "x" * 201},
    {"name": "x", "limit": 0}, {"name": "x", "limit": "5"}, {"name": "x", "limit": True},
])
def test_lookup_rejects_bad_input(collection_client, body):
    assert collection_client.post("/collections/skills/lookup", json=body).status_code == 400
