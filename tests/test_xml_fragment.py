"""Multi-root XML fragments (several top-level elements) convert under --yaml/--rag
instead of silently falling back to verbatim Markdown; truly malformed XML still
falls back, but loudly (validation fails)."""
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import doc2md  # noqa: E402

FRAGMENT = """<?xml version="1.0"?>
<!-- first block -->
<rule name="a"><set>1</set></rule>
<!-- second block -->
<rule name="b"><set>2</set></rule>
"""


def test_single_root_unchanged():
    xml = "<root><a>1</a></root>"
    assert doc2md._xml_as_document(xml) == xml


def test_fragment_yaml_round_trips():
    out = doc2md.xml_to_yaml(FRAGMENT)
    obj = yaml.safe_load(out)
    assert doc2md._XML_FRAGMENT_TAG not in out
    assert [r["@name"] for r in obj["rule"]] == ["a", "b"]
    assert obj["rule"][1]["_comment"] == "second block"
    assert doc2md.yaml_fidelity_check(out, FRAGMENT) == (True, None)


def test_fragment_rag_paths_are_top_level():
    out = doc2md.xml_to_rag(FRAGMENT)
    assert doc2md._XML_FRAGMENT_TAG not in out
    assert "rule(name=a) > set = 1" in out
    assert "rule(name=b) > set = 2" in out
    assert doc2md.rag_fidelity_check(out, FRAGMENT) == (True, None)


def test_malformed_still_raises():
    from xml.parsers import expat

    with pytest.raises(expat.ExpatError):
        doc2md._xml_as_document("<a><b></a>")


@pytest.mark.parametrize("mode", ["yaml", "rag"])
def test_malformed_fallback_is_loud(tmp_path, mode, capsys):
    src = tmp_path / "bad.xml"
    src.write_text("<a><b></a>")
    notes = []
    _, used, dest = doc2md.convert_xml(src, tmp_path / "bad.md", mode=mode, notes=notes)
    assert used == "verbatim" and dest.suffix == ".md"
    assert notes and "malformed" in notes[0]
    assert "[warn]" in capsys.readouterr().err
