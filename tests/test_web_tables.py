"""Tests for the token-friendly web (MHTML / single-file HTML) passes.

:func:`doc2md.prepare_web_html` drops page chrome, UI-only text, duplicate tab
panels and same-site link URLs; :func:`doc2md.flatten_web_tables` renders data
tables straight to Markdown (section rows -> headings, two-column label/value
tables -> bullet lists, the rest -> pipe tables) so pandoc never falls back to
raw ``<table>`` HTML. Fixtures are synthetic report-shaped pages (example.com
hosts, made-up certificates) — no real scan data.
"""

import email.message
import pathlib
import re
import shutil
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import doc2md  # noqa: E402

pytest.importorskip("bs4")


def flatten(html):
    out, blocks, stats = doc2md.flatten_web_tables(html)
    return list(blocks.values()), stats


# --------------------------------------------------------------------------- #
# Table flattening
# --------------------------------------------------------------------------- #

KV_TABLE = """<table>
<thead><tr><th colspan="2">Server Key and Certificate #1
  <a href="/dl?id=1" title="Download"></a></th></tr></thead>
<tbody>
<tr><td>Subject</td><td title="CN=www.example.com, O=Example Org, C=US">www.example.com<br>
  Fingerprint SHA256: abc123<br>Pin SHA256: pin456=</td></tr>
<tr><td>Valid until</td><td>Fri, 19 Mar 2027 (expires in 3 months)</td></tr>
<tr><td>Trusted</td><td><strong>Yes</strong> <strong><br>Store A Store B</strong></td></tr>
<tr><td>Revocation status</td><td>Good <strong></strong> <strong></strong></td></tr>
<tr><td colspan="2">#2</td></tr>
<tr><td title="Application-Layer Protocol Negotiation">ALPN</td><td>Yes h2</td></tr>
</tbody></table>"""


def test_kv_table_becomes_heading_and_bullets():
    (md,), stats = flatten(KV_TABLE)
    assert stats["tables_flattened"] == 1
    assert md.startswith("### Server Key and Certificate #1")
    assert "- **Subject:** www.example.com (CN=www.example.com, O=Example Org, C=US)" in md
    # multi-line value -> sub-bullets, not <br>
    assert "  - Fingerprint SHA256: abc123\n  - Pin SHA256: pin456=" in md
    assert "- **Valid until:** Fri, 19 Mar 2027 (expires in 3 months)" in md
    assert "- **Trusted:** **Yes**\n  - **Store A Store B**" in md
    assert "- **Revocation status:** Good\n" in md  # empty <strong>s dropped
    assert "#### #2" in md  # in-table section row -> sub-heading
    # an informative title on the label cell is inlined
    assert "- **ALPN (Application-Layer Protocol Negotiation):** Yes h2" in md
    assert "<" not in md.replace("<br>", "")


SUITES_TABLE = """<table>
<thead><tr><th colspan="3">Cipher Suites</th></tr></thead>
<tbody><tr><td colspan="3"># TLS 1.3 (suites in server-preferred order)</td></tr></tbody>
<tbody>
<tr><td>TLS_AES_256_GCM_SHA384 (<code>0x1302</code>) &nbsp; ECDH x25519 (eq. 3072 bits RSA) &nbsp; FS</td><td>256</td><td></td></tr>
<tr><td>TLS_CHACHA20_POLY1305_SHA256 (<code>0x1303</code>) &nbsp; ECDH x25519 (eq. 3072 bits RSA) FS | x</td><td>256<sup>P</sup></td><td></td></tr>
</tbody>
<tbody><tr><td colspan="2">(P) This server prefers ChaCha20 suites with clients that lack AES-NI (e.g., phones)</td><td></td></tr></tbody>
</table>"""


def test_wide_table_becomes_pipe_table_without_empty_columns():
    (md,), _ = flatten(SUITES_TABLE)
    assert md.startswith("### Cipher Suites")
    assert "#### # TLS 1.3 (suites in server-preferred order)" in md
    # the all-empty third column is dropped; code -> backticks; sup -> (P);
    # a literal pipe in a cell is escaped
    assert "|  |  |\n|---|---|" in md
    assert "| TLS_AES_256_GCM_SHA384 (`0x1302`) ECDH x25519 (eq. 3072 bits RSA) FS | 256 |" in md
    assert "| TLS_CHACHA20_POLY1305_SHA256 (`0x1303`) ECDH x25519 (eq. 3072 bits RSA) FS \\| x | 256(P) |" in md
    # a long full-width note stays a paragraph, not a heading
    assert "\n(P) This server prefers" in md
    assert "#### (P)" not in md


def test_two_column_table_with_long_first_column_is_a_pipe_table_not_a_list():
    (md,), _ = flatten(SUITES_TABLE)
    assert "- **" not in md


def test_header_row_of_th_cells_becomes_pipe_header():
    html = """<table><tr><th>Code</th><th>Meaning</th></tr>
    <tr><td>e</td><td>socket error</td></tr><tr><td>t</td><td>timeout</td></tr></table>"""
    (md,), _ = flatten(html)
    assert md == "| Code | Meaning |\n|---|---|\n| e | socket error |\n| t | timeout |"


def test_rowspan_counter_spanning_whole_table_is_hoisted_once():
    rows = "".join("<tr><td>H%d</td><td>v%d</td></tr>" % (i, i) for i in range(4))
    html = """<table><thead><tr><th colspan="3">1 https://example.com/ (200 OK)</th></tr></thead>
    <tbody><tr><td rowspan="5"><strong>1</strong></td></tr>%s</tbody></table>""" % rows
    (md,), _ = flatten(html)
    assert md.startswith("### 1 https://example.com/ (200 OK)")
    assert "- **H0:** v0\n- **H1:** v1\n- **H2:** v2\n- **H3:** v3" in md
    assert "**1**" not in md  # counter already in the title -> not repeated


def test_short_rowspan_value_repeats_into_each_row():
    html = """<table><tr><th>Group</th><th>Item</th><th>Qty</th></tr>
    <tr><td rowspan="2">Fruit</td><td>apple</td><td>1</td></tr>
    <tr><td>pear</td><td>2</td></tr>
    <tr><td>Veg</td><td>leek</td><td>3</td></tr></table>"""
    (md,), _ = flatten(html)
    assert "| Fruit | apple | 1 |\n| Fruit | pear | 2 |\n| Veg | leek | 3 |" in md


def test_nested_tables_are_left_for_pandoc():
    html = "<table><tr><td><table><tr><td>a</td><td>b</td></tr></table></td></tr></table>"
    blocks, stats = flatten(html)
    assert blocks == [] and stats["tables_left_html"] == 1


def test_restore_web_blocks_swaps_placeholders_with_indent():
    blocks = {"DOC2MDWEBBLOCK0000X": "- **a:** 1\n- **b:** 2"}
    md = "intro\n\n  DOC2MDWEBBLOCK0000X\n\nend"
    assert doc2md.restore_web_blocks(md, blocks) == "intro\n\n  - **a:** 1\n  - **b:** 2\n\nend"
    # a table that was the content of an ordered-list item
    md = "1.  first\n2.  DOC2MDWEBBLOCK0000X\n"
    assert doc2md.restore_web_blocks(md, blocks) == "1.  first\n2.  - **a:** 1\n    - **b:** 2\n"


# --------------------------------------------------------------------------- #
# Page preparation
# --------------------------------------------------------------------------- #

PAGE = """<html><body>
<div id="header"><div id="logo"><a href="https://www.example.com/"><img src="https://example.com/logo.png"></a></div>
  <div id="navigation"><a href="/">Home</a> <a href="/projects/">Projects</a></div></div>
<div id="breadcrumbs">You are here: Home &gt; Reports</div>
<div id="main">
  <div class="title">Report: host.example.net</div>
  <div class="row">Score <a href="https://www.example.com/client?id=7">Client 7</a>
    (<a href="https://docs.example.org/guide">more info</a>)
    <a href="#top">top</a> <a href="https://www.example.com/dl?x=1"></a></div>
  <p class="expand"><span>Click here to expand</span></p>
  <button>Print</button>
</div>
<div id="copyright">Copyright 2026 Example Org</div>
</body></html>"""


def test_prepare_drops_chrome_ui_and_site_link_urls():
    html, stats = doc2md.prepare_web_html(PAGE, site_host="www.example.com")
    for gone in ("Projects", "You are here", "Copyright", "Click here to expand", "Print", "logo.png"):
        assert gone not in html
    assert "Report: host.example.net" in html
    assert "Client 7" in html and "client?id=7" not in html  # text kept, URL dropped
    assert 'href="https://docs.example.org/guide"' in html  # other site: kept
    assert 'href="#top"' not in html and "dl?x=1" not in html
    assert stats["chrome_regions_removed"] == 3  # header (incl. nav), breadcrumbs, copyright
    assert stats["site_links_unwrapped"] == 3
    # inline-only layout divs become paragraphs so sections don't run together
    assert re.search(r"<p[^>]*>Report: host.example.net</p>", html)


def test_word_conditional_comment_debris_does_not_leak_css():
    html = (
        "<html><head>[if gte mso 9]><xml><o:Zoom>90</o:Zoom></xml><![endif]"
        "<style>table { border: solid 1px; } /* print */</style></head>"
        "<body><p>Real text</p></body></html>"
    )
    out, _ = doc2md.prepare_web_html(html)
    assert "border" not in out and "endif" not in out and "[if" not in out
    assert "<p>Real text</p>" in out


def test_shadow_dom_templates_are_kept():
    html = '<p>Intro</p><template shadowmode="open"><table><tr><td>Chrome</td><td>Yes</td></tr></table></template>'
    out, _ = doc2md.prepare_web_html(html)
    assert "Chrome" in out


def test_chrome_heuristic_is_skipped_when_it_would_remove_most_of_the_page():
    body = " ".join("word%d" % i for i in range(200))
    html = '<div id="header"><p>%s</p></div><p>tail</p>' % body
    out, stats = doc2md.prepare_web_html(html)
    assert "word199" in out and stats["chrome_heuristic_skipped"] == 1


def test_keep_site_links_flag():
    html, stats = doc2md.prepare_web_html(PAGE, site_host="www.example.com", keep_site_links=True)
    assert 'href="https://www.example.com/client?id=7"' in html
    assert stats["site_links_unwrapped"] == 0


@pytest.mark.parametrize(
    "href,site,expected",
    [
        ("https://example.com/a", "www.example.com", True),  # www. ignored
        ("https://WWW.EXAMPLE.COM:443/a", "example.com", True),
        ("https://blog.example.com/a", "www.example.com", False),
        ("https://other.org/a", "www.example.com", False),
        ("/relative/path", None, True),
        ("#frag", None, True),
        ("javascript:void(0)", None, True),
        ("mailto:a@example.com", "example.com", False),
        ("https://other.org/a", None, False),
    ],
)
def test_is_site_link(href, site, expected):
    assert doc2md._is_site_link(href, site) is expected


TABS = """<table><thead><tr><td colspan="3"><div class="tab">
  <button id="StoreA1">Store A</button><button id="StoreB1" title="Store B 2.0">Store B</button>
</div></td></tr></thead>
<tbody id="StoreA1content"><tr><td colspan="3">Path #1: Trusted <a href="/dl?store=1"></a></td></tr>
  <tr><td>1</td><td>Sent by server</td><td>leaf</td></tr></tbody>
<tbody id="StoreB1content"><tr><td colspan="3">Path #1: Trusted <a href="/dl?store=2"></a></td></tr>
  <tr><td>1</td><td>Sent by server</td><td>leaf</td></tr></tbody>
</table>"""


def test_identical_tab_panels_collapse_to_one_labelled_copy():
    html, stats = doc2md.prepare_web_html(TABS)
    assert stats["tab_panels_deduped"] == 1
    assert html.count("Sent by server") == 1
    assert "<button" not in html
    (md,), _ = flatten(html)
    assert md.startswith("### Store A, Store B (Store B 2.0)")
    assert "#### Path #1: Trusted" in md


def test_differing_tab_panels_are_each_labelled():
    html, stats = doc2md.prepare_web_html(TABS.replace("leaf</td></tr></tbody>\n</table>", "other</td></tr></tbody>\n</table>"))
    assert "tab_panels_deduped" not in stats
    (md,), _ = flatten(html)
    assert "### Store A" in md and "Store B (Store B 2.0)" in md
    assert "leaf" in md and "other" in md


SSLLABS = """<div class="reportTitle">SSL Report: host.example.net</div>
<div id="appleTestDiv"><div class="errorBox">Your browser is exposed to MITM attacks.</div></div>
<div class="chartScale"><div class="chartScaleLabel">0</div><div class="chartScaleLabel">100</div></div>
<div class="chartBody">
 <div class="chartRow"><div class="chartLabel">Certificate</div><div class="chartBar_g category_width_300">&nbsp;</div></div>
 <div class="chartRow"><div class="chartLabel">Key Exchange</div><div class="chartBar_g category_width_270">&nbsp;</div></div>
</div>"""


def test_ssllabs_score_bars_become_numbers_and_viewer_warning_dropped():
    html, stats = doc2md.prepare_web_html(SSLLABS)
    assert "Certificate: 100" in html and "Key Exchange: 90" in html
    assert "MITM" not in html
    assert stats["scores_annotated"] == 2


def test_base_url_helpers(tmp_path):
    msg = email.message.EmailMessage()
    msg["Snapshot-Content-Location"] = "https://www.example.com/report?d=x"
    msg.set_content("<html></html>", subtype="html")
    p = tmp_path / "page.mhtml"
    p.write_bytes(msg.as_bytes())
    assert doc2md.mhtml_base_url(p) == "https://www.example.com/report?d=x"
    assert doc2md.html_base_url('<link rel="canonical" href="https://example.org/a">') == "https://example.org/a"
    assert doc2md.html_base_url("<!-- saved from url=(0023)https://example.net/x -->") == "https://example.net/x"
    assert doc2md.html_base_url("<p>none</p>") is None


# --------------------------------------------------------------------------- #
# Related fixes
# --------------------------------------------------------------------------- #

def test_resolve_img_src_matches_absolute_url_basename_and_skips_empty_keys():
    keys = {"": "empty", "logo.png": "figs/logo.png"}
    assert doc2md._resolve_img_src("https://cdn.example.com/images/logo.png", keys) == "figs/logo.png"
    assert doc2md._resolve_img_src("https://cdn.example.com/other.png", keys) is None
    # Confluence-style hashed keys still match by prefix
    assert doc2md._resolve_img_src("abc123def.png", {"abc123": "x"}) == "x"


def test_analytics_comments_dropped_other_comments_unwrapped():
    html = (
        "<body><!-- Google Tag Manager --><!-- SHA 256 'sha256-AbC+/0='-->"
        "<!-- End Google Tag Manager --><!-- <p>Hidden section text</p> --></body>"
    )
    out = doc2md._unwrap_html_comments(html)
    assert "Tag Manager" not in out and "sha256" not in out
    assert "<p>Hidden section text</p>" in out


# --------------------------------------------------------------------------- #
# End to end (needs pandoc)
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")
def test_convert_word_mhtml_end_to_end(tmp_path):
    body = PAGE.replace("</div>\n<div id=\"copyright\">", KV_TABLE + SUITES_TABLE + "</div>\n<div id=\"copyright\">")
    msg = email.message.EmailMessage()
    msg["Snapshot-Content-Location"] = "https://www.example.com/report"
    msg.set_content(body, subtype="html")
    src = tmp_path / "Report.mhtml"
    src.write_bytes(msg.as_bytes())
    dest = tmp_path / "out" / "report.md"
    wc = doc2md.convert_word(src, dest, "mhtml", have_pandoc=True)
    md = wc.markdown
    assert "### Server Key and Certificate #1" in md
    assert "| TLS_AES_256_GCM_SHA384 (`0x1302`) ECDH x25519 (eq. 3072 bits RSA) FS | 256 |" in md
    assert not re.search(r"<(?!br>)[a-z/]", md), md  # no raw HTML beyond <br>
    assert "DOC2MDWEBBLOCK" not in md
    assert wc.cleaning["tables_flattened"] == 2
    # --no-clean keeps the raw pandoc conversion (tables stay HTML)
    raw = doc2md.convert_word(src, tmp_path / "raw" / "report.md", "mhtml", have_pandoc=True, clean=False)
    assert "<table>" in raw.markdown
