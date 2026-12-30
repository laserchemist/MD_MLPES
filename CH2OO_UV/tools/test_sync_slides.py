"""Tests for sync_slides.py. Run: python3 -m pytest CH2OO_UV/tools"""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_slides as sync  # noqa: E402

DECK = sync.HERE / 'deck' / 'project'


def test_scope_css_prefixes_rules_but_not_keyframes():
    css = ':root{--a:1}h1,h2{margin:0}/* c */@keyframes rise{from{opacity:0}to{opacity:1}}.in{animation:rise 1s}'
    out = sync.scope_css(css)
    assert '.slide-html {--a:1}' in out
    assert '.slide-html h1, .slide-html h2 {margin:0}' in out
    assert '@keyframes rise{from{opacity:0}to{opacity:1}}' in out
    assert '.slide-html .in {animation:rise 1s}' in out


def test_scope_css_rejects_unknown_at_rules():
    with pytest.raises(ValueError):
        sync.scope_css('@media print{p{color:red}}')


def test_align_columns_follows_header():
    t = ('<table><tr><th>A</th><th style="width:9%;text-align:right">B</th></tr>'
         '<tr><td>1</td><td style="color:red">2</td></tr><tr><td>3</td><td>4</td></tr></table>')
    out = sync.align_columns(t)
    assert '<td>1</td><td style="text-align:right;color:red">2</td>' in out
    assert '<td>3</td><td style="text-align:right">4</td>' in out


def test_embed_becomes_sandboxed_iframe_and_still():
    live, still = sync.convert_embeds('<x-embed style="left:1px"><p class="a">x</p></x-embed>', 'demo')
    assert 'sandbox="allow-scripts"' in live
    assert 'srcdoc="&lt;p class=&quot;a&quot;&gt;x&lt;/p&gt;"' in live
    assert 'src="figures/demo-1.jpg"' in still


def test_missing_web_edit_is_an_error():
    with pytest.raises(ValueError):
        sync.convert_slide('cover', '<section><h1>New cover</h1></section>')


def test_deck_converts_and_committed_files_are_current():
    deck = sync.convert_deck(DECK)
    assert [s['id'] for s in deck['slides']] == json.loads((DECK / 'deck.json').read_text())['order']
    for s in deck['slides']:
        assert s['title'] and s['section'] and s['notes']
        assert not re.search(r'\[Presenter|x-embed|_blob|<aside', s['html'])
        for fig in re.findall(r'src="(figures/[^"]+)"', s['html'] + s.get('still', '')):
            assert (sync.HERE / 'public' / fig).exists()
            assert (sync.HERE / 'slides' / fig).exists()
    assert deck == json.loads((sync.HERE / 'src' / 'slides.json').read_text())


def test_connector_becomes_svg_with_head():
    html = ('<section id="s"><x-connector x1="600" y1="852" x2="1320" y2="620" route="elbow" turn="h 91" head="end" '
            'style="color:var(--orange);border-width:5px"></x-connector></section>')
    out = sync.convert_connectors(html)
    assert '<x-connector' not in out and 'stroke="var(--orange)"' in out and 'stroke-width="5"' in out
    pts = re.search(r'points="([^"]+)"', out).group(1).split()
    assert pts[:3] == ['600.0,852.0', '1255.2,852.0', '1255.2,620.0'] and '<polygon points="1320.0,620.0' in out
