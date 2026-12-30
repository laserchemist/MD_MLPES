"""Convert the Slides deck (deck.json, deck.css, slides/*.html) into files for the React viewer.

Usage:
    python3 tools/sync_slides.py [path/to/deck/project]      # default: deck/project

Writes
    src/slides.json   slide markup, titles, sections and speaker notes
    src/deck.css      the deck's stylesheet, scoped to `.slide-html` so it cannot restyle the viewer

What changes on the way:
  * speaker notes (<aside>) are split out of the markup;
  * each live canvas (<x-embed>) becomes a sandboxed <iframe>, and the slide also gets a `still`
    version that shows public/figures/<slide id>-<n>.jpg instead (thumbnails and printing;
    made by tools/capture_stills.mjs);
  * table columns take the alignment of their header cell;
  * each <x-connector> (an arrow in canvas coordinates) becomes an inline <svg> polyline with its head;
  * WEB_EDITS are applied: small text corrections for the public copy.
"""
import html as htmllib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent

# slide id -> [(text in the deck, text on the web)]; a missing match is an error
WEB_EDITS = {
    'cover': [('[Presenter name] · [Group / institution] · [Date]',
               'Jonathan M. Smith · Temple University · December 2026')],
}

EMBED = re.compile(r'<x-embed style="([^"]*)">(.*?)</x-embed>', re.S)


def strip_tags(s):
    """Plain text of an HTML fragment, with entities decoded."""
    s = re.sub(r'<br\s*/?>', ' ', s)
    return re.sub(r'\s+', ' ', htmllib.unescape(re.sub(r'<[^>]+>', '', s))).strip()


def scope_css(css, scope='.slide-html'):
    """Prefix every selector with `scope`; `:root` and `body` rules apply to the scope itself.

    Handles the flat rules and @keyframes that decks use; other at-rules raise ValueError.
    """
    css = re.sub(r'/\*.*?\*/', '', css, flags=re.S)
    out, i = [], 0
    while True:
        j = css.find('{', i)
        if j < 0:
            break
        head, depth, k = css[i:j].strip(), 1, j + 1
        while depth and k < len(css):
            depth += {'{': 1, '}': -1}.get(css[k], 0)
            k += 1
        if depth:
            raise ValueError(f'unbalanced braces after {head!r}')
        block = css[j:k]
        if head.startswith('@keyframes'):
            out.append(head + block)
        elif head.startswith('@'):
            raise ValueError(f'unsupported at-rule {head!r}')
        else:
            sels = [scope if s.strip() in (':root', 'body') else f'{scope} {s.strip()}'
                    for s in head.split(',')]
            out.append(', '.join(sels) + ' ' + block)
        i = k
    return '\n'.join(out) + '\n'


def align_columns(html):
    """Copy a header cell's text-align to the cells below it, as Slides does.

    Cells with their own text-align keep it. Tables with colspan are left alone.
    """
    def fix_table(m):
        table = m.group(0)
        if 'colspan' in table:
            return table
        rows = re.split(r'(?=<tr\b)', table)
        aligns = [re.search(r'text-align:\s*(\w+)', th) for th in re.findall(r'<th\b[^>]*>', table)]
        for r in range(1, len(rows)):
            col = iter(aligns)

            def fix_cell(c):
                a, tag = next(col, None), c.group(0)
                if not a or 'text-align' in tag:
                    return tag
                rule = f'text-align:{a.group(1)}'
                if 'style="' in tag:
                    return tag.replace('style="', f'style="{rule};', 1)
                return tag[:-1] + f' style="{rule}">'
            rows[r] = re.sub(r'<td\b[^>]*>', fix_cell, rows[r])
        return ''.join(rows)
    return re.sub(r'<table\b.*?</table>', fix_table, html, flags=re.S)


def convert_embeds(html, sid):
    """Return (live, still) markup; `still` is '' when the slide has no live canvas."""
    if not EMBED.search(html):
        return html, ''
    count = iter(range(1, 100))

    def live(m):
        return (f'<iframe title="Animation" sandbox="allow-scripts" style="{m.group(1)}" '
                f'srcdoc="{htmllib.escape(m.group(2), quote=True)}"></iframe>')

    def still(m):
        return f'<img alt="Still from the animation" src="figures/{sid}-{next(count)}.jpg" style="{m.group(1)}">'

    return EMBED.sub(live, html), EMBED.sub(still, html)


CONNECTOR = re.compile(r'<x-connector\b([^>]*)></x-connector>')


def convert_connectors(html):
    """Draw each <x-connector x1 y1 x2 y2 [route] [turn] [head]> as an <svg> over the slide (canvas px).

    route: straight (default), hv (across then down), vh, elbow (across, down, across; `turn="h P"` puts the bend P %
    of the way along). The colour is the connector's CSS `color`, the width its `border-width`."""
    def svg(m):
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', m.group(1)))
        x1, y1, x2, y2 = (float(a[k]) for k in ('x1', 'y1', 'x2', 'y2'))
        style = a.get('style', '')
        col = re.search(r'(?:^|;)\s*color:\s*([^;]+)', style)
        wid = re.search(r'border-width:\s*([\d.]+)px', style)
        col, w = (col.group(1).strip() if col else 'currentColor'), (float(wid.group(1)) if wid else 2.0)
        route = a.get('route', 'straight')
        if route == 'hv':
            pts = [(x1, y1), (x2, y1), (x2, y2)]
        elif route == 'vh':
            pts = [(x1, y1), (x1, y2), (x2, y2)]
        elif route == 'elbow':
            f = float(a['turn'].split()[1]) / 100 if 'turn' in a else 0.5
            xm = x1 + (x2 - x1) * f
            pts = [(x1, y1), (xm, y1), (xm, y2), (x2, y2)]
        else:
            pts = [(x1, y1), (x2, y2)]
        head = ''
        if a.get('head', 'end') in ('end', 'both'):
            (ax, ay), (bx, by) = pts[-2], pts[-1]
            L = max(((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5, 1e-9)
            ux, uy = (bx - ax) / L, (by - ay) / L
            h = 4 * w + 6
            cx, cy = bx - ux * h, by - uy * h
            pts[-1] = (cx, cy)
            head = (f'<polygon points="{bx:.1f},{by:.1f} {cx - uy * h * 0.6:.1f},{cy + ux * h * 0.6:.1f} '
                    f'{cx + uy * h * 0.6:.1f},{cy - ux * h * 0.6:.1f}" fill="{col}"/>')
        line = ' '.join(f'{x:.1f},{y:.1f}' for x, y in pts)
        return (f'<svg aria-hidden="true" style="position:absolute;left:0;top:0;overflow:visible" width="1920" '
                f'height="1080" viewBox="0 0 1920 1080"><polyline points="{line}" fill="none" stroke="{col}" '
                f'stroke-width="{w:g}" stroke-linejoin="round"/>{head}</svg>')
    return CONNECTOR.sub(svg, html)


def convert_slide(sid, html):
    """Turn one deck slide into the viewer's fields: title, html, still, notes."""
    for old, new in WEB_EDITS.get(sid, []):
        if old not in html:
            raise ValueError(f'{sid}: text to replace not found: {old!r}; update WEB_EDITS')
        html = html.replace(old, new)
    notes = ''
    m = re.search(r'<aside>(.*?)</aside>', html, re.S)
    if m:
        notes = strip_tags(m.group(1))
        html = html[:m.start()] + html[m.end():]
    if '/_blob/' in html:
        raise ValueError(f'{sid}: uploaded image; save it in public/figures and map it here')
    html = re.sub(r'<a href="#slide-(\d+)"', r'<a data-internal href="#/\1"', html)
    html = html.replace('<a href=', '<a target="_blank" rel="noopener" href=')
    html = align_columns(html)
    html = convert_connectors(html)
    t = re.search(r'<h[12][^>]*>(.*?)</h[12]>', html, re.S)
    live, still = convert_embeds(html.strip(), sid)
    slide = {'id': sid, 'title': strip_tags(t.group(1)) if t else sid, 'html': live, 'notes': notes}
    if still:
        slide['still'] = still
    return slide


def convert_deck(project):
    """Read a deck export folder and return the viewer's deck dictionary."""
    project = Path(project)
    deck = json.loads((project / 'deck.json').read_text(encoding='utf-8'))
    starts = {v['start']: v['description'] for v in deck.get('sections', {}).values()}
    slides, section = [], ''
    for sid in deck['order']:
        section = starts.get(sid, section)
        html = (project / 'slides' / f'{sid}.html').read_text(encoding='utf-8')
        slides.append({**convert_slide(sid, html), 'section': section})
    return {'title': deck.get('title', ''), 'slides': slides}


def main(project):
    deck = convert_deck(project)
    css = scope_css((Path(project) / 'deck.css').read_text(encoding='utf-8'))
    (HERE / 'src' / 'deck.css').write_text(
        '/* GENERATED by tools/sync_slides.py from deck/project/deck.css */\n' + css, encoding='utf-8')
    (HERE / 'src' / 'slides.json').write_text(
        json.dumps(deck, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f"wrote {len(deck['slides'])} slides")


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / 'deck' / 'project')
