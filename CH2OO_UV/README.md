# UV photodissociation of CH₂OO on a diabatic neural-network surface

**Comparison with experiment**

Jonathan M. Smith, Temple University · December 2026

A React slide viewer (same viewer as `../Criegee_ML`). The 26 slides are 1920×1080 HTML, scaled to the browser window.
The built site is in `slides/`, served at `https://laserchemist.github.io/MD_MLPES/CH2OO_UV/slides/`.

## Viewing

| Key | Action |
|---|---|
| → / Space / PageDown | next slide |
| ← / PageUp | previous slide |
| Home / End | first / last slide |
| N | speaker notes |
| O | overview of all slides |
| F | full screen |

The **PDF** button prints one slide per page; choose "Save as PDF".

## Update the slides

Copy the deck's `deck.json`, `deck.css` and `slides/*.html` into `deck/project/`, then:

```bash
python3 tools/sync_slides.py        # writes src/slides.json and src/deck.css
node tools/capture_stills.mjs       # only if an animated slide changed (needs Playwright)
npm install                         # once
npm run build                       # writes dist/
rm -rf slides && cp -r dist slides
python3 -m pytest tools             # checks the conversion and that the built files are current
```

`WEB_EDITS` in `tools/sync_slides.py` holds the text that differs from the deck (the presenter line and one slide number).
A new slide show also needs a card in the repository's `index.html` and a cover in `docs/slideshow_covers/`.
