"""Digitise published spectra from figure images, so computed spectra can be compared with experiment.

The routines here turn a raster figure (a PNG, or an image pulled from a journal PDF) into CSV files of numbers,
with every choice made along the way written into the CSV header. Nothing is fitted or smoothed: a curve is
the centre of its pixels in each image column, converted to data units with a linear axis calibration.

Generic pieces
  AxisCalibration   pixel <-> data mapping from two known ticks per axis
  colour masks      `dark_mask`, `red_mask`
  find_squares      filled square markers (data points) by template density, with non-maximum suppression
  trace_columns     one value per image column from a pixel mask (centre, top and bottom of the line)
  split_dotted      separate a dotted line (many small blobs) from solid lines (large connected pieces)

Figures digitised so far
  dawes2015_fig2    R. Dawes, B. Jiang, H. Guo, J. Am. Chem. Soc. 137, 50 (2015), Fig. 2: normalised UV absorption
                    of CH2OO. Ting et al. 2014 (solid), Sheps 2013 (dotted), Beames et al. 2012 (squares) and the
                    1-D MRCI-F12 wavepacket spectrum of Dawes et al. (red).

Command line
    python -m diabml.digitize dawes2015 path/to/ja510736d.pdf            # or the figure as a PNG
    python -m diabml.digitize dawes2015 fig2.png --out data/reference --overlay fig2_check.png

The overlay draws every digitised point on top of the original figure; look at it before trusting the numbers.
Journal figures are not stored in the repository: keep the PDF where you have it and rerun the command.

Units: wavelength in nm, cross section as in the figure (normalised, peak = 1). For an absolute scale use
sigma(340 nm) = 1.23e-17 cm^2 (Ting et al. 2014) with `absolute_scale` below.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

TING2014_SIGMA_340NM_CM2 = 1.23e-17     # Ting et al., PCCP 16, 10438 (2014): absolute cross section at 340 nm


# ----------------------------------------------------------------------------------------------- calibration
@dataclass
class AxisCalibration:
    """Linear map between pixel coordinates and data values: (pixel, value) at two ticks of each axis."""
    x_px: tuple[float, float]
    x_val: tuple[float, float]
    y_px: tuple[float, float]
    y_val: tuple[float, float]

    def x(self, px):
        p0, p1 = self.x_px
        v0, v1 = self.x_val
        return v0 + (np.asarray(px, float) - p0) * (v1 - v0) / (p1 - p0)

    def y(self, px):
        p0, p1 = self.y_px
        v0, v1 = self.y_val
        return v0 + (np.asarray(px, float) - p0) * (v1 - v0) / (p1 - p0)

    def x_px_of(self, val):
        p0, p1 = self.x_px
        v0, v1 = self.x_val
        return p0 + (np.asarray(val, float) - v0) * (p1 - p0) / (v1 - v0)

    def y_px_of(self, val):
        p0, p1 = self.y_px
        v0, v1 = self.y_val
        return p0 + (np.asarray(val, float) - v0) * (p1 - p0) / (v1 - v0)

    def describe(self):
        return (f'x: pixel {self.x_px[0]} = {self.x_val[0]}, pixel {self.x_px[1]} = {self.x_val[1]}; '
                f'y: pixel {self.y_px[0]} = {self.y_val[0]}, pixel {self.y_px[1]} = {self.y_val[1]}')


# ------------------------------------------------------------------------------------------------ pixel masks
def load_rgb(path) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(path).convert('RGB')).astype(int)


def dark_mask(rgb, max_sum=330):
    """Black-ish pixels: R + G + B below max_sum (0-765)."""
    return rgb.sum(2) < max_sum


def red_mask(rgb, min_r=170, max_gb=120):
    return (rgb[..., 0] > min_r) & (rgb[..., 1] < max_gb) & (rgb[..., 2] < max_gb)


def box(shape, rows, cols):
    """Boolean mask that is True inside rows = (r0, r1), cols = (c0, c1) (half-open)."""
    m = np.zeros(shape[:2], bool)
    m[rows[0]:rows[1], cols[0]:cols[1]] = True
    return m


# --------------------------------------------------------------------------------------------- feature finders
def find_squares(mask, size=10, min_fill=0.8, min_sep=7):
    """Centres (x, y) in pixels of filled square markers of edge `size` px.

    The fraction of set pixels in every size x size window is computed; windows at least `min_fill` full that are
    local maxima are candidates, kept greedily from the fullest one down while no kept centre is closer than
    `min_sep` px. Thin lines never fill a window, so only markers (and tight clusters of them) survive. Markers
    that overlap heavily can merge into one, and a dense tangle of a thick noisy line can pass: check the overlay.
    """
    f = ndi.uniform_filter(mask.astype(float), size)
    pk = (f == ndi.maximum_filter(f, 7)) & (f >= min_fill)
    ys, xs = np.nonzero(pk)
    order = np.argsort(-f[ys, xs], kind='stable')
    keep = []
    for i in order:
        x, y = xs[i], ys[i]
        if all((x - kx) ** 2 + (y - ky) ** 2 >= min_sep ** 2 for kx, ky, _ in keep):
            keep.append((x, y, f[y, x]))
    keep.sort()
    # uniform_filter centres an even window half a pixel to the lower right
    off = 0.5 if size % 2 == 0 else 0.0
    return np.array([(x - off, y - off, q) for x, y, q in keep]).reshape(-1, 3)


def split_dotted(mask, max_dot_area=12, max_dot_extent=4):
    """(dots, solid, other): connected pieces of at most max_dot_area pixels that fit in a max_dot_extent square
    and are not flat (height of 2 px or less and width of 4 px or more: error-bar caps); pieces that are larger
    (solid lines, markers); and the small flat or long pieces, which belong to neither."""
    lab, n = ndi.label(mask, np.ones((3, 3)))
    if n == 0:
        return mask & False, mask.copy(), mask & False
    idx = np.arange(1, n + 1)
    area = ndi.sum(mask, lab, idx)
    sl = ndi.find_objects(lab)
    h = np.array([s[0].stop - s[0].start for s in sl])
    w = np.array([s[1].stop - s[1].start for s in sl])
    small = area <= max_dot_area
    dotlike = (np.maximum(h, w) <= max_dot_extent) & ~((h <= 2) & (w >= 4))
    is_dot = np.r_[False, small & dotlike]
    is_other = np.r_[False, small & ~dotlike]
    return is_dot[lab] & mask, mask & ~np.r_[False, small][lab], is_other[lab] & mask


def trace_columns(mask, track=True, max_jump=25, start=None):
    """One point per image column with set pixels: (x, centre, top, bottom), y in pixels.

    With several separate runs of pixels in a column (another curve, an error bar), track = True keeps the run
    nearest the previous column's centre (start = the y pixel to begin tracking from, else the first column's
    only/first run); a jump larger than max_jump px is treated as a gap.
    """
    out = []
    prev = start
    for x in range(mask.shape[1]):
        ys = np.nonzero(mask[:, x])[0]
        if ys.size == 0:
            continue
        runs = np.split(ys, np.nonzero(np.diff(ys) > 1)[0] + 1)
        if track and len(runs) > 1 and prev is not None:
            runs.sort(key=lambda r: abs(r.mean() - prev))
        r = runs[0]
        if track and prev is not None and abs(r.mean() - prev) > max_jump:
            continue
        out.append((x, r.mean(), r.min(), r.max()))
        prev = r.mean()
    return np.array(out).reshape(-1, 4)


def blob_centres(mask):
    """(x, y, area) of every connected piece of a mask (8-connected), sorted by x."""
    lab, n = ndi.label(mask, np.ones((3, 3)))
    if n == 0:
        return np.zeros((0, 3))
    idx = np.arange(1, n + 1)
    cy, cx = np.array(ndi.center_of_mass(mask, lab, idx)).T
    area = ndi.sum(mask, lab, idx)
    o = np.argsort(cx)
    return np.c_[cx[o], cy[o], area[o]]


def drop_outliers(x, y, k=8, tol=0.1):
    """Boolean mask of points within tol of the median y of their k nearest neighbours in x (robust: a stray
    point cannot move a median of its neighbours)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.ones(len(x), bool)
    for i in range(len(x)):
        nb = np.argsort(np.abs(x - x[i]))[1:k + 1]
        if len(nb) and abs(y[i] - np.median(y[nb])) > tol:
            keep[i] = False
    return keep


def absolute_scale(lam_nm, y_norm, lam_ref=340.0, sigma_ref=TING2014_SIGMA_340NM_CM2):
    """Scale a normalised spectrum so that its value at lam_ref (linear interpolation) equals sigma_ref."""
    lam_nm, y_norm = np.asarray(lam_nm, float), np.asarray(y_norm, float)
    o = np.argsort(lam_nm)
    return y_norm * sigma_ref / np.interp(lam_ref, lam_nm[o], y_norm[o])


# ------------------------------------------------------------------------------------------------ PDF images
def extract_pdf_images(pdf, page, outdir) -> list[Path]:
    """All raster images on one page (1-based) of a PDF, as PNG files in outdir. Uses poppler's pdfimages if it
    is on the PATH, else pypdf (pip install pypdf)."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if shutil.which('pdfimages'):
        subprocess.run(['pdfimages', '-png', '-f', str(page), '-l', str(page), str(pdf), str(outdir / 'img')],
                       check=True)
        return sorted(outdir.glob('img-*.png'))
    try:
        from pypdf import PdfReader
    except ImportError as e:  # pragma: no cover
        raise SystemExit('Reading images from a PDF needs poppler (pdfimages) or pypdf (pip install pypdf); '
                         'or pass the figure as a PNG.') from e
    files = []
    for i, im in enumerate(PdfReader(str(pdf)).pages[page - 1].images):
        p = outdir / f'img-{i:03d}.png'
        im.image.convert('RGB').save(p)
        files.append(p)
    return files


# ------------------------------------------------------------------------------------- Dawes et al. 2015, Fig. 2
DAWES2015_CITATION = ('R. Dawes, B. Jiang, H. Guo, UV Absorption Spectrum and Photodissociation Channels of the '
                      'Simplest Criegee Intermediate (CH2OO), J. Am. Chem. Soc. 137, 50-53 (2015), '
                      'doi:10.1021/ja510736d, Fig. 2')
DAWES2015_SOURCES = {
    'ting2014': 'W.-L. Ting, Y.-H. Chen, W. Chao, M. C. Smith, J. J.-M. Lin, Phys. Chem. Chem. Phys. 16, 10438 (2014) '
                '(room-temperature Beer-Lambert absorption; solid line in the figure)',
    'sheps2013': 'L. Sheps, J. Phys. Chem. Lett. 4, 4201 (2013) (room-temperature absorption; dotted line)',
    'beames2012': 'J. M. Beames, F. Liu, L. Lu, M. I. Lester, J. Am. Chem. Soc. 134, 20045 (2012) '
                  '(jet-cooled UV depletion; squares with error bars)',
    'dawes2015_calc': 'Dawes et al. 2015: 1-D Chebyshev wavepacket on the MRCI-F12 B-state adiabat, CH2OO(X) v=0 '
                      '(red line)',
}
# The image as it appears in the published PDF (page 2, second image, 693 x 520 px at 300 dpi).
DAWES2015_SHAPE = (520, 693)
# Axis ticks read off the image: x ticks 250 and 500 nm at pixel columns 100.5 and 669.5 (all six ticks 250-500
# lie on a 113.8 px / 50 nm grid to 0.5 px); y ticks 0.0 and 1.2 at pixel rows 390.5 and 22.5 (61.3 px per 0.2).
DAWES2015_AXES = AxisCalibration(x_px=(100.5, 669.5), x_val=(250.0, 500.0), y_px=(390.5, 22.5), y_val=(0.0, 1.2))
DAWES2015_PLOT = ((25, 420), (104, 667))            # rows, cols strictly inside the frame
DAWES2015_LEGEND = ((25, 165), (400, 667))          # legend box, excluded
# Square markers lie between 280 and 411 nm (the last two, at 408 and 410 nm, sit on the Ting line and could be
# blobs of it rather than markers). Candidates outside that range, and these four, sit on thick noisy stretches
# of the Ting line, not on markers (checked by eye on an 8x zoom of the figure):
DAWES2015_NOT_SQUARES_NM = (293.1, 299.6, 316.3, 344.5)
DAWES2015_SQUARE_RANGE_NM = (275.0, 415.0)
# The solid line is black (R + G + B mostly below 120); error-bar stems are grey (about 250): a stricter threshold
# for the solid-line trace drops the stems. The dots of the dotted line are small and grey-edged, so they are taken
# from the looser mask (330).
DAWES2015_LINE_MAX_SUM = 150
# A dot further than this (normalised units) from the median of its 8 nearest dots is a stray (error-bar cap end,
# fragment of the solid line), not part of the dotted line.
DAWES2015_DOT_TOL = 0.08


def _figure_png(path, workdir) -> Path:
    path = Path(path)
    if path.suffix.lower() != '.pdf':
        return path
    from PIL import Image
    for p in extract_pdf_images(path, 2, workdir):
        with Image.open(p) as im:
            if im.size == DAWES2015_SHAPE[::-1]:
                return p
    raise SystemExit(f'No {DAWES2015_SHAPE[1]} x {DAWES2015_SHAPE[0]} image on page 2 of {path}: is this '
                     'Dawes, Jiang & Guo, JACS 137, 50 (2015)? Otherwise pass Fig. 2 as a PNG.')


def dawes2015_fig2(path) -> dict:
    """Digitise Fig. 2 of Dawes, Jiang & Guo (2015). `path`: the article PDF or the figure as a PNG (693 x 520 px,
    as extracted from the PDF; other sizes need their own calibration). Returns a dict of arrays per source plus the
    masks and pixel points used, for plotting the overlay."""
    with tempfile.TemporaryDirectory() as tmp:
        rgb = load_rgb(_figure_png(path, tmp))
    if rgb.shape[:2] != DAWES2015_SHAPE:
        raise SystemExit(f'figure is {rgb.shape[1]} x {rgb.shape[0]} px; the calibration is for 693 x 520')
    ax = DAWES2015_AXES
    inside = box(rgb.shape, *DAWES2015_PLOT) & ~box(rgb.shape, *DAWES2015_LEGEND)
    red = red_mask(rgb) & inside
    black = dark_mask(rgb) & ~red & inside

    # squares: red drawn over a marker leaves a hole, so count red pixels as filled when looking for markers
    sq = find_squares(black | red, size=10, min_fill=0.8, min_sep=7)
    lam_sq = ax.x(sq[:, 0])
    ok = (lam_sq >= DAWES2015_SQUARE_RANGE_NM[0]) & (lam_sq <= DAWES2015_SQUARE_RANGE_NM[1])
    for bad in DAWES2015_NOT_SQUARES_NM:
        ok &= np.abs(lam_sq - bad) > 0.3
    sq = sq[ok]

    # blank the markers (11 x 11 px) so they do not pull the line traces
    lines = dark_mask(rgb, max_sum=DAWES2015_LINE_MAX_SUM) & ~red & inside
    black_lines = black.copy()
    for x, y, _ in sq:
        xi, yi = int(round(x)), int(round(y))
        lines[max(yi - 6, 0):yi + 6, max(xi - 6, 0):xi + 6] = False
        black_lines[max(yi - 6, 0):yi + 6, max(xi - 6, 0):xi + 6] = False
    dots, _, _ = split_dotted(black_lines, max_dot_area=20, max_dot_extent=6)    # dots are often grey-edged
    solid = lines & ~ndi.binary_dilation(dots, np.ones((3, 3)))
    # the solid (Ting) line starts at the left near y = 0.18 and is tracked column by column
    ting = trace_columns(solid, track=True, max_jump=20, start=float(ax.y_px_of(0.18)))
    sheps = blob_centres(dots)                       # every dot, not one per column: the line is steep
    sheps = sheps[drop_outliers(ax.x(sheps[:, 0]), ax.y(sheps[:, 1]), k=8, tol=DAWES2015_DOT_TOL)]
    calc = trace_columns(red, track=False)

    def table(t):
        return {'nm': ax.x(t[:, 0]), 'y': ax.y(t[:, 1]), 'y_top': ax.y(t[:, 2]), 'y_bottom': ax.y(t[:, 3])}

    out = {'ting2014': table(ting),
           'sheps2013': {'nm': ax.x(sheps[:, 0]), 'y': ax.y(sheps[:, 1]), 'area_px': sheps[:, 2]}, 'dawes2015_calc': table(calc),
           'beames2012': {'nm': ax.x(sq[:, 0]), 'y': ax.y(sq[:, 1]), 'fill': sq[:, 2]},
           '_px': {'ting2014': ting, 'sheps2013': sheps, 'dawes2015_calc': calc, 'beames2012': sq}, '_rgb': rgb}
    return out


def write_dawes2015(res, outdir) -> list[Path]:
    """CSV per source in outdir, named dawes2015_fig2_<source>.csv, each with a header that says what it is."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ax = DAWES2015_AXES
    px_nm = (ax.x_val[1] - ax.x_val[0]) / (ax.x_px[1] - ax.x_px[0])
    files = []
    for key in ('ting2014', 'sheps2013', 'beames2012', 'dawes2015_calc'):
        d = res[key]
        head = [f'# Digitized from {DAWES2015_CITATION}.',
                f'# Source of this trace: {DAWES2015_SOURCES[key]}.',
                f'# Axis calibration (pixels of the 693 x 520 figure image): {ax.describe()}; {px_nm:.3f} nm per pixel.',
                '# Cross section normalised to 1 at the band maximum, as drawn (arb. units). Absolute scale: '
                'sigma(340 nm) = 1.23e-17 cm^2 (Ting et al. 2014); see diabml.digitize.absolute_scale.']
        if key == 'sheps2013':
            head += ['# Dots of the dotted line: connected pieces of 20 px or fewer, at most 6 px across, not flat '
                     '(error-bar caps), after blanking the markers; x, y = centre of each dot. Strays more than 0.08 '
                     'from the median of their 8 nearest dots are dropped. Dots that touch the solid line or a marker '
                     'are lost, so the sampling is irregular. area_px = size of the dot.',
                     '# wavelength_nm,cross_section_norm,area_px']
            rows = np.c_[d['nm'], d['y'], d['area_px']]
            fmt = ['%.2f', '%.4f', '%d']
        elif key == 'beames2012':
            head += ['# Square markers found by template density (diabml.digitize.find_squares); x, y = marker centre. '
                     'About 30 of the roughly 40 markers are recovered; the two at 408 and 410 nm may be blobs of the Ting line: markers buried in clusters near 280-305 nm '
                     'and 375-385 nm merge or are missed. Error bars are not digitized. Use the original paper for '
                     'quantitative work. fill = fraction of the 10 x 10 px window that is dark (1 = clean marker).',
                     '# wavelength_nm,cross_section_norm,fill']
            rows = np.c_[d['nm'], d['y'], d['fill']]
            fmt = ['%.2f', '%.4f', '%.2f']
        else:
            how = {'ting2014': 'the solid black line, tracked column by column from 280 nm; markers of Beames et al. '
                               'blanked first (11 x 11 px), so columns under a marker are missing. Below about 292 nm '
                               'the line runs through the markers and error bars: low confidence there',
                   'dawes2015_calc': 'the red line; columns where black is drawn over it are missing'}[key]
            head += [f'# Trace: {how}. One row per image column ({px_nm:.2f} nm); y = centre of the line, '
                     'y_top / y_bottom = its upper and lower edge (the line is 2-4 px thick; noise spikes widen it).',
                     '# wavelength_nm,cross_section_norm,y_top,y_bottom']
            rows = np.c_[d['nm'], d['y'], d['y_top'], d['y_bottom']]
            fmt = ['%.2f', '%.4f', '%.4f', '%.4f']
        p = outdir / f'dawes2015_fig2_{key}.csv'
        with open(p, 'w') as fh:
            fh.write('\n'.join(head) + '\n')
            np.savetxt(fh, rows, fmt=fmt, delimiter=',')
        files.append(p)
    return files


def load_csv(path) -> np.ndarray:
    """Rows of a digitized CSV (comment lines start with '#')."""
    return np.loadtxt(path, delimiter=',', comments='#', ndmin=2)


def overlay_dawes2015(res, path):
    """The original figure with every digitized point drawn on it (Ting cyan, Sheps magenta, Beames green boxes,
    Dawes calc blue), enlarged 2x, for checking by eye."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(res['_rgb'].astype(np.uint8)).resize((2 * DAWES2015_SHAPE[1], 2 * DAWES2015_SHAPE[0]),
                                                              Image.NEAREST)
    d = ImageDraw.Draw(im)
    colours = {'ting2014': (0, 200, 220), 'sheps2013': (230, 0, 230), 'dawes2015_calc': (0, 60, 255)}
    # (Sheps rows are dot centres (x, y, area); the others column traces (x, y, top, bottom): both start with x, y)
    for k, c in colours.items():
        for x, y, *_ in res['_px'][k]:
            d.rectangle([2 * x, 2 * y, 2 * x + 2, 2 * y + 2], fill=c)
    for x, y, _ in res['_px']['beames2012']:
        d.rectangle([2 * x - 12, 2 * y - 12, 2 * x + 12, 2 * y + 12], outline=(0, 170, 0), width=2)
    im.save(path)
    return Path(path)


def plot_digitized(csv_dir, path):
    """Replot the four digitized CSVs (no figure image needed): a quick look that the files are complete."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    csv_dir = Path(csv_dir)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    t = load_csv(csv_dir / 'dawes2015_fig2_ting2014.csv')
    s = load_csv(csv_dir / 'dawes2015_fig2_sheps2013.csv')
    b = load_csv(csv_dir / 'dawes2015_fig2_beames2012.csv')
    c = load_csv(csv_dir / 'dawes2015_fig2_dawes2015_calc.csv')
    def gaps(a, step=1.5):            # NaN rows where columns are missing, so lines are not drawn across gaps
        br = np.nonzero(np.diff(a[:, 0]) > step)[0] + 1
        return np.insert(a, br, np.nan, axis=0)
    t, c = gaps(t), gaps(c)
    ax.plot(t[:, 0], t[:, 1], '-', color='#1C2433', lw=1.2, label='Ting et al. 2014')
    ax.plot(s[:, 0], s[:, 1], '.', color='#7A808C', ms=2.5, label='Sheps 2013')
    ax.plot(b[:, 0], b[:, 1], 's', color='#1C2433', ms=4, label='Beames et al. 2012')
    ax.plot(c[:, 0], c[:, 1], '-', color='#C0392B', lw=1.2, label='Dawes et al. 2015 (1-D calc.)')
    ax.set(xlabel='wavelength (nm)', ylabel='normalised cross section', xlim=(250, 500), ylim=(-0.1, 1.2))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return Path(path)


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m diabml.digitize', description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='figure', required=True)
    q = sub.add_parser('dawes2015', help='Dawes, Jiang & Guo, JACS 137, 50 (2015), Fig. 2 (UV absorption of CH2OO)')
    q.add_argument('source', help='the article PDF, or Fig. 2 as a PNG (693 x 520 px)')
    q.add_argument('--out', default=None, help='folder for the CSVs (default: diabml/data/reference)')
    q.add_argument('--overlay', default=None, help='PNG: digitized points drawn over the figure, for checking')
    q.add_argument('--plot', default=None, help='PNG: replot of the CSVs')
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else Path(__file__).resolve().parents[1] / 'data' / 'reference'
    res = dawes2015_fig2(a.source)
    for f in write_dawes2015(res, out):
        print(f'wrote {f} ({len(load_csv(f))} rows)')
    if a.overlay:
        print(f'wrote {overlay_dawes2015(res, a.overlay)}')
    if a.plot:
        print(f'wrote {plot_digitized(out, a.plot)}')


if __name__ == '__main__':
    main()
