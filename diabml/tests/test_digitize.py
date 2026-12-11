"""Digitizer: a synthetic figure with the layout of Dawes et al. 2015, Fig. 2 (solid, dotted and red lines, square
markers) is drawn with known curves and read back. No journal figure is needed."""
import numpy as np
import pytest

PIL = pytest.importorskip('PIL')
from PIL import Image, ImageDraw  # noqa: E402

from diabml import digitize as D  # noqa: E402


def solid(lam):
    return np.exp(-0.5 * ((lam - 340.0) / 25.0) ** 2)


def dotted(lam):
    return np.exp(-0.5 * ((lam - 355.0) / 22.0) ** 2)


def red(lam):
    return 0.9 * np.exp(-0.5 * ((lam - 330.0) / 20.0) ** 2)


MARKERS = [(305.0, 0.15), (320.0, 0.55), (380.0, 0.95)]


@pytest.fixture(scope='module')
def figure(tmp_path_factory):
    ax = D.DAWES2015_AXES
    im = Image.new('RGB', D.DAWES2015_SHAPE[::-1], 'white')
    d = ImageDraw.Draw(im)
    lam = np.linspace(282, 480, 2000)

    def pts(f):
        return list(zip(ax.x_px_of(lam), ax.y_px_of(f(lam))))
    d.line(pts(solid), fill=(0, 0, 0), width=3)
    for x, y in pts(dotted)[::12]:                       # a dot every few pixels
        d.rectangle([x - 1, y - 1, x + 1, y + 1], fill=(0, 0, 0))
    d.line(pts(red), fill=(255, 0, 0), width=2)
    for lm, v in MARKERS:
        x, y = float(ax.x_px_of(lm)), float(ax.y_px_of(v))
        d.rectangle([x - 5, y - 5, x + 4, y + 4], fill=(0, 0, 0))
    p = tmp_path_factory.mktemp('fig') / 'fig2.png'
    im.save(p)
    return p


def test_calibration_round_trip():
    ax = D.DAWES2015_AXES
    assert np.allclose(ax.x(ax.x_px_of([250, 333.3, 500])), [250, 333.3, 500])
    assert np.allclose(ax.y(ax.y_px_of([0.0, 0.5, 1.2])), [0.0, 0.5, 1.2])


def test_reads_back_known_curves(figure, tmp_path):
    res = D.dawes2015_fig2(figure)
    t, s, c, b = res['ting2014'], res['sheps2013'], res['dawes2015_calc'], res['beames2012']
    # one image pixel is 0.0033 in y and 0.44 nm in x: allow a few pixels
    far = np.all([np.abs(t['nm'] - lm) > 4 for lm, _ in MARKERS], axis=0)
    assert np.median(np.abs(t['y'][far] - solid(t['nm'][far]))) < 0.01
    assert np.median(np.abs(s['y'] - dotted(s['nm']))) < 0.015
    assert len(s['nm']) > 50
    assert np.median(np.abs(c['y'] - red(c['nm']))) < 0.01
    found = sorted(zip(b['nm'], b['y']))
    assert len(found) == len(MARKERS)
    for (lm, v), (fl, fv) in zip(MARKERS, found):
        assert abs(fl - lm) < 1.5 and abs(fv - v) < 0.01      # PIL truncates rectangle corners: about 1 px
    files = D.write_dawes2015(res, tmp_path)
    assert all(len(D.load_csv(f)) > 0 for f in files)
    assert D.plot_digitized(tmp_path, tmp_path / 'replot.png').exists()


def test_absolute_scale():
    lam = np.linspace(300, 400, 101)
    y = solid(lam)
    sig = D.absolute_scale(lam, y)
    assert np.isclose(np.interp(340.0, lam, sig), D.TING2014_SIGMA_340NM_CM2)
