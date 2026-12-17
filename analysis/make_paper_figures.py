"""The figures of the paper (figures/*.pdf).

Reuses the plotting functions of analysis/figures.py (same data, same result files) with a
paper style: Latin Modern Roman from the TeX tree (what amsart / Computer Modern documents use), Computer
Modern math, thinner lines, and the text sized so that labels come out at PT_TARGET pt when the figure is
included at its intended width (WIDTHS, in inches; \\textwidth is 6.3 in for A4 with 2.5 cm margins).
Include them at exactly that width, e.g. \\includegraphics[width=\\textwidth]{linear_lift}, so the fonts
are not rescaled.

    python analysis/make_paper_figures.py                 # all figures of the paper, from the repository root
    python analysis/make_paper_figures.py linear_lift region_bias

geometry_2d, geometry_3d and power_plans are drawn from the COMSOL data (data/ or FURNACE_DATA) and are skipped, with
a note, when it is missing. The others need only results/.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'figures')
os.makedirs(OUT, exist_ok=True)

spec = importlib.util.spec_from_file_location('figures', os.path.join(ROOT, 'analysis', 'figures.py'))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
P.OUT = OUT

TEXTWIDTH = 6.3                      # in; article, a4paper, 2.5 cm margins
PT_TARGET = 9.0                      # label size on the page (\footnotesize at 11 pt)
WIDTHS = {                           # figure -> (native width in analysis/figures.py, width on the page)
    'geometry':     (9.6,  TEXTWIDTH),
    'power_plans':  (5.2,  0.5 * TEXTWIDTH),
    'cv_results':   (8.55, 0.8 * TEXTWIDTH),     # included at 0.8\textwidth in main.tex
    'example_run':  (9.6,  TEXTWIDTH),
    'linear_lift':  (10.8, TEXTWIDTH),
    'region_bias':  (9.0,  TEXTWIDTH),
    # fields only (no difference panel): both fields in one figure, or one file each for subfigures
    'geometry_data': (0.8 * TEXTWIDTH, 0.8 * TEXTWIDTH),
    'geometry_2d':   (0.4 * TEXTWIDTH, 0.4 * TEXTWIDTH),
    'geometry_3d':   (0.55 * TEXTWIDTH, 0.55 * TEXTWIDTH),
    'regions':       (TEXTWIDTH, TEXTWIDTH),          # schematic of the furnace regions (appendix)
}


def register_latin_modern():
    """Latin Modern Roman (OTF) from the TeX installation; matplotlib does not look there."""
    from matplotlib import font_manager
    if not shutil.which('kpsewhich'):
        return False
    added = []
    for f in ('lmroman10-regular', 'lmroman10-bold', 'lmroman10-italic', 'lmroman10-bolditalic'):
        try:
            path = subprocess.run(['kpsewhich', f + '.otf'], capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return False
        if path:
            font_manager.fontManager.addfont(path); added.append(os.path.realpath(path))
    if added:
        # The other optical sizes (lmroman5 ... lmroman17) share the family name 'Latin Modern Roman' and tie
        # with the 10 pt files in matplotlib's font matching, so which one is used would otherwise depend on
        # the font cache. Keep only the 10 pt files.
        fm = font_manager.fontManager
        fm.ttflist = [e for e in fm.ttflist
                      if e.name != 'Latin Modern Roman' or os.path.realpath(e.fname) in added]
        if hasattr(fm, '_findfont_cached'):
            fm._findfont_cached.cache_clear()
    return bool(added)


HAVE_LM = register_latin_modern()
SERIF = ['Latin Modern Roman', 'CMU Serif', 'cmr10', 'DejaVu Serif'] if HAVE_LM else ['CMU Serif', 'cmr10', 'DejaVu Serif']


def paper_style(name):
    """Set FS in analysis/figures.py and the rcParams so that, after scaling the native figure to its page
    width, body text is PT_TARGET pt. That module draws text at 13*FS pt (labels), 14*FS (titles),
    12*FS (ticks, legend) and some explicit sizes of 10.5-13*FS; the ratios are kept."""
    native, page = WIDTHS[name]
    s = page / native                       # scale applied by \includegraphics
    fs = PT_TARGET / s / 13.0
    P.FS = fs
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': SERIF, 'mathtext.fontset': 'cm',
        'axes.formatter.use_mathtext': True, 'axes.unicode_minus': True,
        'font.size': 13 * fs, 'axes.titlesize': 13 * fs, 'axes.labelsize': 13 * fs,
        'legend.fontsize': 12 * fs, 'xtick.labelsize': 12 * fs, 'ytick.labelsize': 12 * fs,
        'axes.titleweight': 'normal', 'axes.titlelocation': 'center',
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#444444',
        'axes.linewidth': 0.8 / s, 'xtick.major.width': 0.8 / s, 'ytick.major.width': 0.8 / s,
        'lines.linewidth': 1.5 / s, 'axes.grid': False,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42,
    })
    return s


class _hook:
    """Run `fn(fig)` on a figure of analysis/figures.py right before it is saved (legend placement etc.)."""
    def __init__(self, fn): self.fn = fn
    def __enter__(self):
        self._subplots = P.plt.subplots
        def subplots(*a, **k):
            fig, ax = self._subplots(*a, **k)
            save = fig.savefig
            def savefig(*sa, **sk):
                self.fn(fig); return save(*sa, **sk)
            fig.savefig = savefig
            return fig, ax
        P.plt.subplots = subplots
    def __exit__(self, *exc): P.plt.subplots = self._subplots


def legends_below(fig, ncol=3):
    """Replace the per-axes legends by one legend under the panels (the in-axes ones overlap the
    curves at paper size)."""
    handles, labels = [], []
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is None:
            continue
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h); labels.append(l)
        lg.remove()
    fig.canvas.draw()
    y0 = min(a.get_tightbbox().transformed(fig.transFigure.inverted()).y0 for a in fig.axes)
    fig.legend(handles, labels, frameon=False, loc='upper center', ncol=ncol, bbox_to_anchor=(0.5, y0 - 0.02),
               fontsize=plt.rcParams['legend.fontsize'], columnspacing=1.5, handlelength=2.2)


def fig_region_bias():
    """As the region-bias plot (same JSON), paper style."""
    C_LF, C_TRUE, C_GAP = P.C_LF, P.C_TRUE, '#F6D5BF'
    d = json.load(open(os.path.join(ROOT, 'results', 'region_bias_mean35.json')))
    panels = [('satellite core', 'off-axis crucible (core)'), ('central crucible', 'central crucible')]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        r = d[key]
        t, T3 = np.array(r['t']), np.array(r['T3'])
        T2 = T3 + np.array(r['bias'])
        ax.fill_between(t, T2, T3, color=C_GAP, lw=0)
        ax.plot(t, T3, color=C_TRUE, lw=2, label='3D')
        ax.plot(t, T2, color=C_LF, lw=2, ls='--', label='2D rotated to 3D')
        i = int(np.argmax(np.abs(T2 - T3)))
        ax.annotate(f'{T2[i] - T3[i]:+.0f} °C at {t[i]:g} h'.replace('-', '−'), xy=(t[i], (T2[i] + T3[i]) / 2),
                    xytext=(t[i] + 3, (T2[i] + T3[i]) / 2 - 450), fontsize=12 * P.FS, color='#333333',
                    arrowprops=dict(arrowstyle='-', color='#777777', lw=1))
        ax.set_title(title)
        ax.set_xlabel('time (h)')
        ax.set_xlim(0, 30)
    axes[0].set_ylabel('mean temperature (°C)')
    axes[0].legend(frameon=False, loc='lower right')
    fig.savefig(f'{OUT}/region_bias.pdf')
    plt.close(fig)


def fig_geometry_data(names, run='pw17', t_h=7.0, z_slice=0.6):
    """The first two panels of fig_geometry (2D field, 3D slice) on one colour scale, without the
    difference panel. geometry_data: both panels and the colour bar. geometry_2d / geometry_3d: one
    panel per file, no titles, for subfigures; each with its own (identical) colour bar."""
    import matplotlib.tri as mtri
    c2, T2 = P.read_field(run, 2)
    c3, T3 = P.read_field(run, 3)
    ti = int(round(t_h / 0.5))
    m = np.abs(c3[:, 2] - z_slice) < 0.03
    vmax = max(T2[:, ti].max(), T3[:, ti].max())
    tri2 = mtri.Triangulation(c2[:, 0], c2[:, 1])
    tri3 = mtri.Triangulation(c3[m, 0], c3[m, 1])
    kw = dict(shading='gouraud', cmap=P.CMAP, vmin=0, vmax=vmax, rasterized=True)

    def panel_2d(ax, title=None):
        ax.tripcolor(tri2, T2[:, ti], **kw)
        ax.axhline(z_slice, color='white', lw=1.0, ls='--')
        ax.set(xlabel='$r$ (m)', ylabel='$z$ (m)', aspect='equal')
        if title: ax.set_title(title)

    def panel_3d(ax, title=None):
        im = ax.tripcolor(tri3, T3[m, ti], **kw)
        ax.set(xlabel='$x$ (m)', ylabel='$y$ (m)', aspect='equal')
        if title: ax.set_title(title)
        return im

    def cbar(fig, im, ax):
        cb = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.04)
        cb.set_label('$T$ (°C)')
        cb.outline.set_linewidth(0.6)

    if 'geometry_data' in names:
        paper_style('geometry_data')
        fig = plt.figure(figsize=(WIDTHS['geometry_data'][0], 2.6))
        gs = fig.add_gridspec(1, 2, width_ratios=[0.62, 1], wspace=0.35)
        ax = [fig.add_subplot(gs[i]) for i in range(2)]
        panel_2d(ax[0], '2D axisymmetric')
        im = panel_3d(ax[1], f'3D, $z$ = {z_slice} m')
        cbar(fig, im, ax)
        fig.savefig(f'{OUT}/geometry_data.pdf', dpi=300)
        plt.close(fig)
    if 'geometry_2d' in names:
        paper_style('geometry_2d')
        fig, ax = plt.subplots(figsize=(WIDTHS['geometry_2d'][0], 2.4))
        panel_2d(ax)
        cbar(fig, ax.collections[0], ax)
        fig.savefig(f'{OUT}/geometry_2d.pdf', dpi=300)
        plt.close(fig)
    if 'geometry_3d' in names:
        paper_style('geometry_3d')
        fig, ax = plt.subplots(figsize=(WIDTHS['geometry_3d'][0], 2.4))
        im = panel_3d(ax)
        cbar(fig, im, ax)
        fig.savefig(f'{OUT}/geometry_3d.pdf', dpi=300)
        plt.close(fig)


def fig_regions(z_slice=0.6):
    """Schematic of the furnace regions: 2D axisymmetric cross-section (r, z) and the horizontal slice
    of the 3D wedge at z = z_slice, coloured by material. Dimensions of the COMSOL models."""
    from matplotlib.patches import Rectangle, Wedge, Patch
    paper_style('regions')
    fs = plt.rcParams['font.size']
    C = {'gas': '#DDE6EF', 'graphite': '#4D4D4D', 'powder': '#E0A93B', 'cb': '#A0785A', 'jacket': '#2F7FC1'}
    names = [('gas', 'gas (hot zone)'), ('graphite', 'graphite'), ('powder', 'powder (charge)'),
             ('cb', 'carbon-black insulation'), ('jacket', 'water-cooled jacket')]
    hatch_kw = dict(hatch='////', edgecolor='white')
    plt.rcParams['hatch.linewidth'] = 0.6
    fig = plt.figure(figsize=(TEXTWIDTH, 3.25))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.45], height_ratios=[1.0, 0.62], wspace=0.28, hspace=0.45)
    a2, a3, al = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    def rect(ax, r0, r1, z0, z1, mat, **kw):
        ax.add_patch(Rectangle((r0, z0), r1 - r0, z1 - z0, facecolor=C[mat], **{'lw': 0, **kw}))
    # 2D cross-section, outside in (later patches cover earlier ones)
    rect(a2, 0, 1.20, -0.35, 1.55, 'jacket')
    rect(a2, 0, 1.15, -0.30, 1.50, 'cb')
    rect(a2, 0, 0.90, -0.05, 1.25, 'graphite')
    rect(a2, 0.75, 0.90, 0.0, 1.20, 'graphite', **hatch_kw)          # radial wall: heat source
    rect(a2, 0, 0.75, 0.0, 1.20, 'gas')
    for r0, r1, p0, p1 in ((0, 0.20, 0, 0.17), (0.3264, 0.5536, 0.3579, 0.5221)):
        rect(a2, r0, r1, 0.10, 1.10, 'graphite')
        rect(a2, p0, p1, 0.13, 1.07, 'powder')
    a2.axhline(z_slice, xmin=0, xmax=1.2 / 1.25, color='black', lw=0.8, ls=(0, (4, 2)))
    a2.text(1.02, z_slice + 0.04, f'$z = {z_slice}$ m', ha='center', va='bottom', fontsize=0.85 * fs,
            bbox=dict(facecolor='white', edgecolor='none', pad=1.0))
    a2.set(xlim=(0, 1.25), ylim=(-0.35, 1.55), aspect='equal', xlabel='$r$ (m)', ylabel='$z$ (m)')
    a2.set_title('2D axisymmetric model', fontsize=fs)

    # 3D wedge, horizontal slice at z_slice
    def ring(ax, r_in, r_out, mat, **kw):
        ax.add_patch(Wedge((0, 0), r_out, 0, 36, width=r_out - r_in, facecolor=C[mat], **{'lw': 0, **kw}))
    ring(a3, 1.15, 1.20, 'jacket'); ring(a3, 0.90, 1.15, 'cb')
    ring(a3, 0.75, 0.90, 'graphite', **hatch_kw); ring(a3, 0.0, 0.75, 'gas')
    a3.add_patch(Wedge((0, 0), 0.20, 0, 36, facecolor=C['graphite'], lw=0))
    a3.add_patch(Wedge((0, 0), 0.17, 0, 36, facecolor=C['powder'], lw=0))
    a3.add_patch(Wedge((0.44, 0), 0.20, 0, 180, facecolor=C['graphite'], lw=0))
    a3.add_patch(Wedge((0.44, 0), 0.17, 0, 180, facecolor=C['powder'], lw=0))
    a3.set(xlim=(0, 1.25), ylim=(0, 0.86), aspect='equal', xlabel='$x$ (m)', ylabel='$y$ (m)')
    a3.set_title(f'3D model ($36^\\circ$ wedge), $z = {z_slice}$ m', fontsize=fs)

    # annotations: the two heat sources and the two crucibles
    ann = dict(fontsize=0.85 * fs, color='#222222', arrowprops=dict(arrowstyle='-', color='#555555', lw=0.6))
    box = dict(bbox=dict(facecolor='white', edgecolor='none', pad=1.0))
    a2.annotate('central\ncrucible', xy=(0.10, 1.10), xytext=(0.12, 1.36), ha='center', **ann, **box)
    a2.annotate('satellite\nannulus', xy=(0.44, 1.10), xytext=(0.56, 1.36), ha='center', **ann, **box)
    a3.annotate('central crucible', xy=(0.12, 0.05), xytext=(0.0, 0.40), **ann)
    a3.annotate('satellite crucible\n(half)', xy=(0.44, 0.17), xytext=(0.18, 0.58), **ann)
    a3.annotate('$Q_{\\mathrm{ind}}$', xy=(0.80, 0.42), xytext=(0.66, 0.80), ha='center', **ann)
    a3.annotate('$Q_{\\mathrm{cool}}$', xy=(0.96, 0.69), xytext=(0.92, 0.80), ha='center', **ann)
    for ax in (a2, a3):
        ax.tick_params(labelsize=0.9 * fs)

    al.axis('off')
    handles = [Patch(facecolor=C[k], label=l, lw=0) for k, l in names]
    handles.insert(2, Patch(facecolor=C['graphite'], label='graphite, heated ($Q_{\\mathrm{ind}}$)', lw=0, **hatch_kw))
    al.legend(handles=handles, loc='upper left', ncol=2, frameon=False, fontsize=0.9 * fs,
              handlelength=1.6, handleheight=1.1, columnspacing=1.2, borderaxespad=0)
    fig.savefig(f'{OUT}/regions.pdf')
    plt.close(fig)


PAPER = ['geometry_2d', 'geometry_3d', 'power_plans', 'region_bias', 'cv_results', 'linear_lift', 'regions']
RAW_DATA = {       # figures drawn from files that are not in the repository -> those files
    'geometry': ['PW17_T2D.csv', 'PW17_T3D.csv'], 'geometry_data': ['PW17_T2D.csv', 'PW17_T3D.csv'],
    'geometry_2d': ['PW17_T2D.csv', 'PW17_T3D.csv'], 'geometry_3d': ['PW17_T2D.csv', 'PW17_T3D.csv'],
    'power_plans': [f'PW{i}_Results.csv' for i in range(1, 36)],
}


def drop_without_data(names):
    missing = [n for n in names if not all(os.path.exists(os.path.join(P.DATA, f)) for f in RAW_DATA.get(n, []))]
    if missing:
        print(f'[note] skipped {", ".join(missing)}: needs the COMSOL data, not found in {P.DATA} (set FURNACE_DATA)')
    return [n for n in names if n not in missing]


def main(names):
    unknown = sorted(set(names) - set(WIDTHS))
    if unknown:
        sys.exit(f'unknown figure(s) {unknown}; choose from {sorted(WIDTHS)}')
    names = drop_without_data(names)
    print('Latin Modern Roman:', 'found in the TeX tree' if HAVE_LM else 'NOT found, falling back to ' + SERIF[0])
    if 'geometry' in names:
        paper_style('geometry'); P.fig_geometry()
    if {'geometry_data', 'geometry_2d', 'geometry_3d'} & set(names):
        fig_geometry_data(names)
    if 'power_plans' in names:
        paper_style('power_plans'); P.fig_power()
    if 'cv_results' in names or 'example_run' in names:
        lf_raw, lf_proj, floor = P.reference_levels()
        if 'cv_results' in names:
            paper_style('cv_results'); P.fig_results(lf_raw, floor)
        if 'example_run' in names:
            paper_style('example_run')
            def fix(fig):
                fig.subplots_adjust(wspace=0.42)
                fig.axes[1].set_ylabel('MAE, 3D field (°C)')      # the original label runs into the left title
                legends_below(fig, ncol=2)
            with _hook(fix):
                P.fig_example()
    if 'linear_lift' in names:
        paper_style('linear_lift'); P.fig_linear_lift()
    if 'regions' in names:
        fig_regions()
    if 'region_bias' in names:
        paper_style('region_bias'); fig_region_bias()
    print('wrote', ', '.join(f'{n}.pdf' for n in names if n in WIDTHS), 'to', os.path.relpath(OUT, ROOT))


if __name__ == '__main__':
    main(sys.argv[1:] or PAPER)
