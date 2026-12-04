"""Plotting functions and reference levels used by make_paper_figures.py (first written for the MORe 2026 poster).

Reads only data/, the 5-fold CV runs in results/mf_compare/ (results.pkl) and the
summary CSVs of the linear-lift studies in results/ (fig_linear_lift);
torch is NOT needed (torch objects in the pickles are stubbed out).

    python analysis/figures.py        # from the repository root
"""
import glob, os, pickle, sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'figures')       # make_paper_figures.py sets its own OUT
sys.path.insert(0, ROOT)
from mf_torch.paths import DATA_DIR as DATA  # noqa: E402
RES = os.path.join(ROOT, 'results', 'mf_compare')
os.makedirs(OUT, exist_ok=True)

def _register_tex_carlito():
    """Make the Carlito font (the poster's body font) available to matplotlib.

    The LaTeX `carlito` package ships the .ttf files inside the TeX tree, where matplotlib
    does not look. Ask kpsewhich for them and register them, so the figures use the same
    font as the poster on any machine with that LaTeX package. Silent no-op otherwise
    (a system-wide Carlito, if installed, is found by matplotlib anyway)."""
    import shutil, subprocess
    from matplotlib import font_manager
    if not shutil.which('kpsewhich'):
        return
    for style in ('Regular', 'Bold', 'Italic', 'BoldItalic'):
        try:
            path = subprocess.run(['kpsewhich', f'Carlito-{style}.ttf'], capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return
        if path:
            font_manager.fontManager.addfont(path)


_register_tex_carlito()

# Text size in the figures. They are drawn at ~7-10 in and scaled up on the poster, so FS
# sets how large their text is next to the poster's (FS = 1: 13 pt labels).
FS = float(os.environ.get('POSTER_FIG_FS', 1.4))
C_MF, C_PROG, C_LF, C_REF, C_TRUE = '#1B5E9A', '#2BA39A', '#E0742B', '#8C8C8C', '#222222'
CMAP = 'inferno'
plt.rcParams.update({'font.family': ['Carlito', 'DejaVu Sans'], 'mathtext.fontset': 'custom',
                     'mathtext.rm': 'Carlito', 'mathtext.it': 'Carlito:italic',
                     'font.size': 13 * FS, 'axes.titlesize': 14 * FS, 'axes.labelsize': 13 * FS,
                     'legend.fontsize': 12 * FS, 'xtick.labelsize': 12 * FS, 'ytick.labelsize': 12 * FS,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#555555', 'axes.grid': False,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03})


class _Stub:
    def __init__(self, *a, **k): pass
    def __setstate__(self, s): pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod.startswith('torch') or mod.startswith('mf_torch'):
            return _Stub
        return super().find_class(mod, name)


def load_pkl(path):
    with open(path, 'rb') as f:
        return _Unpickler(f).load()


def cv_runs(tag):
    return [load_pkl(d + '/results.pkl') for d in sorted(glob.glob(f'{RES}/run_*_{tag}_f[0-4]'))]


def read_field(run, dim):
    df = pd.read_csv(f'{DATA}/{run.upper()}_T{dim}D.csv', comment='%', header=None)
    v = df.values
    return v[:, :dim], v[:, dim:]                 # coords, T (nodes, times)


def read_results(run):
    fp = f'{DATA}/{run.upper()}_Results.csv'
    with open(fp, encoding='utf-8') as f:
        for _ in range(4):
            next(f)
        cols = [c.strip() for c in next(f).lstrip('%').split(',')]
    return pd.read_csv(fp, skiprows=5, names=cols)


def nearest(src, dst, chunk=2000):
    """Index of the nearest src point for every dst point (brute force, no scipy)."""
    out = np.empty(len(dst), dtype=int)
    for i in range(0, len(dst), chunk):
        d = ((dst[i:i + chunk, None, :] - src[None, :, :]) ** 2).sum(-1)
        out[i:i + chunk] = d.argmin(1)
    return out


# --------------------------------------------------------------------------
def fig_geometry(run='pw17', t_h=7.0, z_slice=0.6):
    """2D axisymmetric field, 3D horizontal slice, and 3D minus 2D rotated to 3D."""
    import matplotlib.tri as mtri
    c2, T2 = read_field(run, 2)
    c3, T3 = read_field(run, 3)
    ti = int(round(t_h / 0.5))
    rz = np.column_stack([np.hypot(c3[:, 0], c3[:, 1]), c3[:, 2]])
    D = T3[:, ti] - T2[nearest(c2, rz), ti]
    m = np.abs(c3[:, 2] - z_slice) < 0.03
    vmax = max(T2[:, ti].max(), T3[:, ti].max())

    fig = plt.figure(figsize=(9.6, 3.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.62, 1, 1], wspace=0.55)
    ax = [fig.add_subplot(gs[i]) for i in range(3)]
    ax[0].tripcolor(mtri.Triangulation(c2[:, 0], c2[:, 1]), T2[:, ti], shading='gouraud',
                    cmap=CMAP, vmin=0, vmax=vmax, rasterized=True)
    ax[0].axhline(z_slice, color='white', lw=1.5, ls='--')
    ax[0].set(xlabel='$r$ (m)', ylabel='$z$ (m)', title='LF: 2D')
    tri = mtri.Triangulation(c3[m, 0], c3[m, 1])
    ax[1].tripcolor(tri, T3[m, ti], shading='gouraud', cmap=CMAP, vmin=0, vmax=vmax,
                    rasterized=True)
    ax[1].set(xlabel='$x$ (m)', ylabel='$y$ (m)', title=f'HF: 3D, $z$ = {z_slice} m')
    v = np.abs(D[m]).max()
    b = ax[2].tripcolor(tri, D[m], shading='gouraud', cmap='RdBu_r', vmin=-v, vmax=v,
                        rasterized=True)
    ax[2].set(xlabel='$x$ (m)', title='HF $-$ rotated 2D')
    for x in ax:
        x.set_aspect('equal')
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, vmax), cmap=CMAP),
                      ax=ax[:2], shrink=0.85, pad=0.03)
    cb.set_label('$T$ (°C)')
    cb2 = fig.colorbar(b, ax=ax[2], shrink=0.85, pad=0.03, ticks=np.linspace(-1000, 1000, 5))
    cb2.set_label('$\\Delta T$ (°C)')
    fig.savefig(f'{OUT}/geometry.pdf', dpi=300)
    plt.close(fig)


def fig_power():
    """Power plans of all 35 runs as a heat map: one row per run, regular (PW1-15) on top."""
    P, t = [], None
    for i in range(1, 36):
        df = read_results(f'pw{i}')
        t = df['Time (h)'].values
        P.append(df['Power 3D (kW)'].values / 1e3)
    P = np.array(P)
    keep = t <= 18.0                                  # heating is off in every run after 16 h
    fig, ax = plt.subplots(figsize=(5.2, 4.1))
    dt = t[1] - t[0]
    # viridis: zero power is dark, so 'off' stands out against the white background
    im = ax.imshow(P[:, keep], aspect='auto', cmap='cividis', vmin=0, vmax=P.max(),
                   extent=(t[keep][0] - dt / 2, t[keep][-1] + dt / 2, 35.5, 0.5),
                   interpolation='nearest')
    for y in np.arange(1.5, 35, 1.0):                 # thin gaps so single runs stay apart
        ax.axhline(y, color='white', lw=0.5)
    ax.axhline(15.5, color='white', lw=4)
    ax.set_yticks([8, 25.5], ['regular\n1–15', 'irregular\n16–35'])
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('time (h)')
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.04, shrink=0.9)
    cb.set_label('power (MW)')
    cb.outline.set_visible(False)
    fig.savefig(f'{OUT}/power_plans.pdf')
    plt.close(fig)


def _pooled_mae(tag, model):
    per_run = {}
    for d in sorted(glob.glob(f'{RES}/run_*_{tag}_f[0-4]')):
        import json
        m = json.load(open(d + '/metrics.json'))
        per_run.update(m[model]['ensemble_mean']['mae_per_run_C'])
    assert len(per_run) == 35, (tag, model, len(per_run))
    return np.array(list(per_run.values()))


def lf_lifted(run, coords_3d):
    """2D LF field of `run` mapped to the given 3D nodes (nearest neighbour in (rho, z)),
    the same lifting as mf_torch.data but WITHOUT projecting on the HF POD basis."""
    c2, T2 = read_field(run, 2)
    rz = np.column_stack([np.hypot(coords_3d[:, 0], coords_3d[:, 1]), coords_3d[:, 2]])
    return T2[nearest(c2, rz)]


def reference_levels():
    """Cached in results/paper_reference_levels.json (written by analysis/make_numbers.py) when the
    results.pkl files of the base_2d_all CV runs are not present; otherwise computed as below."""
    if not glob.glob(f'{RES}/run_*_base_2d_all_f[0-4]/results.pkl'):
        import json
        c = json.load(open(os.path.join(ROOT, 'results', 'paper_reference_levels.json')))
        return c['rot_raw'], c['rot_proj16'], c['floor16']
    return _reference_levels()


def _reference_levels():
    """Pooled over the 35 CV test runs: MAE of the LF field lifted to 3D (raw and projected
    on the 16 HF POD modes) and of the HF POD projection (truncation floor)."""
    raw, proj, floor = [], [], []
    for r in cv_runs('base_2d_all'):
        P, T = r['POM_3d'], r['T_3d_test']
        rec = lambda c: np.einsum('ip,kjp->ijk', P, c)
        proj.append(np.abs(rec(r['lf_on_hf_pod']['test']) - T).mean((0, 1)))
        floor.append(np.abs(rec(r['hf_pod']['test']) - T).mean((0, 1)))
        for k, name in enumerate(r['runs']['test']):
            raw.append(np.abs(lf_lifted(name, r['coords_3d'])[:, :T.shape[1]] - T[:, :, k]).mean())
    return np.mean(raw), np.concatenate(proj).mean(), np.concatenate(floor).mean()


def fig_results(lf, floor):
    """Pooled 5-fold CV test MAE per input set, baseline vs progressive."""
    rows = [  # label, baseline (tag, model), progressive (tag, model)
        ('2D + net energy + pyrometer', ('base_2d_all', 'baseline'), ('prog_2d_first', 'progressive_L2')),
        ('2D + net energy',             ('base_2d_net', 'baseline'), ('prog_2d_first', 'progressive_L1')),
        ('2D only',                     ('base_2d', 'baseline'),     ('prog_2d_first', 'progressive_L0')),
        ('net energy + pyrometer',      ('base_net_pyro', 'baseline'), ('prog_avail', 'progressive_L1')),
        ('net energy only',             ('base_net', 'baseline'),    ('prog_avail', 'progressive_L0')),
    ]
    ys = [5.4, 4.4, 3.4, 1.4, 0.4]
    fig, ax = plt.subplots(figsize=(8.55, 4.5))
    h = 0.38
    rng = np.random.default_rng(0)
    for i, (lab, b, p) in enumerate(rows):
        y = ys[i]
        for dy, (tag, model), col, name in [(h / 2, b, C_MF, 'MF-POD'),
                                            (-h / 2, p, C_PROG, 'progressive MF')]:
            v = _pooled_mae(tag, model)
            ax.barh(y + dy, v.mean(), height=h * 0.88, color=col, label=name if i == 0 else None,
                    zorder=2)
            jit = (rng.random(v.size) - 0.5) * h * 0.5
            ax.scatter(v, y + dy + jit, s=8, color='white', edgecolor=col, lw=0.7, zorder=3)
            ax.text(v.max() * 1.12, y + dy, f'{v.mean():.2f}' if v.mean() < 5 else f'{v.mean():.1f}',
                    va='center', fontsize=10.5 * FS, color='#222222')
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis='y', length=0)
    for yy, txt in [(6.05, 'with 2D LF input'), (2.05, 'without 2D LF input')]:
        ax.text(0.0, yy, txt, transform=ax.get_yaxis_transform(), ha='right', va='center',
                fontweight='bold', fontsize=13 * FS)
    for x, col, txt in [(floor, C_REF, f'POD projection (16 modes)\n{floor:.2f} °C'),
                        (lf, C_LF, f'2D rotated to 3D\n{lf:.0f} °C')]:
        ax.axvline(x, color=col, ls='--', lw=1.5, zorder=1)
        ax.text(x, 6.35, txt, ha='center', va='bottom', color='#444444', fontsize=11.5 * FS)
    ax.set_xscale('log')
    ax.set_xlim(0.6, 300)
    ax.set_ylim(-0.2, 6.3)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('test MAE over the 3D field (°C), log scale')
    ax.legend(frameon=False, loc='center left', bbox_to_anchor=(0.5, 0.42))
    fig.savefig(f'{OUT}/cv_results.pdf')
    plt.close(fig)
    for lab, b, p in rows:
        print(f'  {lab:30s} baseline {_pooled_mae(*b).mean():6.2f}  progressive {_pooled_mae(*p).mean():6.2f}')


def fig_example():
    """Probe time series and error over time for the median irregular test run."""
    runs = cv_runs('base_2d_all')
    allv = []
    for r in runs:
        P, T = r['POM_3d'], r['T_3d_test']
        pred = np.einsum('ip,kjp->ijk', P, r['preds']['baseline']['test'].mean(0))
        for k, name in enumerate(r['runs']['test']):
            if int(name[2:]) > 15:
                allv.append((np.abs(pred[:, :, k] - T[:, :, k]).mean(), name))
    allv.sort()
    mae, name = allv[len(allv) // 2]
    r = next(r for r in runs if name in r['runs']['test'])
    k = r['runs']['test'].index(name)
    P, T, t = r['POM_3d'], r['T_3d_test'][:, :, k], r['times']
    T_mf = P @ r['preds']['baseline']['test'].mean(0)[k].T
    T_pf = P @ r['hf_pod']['test'][k].T
    c3 = r['coords_3d']
    T_lf = lf_lifted(name, c3)[:, :len(t)]
    probe = np.argmin(((c3 - np.array([0.44, 0.0, 0.6])) ** 2).sum(1))

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={'wspace': 0.3})
    ax[0].plot(t, T[probe], color=C_TRUE, lw=3.5, label='HF 3D (truth)')
    ax[0].plot(t, T_lf[probe], color=C_LF, lw=2, ls='--', label='2D rotated to 3D')
    ax[0].plot(t, T_mf[probe], color=C_MF, lw=2, label='MF-POD surrogate')
    ax[0].set(xlabel='time (h)', ylabel='$T$ (°C)', xlim=(0, 30),
              title='centre of the off-axis crucible')
    ax[0].legend(frameon=False, loc='lower right')
    for y, col, lab in [(np.abs(T_lf - T).mean(0), C_LF, '2D rotated to 3D'),
                        (np.abs(T_mf - T).mean(0), C_MF, 'MF-POD surrogate'),
                        (np.abs(T_pf - T).mean(0), C_REF, 'POD projection (16 modes)')]:
        ax[1].plot(t, y, color=col, lw=2, label=lab)
    ax[1].set(yscale='log', xlabel='time (h)', ylabel='MAE over the 3D field (°C)', xlim=(0, 30),
              ylim=(0.05, 2000), title='error over time')
    ax[1].legend(frameon=False, loc='upper right', ncol=1)
    fig.savefig(f'{OUT}/example_run.pdf')
    plt.close(fig)
    print(f'example run {name.upper()} (median irregular test run), MAE {mae:.2f} °C; '
          f'probe {c3[probe]}; LF MAE {np.abs(T_lf - T).mean():.1f}')


C_LIN = '#7B2D8E'   # linear lift (purple, matches cLIN in the poster)
C_LIN_NN = '#6B8E23'   # MF-POD on the linear lift (olive green, matches cLIN_NN in the poster)


def fig_linear_lift():
    """Linear lift vs. the LSTM surrogates: (a) test MAE vs. number of HF POD modes,
    (b) test MAE vs. number of 3D training runs at 48 modes.
    MF-POD on the rotated 2D field: results/pod_sweep_cv_l20 (L2 0, up to 15000 epochs; 2026-10-27), which
    replaces results/pod_sweep (L2 1e-6, 2000 epochs: over-regularised). Panel (b): its 5/10-run points come
    from results/pod_sweep_ntrain_l20 when present, else the MF-POD curve is left out of panel (b).
    The linear lift alone (16 h history, 64 2D modes) and the POD floor are the reference rows of the same
    runs; MF-POD on the lift: results/pod_sweep_cv_l20_B (16, 32 modes) and pod_sweep_cv_l20 (48).
    Panel (b) also reads results/lin_lift_ntrain (the validation-tuned lift at every size, including 22 runs)
    and results/pod_sweep_ntrain_l20_B (MF-POD on that lift)."""
    R = os.path.join(ROOT, 'results')
    cv = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/pod_sweep_cv_l20/by_run_pod*_f*.csv')])
    mfpod = cv[cv.model.str.startswith('A:')].groupby('modes')['mae'].mean()
    # MF-POD on the lift (B) with L2 0: 48 modes from pod_sweep_cv_l20, 16/32 from pod_sweep_cv_l20_B
    cvb = pd.concat([cv] + [pd.read_csv(f) for f in glob.glob(f'{R}/pod_sweep_cv_l20_B/by_run_pod*_f*.csv')])
    onlift = cvb[cvb.model.str.startswith('B:')].groupby('modes')['mae'].mean()
    lift = cv[cv.model.str.startswith('ref:')].groupby(['modes', 'model'])['mae'].mean()   # lift alone, POD floor
    modes = [16, 32, 48]
    series = [  # label, values, colour, style
        ('MF-POD on the rotated 2D field', [mfpod[m] for m in modes], C_MF, '-o'),
        ('linear lift alone', [lift[m, 'ref: linear lift alone'] for m in modes], C_LIN, '-s'),
        ('MF-POD on the linear lift', [onlift[m] for m in modes], C_LIN_NN, '--^'),
        ('POD projection (best possible)', [lift[m, 'ref: POD floor'] for m in modes], C_REF, ':'),
    ]
    # training-size study at 48 modes, one setup at every size: the lift configuration and ridge chosen
    # on the validation runs (lin_lift_ntrain, 'tuned'), and 5-member LSTM ensembles on that lift
    # (pod_sweep_ntrain, which also holds the 22-run point). Panel (a) uses the fixed 16 h lift and
    # 10-member ensembles, so its 22-run values differ slightly.
    nt = pd.read_csv(f'{R}/lin_lift_ntrain/summary.csv')
    nt = nt[nt.hf_modes == 48].set_index(['config', 'n_train'])['test_mae']
    n_runs = [5, 10, 22]
    series_n = []
    nl_files = glob.glob(f'{R}/pod_sweep_ntrain_l20/by_run_pod48_f*_n*.csv')
    if nl_files:
        nl = pd.concat([pd.read_csv(f) for f in nl_files])
        nl = nl[nl.model.str.startswith('A:')].groupby('n_train')['mae'].mean()
        if all(n in nl.index for n in (5, 10)):
            series_n.append(('MF-POD on the rotated 2D field', [nl[5], nl[10], mfpod[48]], C_MF, '-o'))
    nb_files = glob.glob(f'{R}/pod_sweep_ntrain_l20_B/by_run_pod48_f*_n*.csv')
    nb = (pd.concat([pd.read_csv(f) for f in nb_files]).query('model.str.startswith("B:")', engine='python')
          .groupby('n_train')['mae'].mean() if nb_files else pd.Series(dtype=float))
    onlift_n = [nb[5], nb[10], onlift[48]]
    series_n += [
        ('linear lift alone', [nt['tuned', n] for n in n_runs], C_LIN, '-s'),
        ('MF-POD on the linear lift', onlift_n, C_LIN_NN, '--^'),
        ('POD projection (best possible)', [nt['POD floor', n] for n in n_runs], C_REF, ':'),
    ]

    fig, ax = plt.subplots(1, 2, figsize=(10.8, 3.05), gridspec_kw={'wspace': 0.24})
    for a, xs, ser, xl, title in [(ax[0], modes, series, '3D POD modes', '22 training runs'),
                                  (ax[1], n_runs, series_n, '3D training runs', '48 modes')]:
        for lab, ys, col, st in ser:
            a.plot(xs, ys, st, color=col, lw=2.2, ms=7, label=lab, zorder=3)
            if not lab.startswith('MF-POD on the linear'):   # its number sits on top of the lift's
                a.annotate(f'{ys[-1]:.2f}', (xs[-1], ys[-1]), xytext=(6, 0), textcoords='offset points',
                           va='center', fontsize=11.5 * FS, color=col)
        a.set(yscale='log', xlabel=xl, xticks=xs, ylim=(0.03, 4), title=title)
        a.set_xlim(xs[0] - 0.08 * (xs[-1] - xs[0]), xs[-1] + 0.22 * (xs[-1] - xs[0]))
        a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        a.grid(axis='y', color='#dddddd', lw=0.8, zorder=0)
    ax[0].set_ylabel('test MAE (°C)')
    fig.canvas.draw()   # legend just below the lowest x label, whatever the font size
    y0 = min(a.get_tightbbox().transformed(fig.transFigure.inverted()).y0 for a in ax)
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc='upper center', ncol=2,
               bbox_to_anchor=(0.5, y0 - 0.02), fontsize=11.5 * FS, columnspacing=1.5, handlelength=2.2)
    fig.savefig(f'{OUT}/linear_lift.pdf')
    plt.close(fig)
    for lab, ys, _, _ in series:
        print(f'  {lab:36s} ' + '  '.join(f'{v:.3f}' for v in ys))
    for lab, ys, _, _ in series_n:
        print(f'  {lab:36s} ' + '  '.join(f'{v:.3f}' for v in ys))


if __name__ == '__main__':
    fig_geometry()
    fig_power()
    lf_raw, lf_proj, floor = reference_levels()
    print(f'2D rotated to 3D: {lf_raw:.1f} °C (raw), {lf_proj:.1f} °C (on 16 HF POD modes); '
          f'POD floor {floor:.3f} °C')
    fig_results(lf_raw, floor)
    fig_example()
    fig_linear_lift()
