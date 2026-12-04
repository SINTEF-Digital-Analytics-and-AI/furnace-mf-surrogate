"""
Loading and filtering the COMSOL PW data (data/).

Provides functions to load 2D and 3D temperature data with spatial filtering
capabilities, allowing users to extract specific regions like crucibles,
treatment zone surfaces, etc.
"""

import os
import json
import pandas as pd
import numpy as np

from mf_torch.paths import DATA_DIR


def build_run_config(run_id, seed, tensorflow_version, data, pod, training,
                      latent_dims, hparams_common, params_by_level,
                      pyrometer=None, timestamp_started=None):
    """
    Build the `run_config` dict recorded alongside a training run's saved
    weights (shared by the notebook and `train_progressive_mf.py`, so both
    write the exact same schema instead of two hand-maintained copies that
    can silently drift apart).

    Parameters
    ----------
    run_id : str
    seed : int
    tensorflow_version : str
    data : dict
        e.g. {'n_runs_total', 'train_runs', 'val_runs', 'test_runs',
        'n_train', 'n_val', 'n_test'}.
    pod : dict
        e.g. {'n_POD_3d', 'n_POD_2d', 'n_POD_large'}.
    training : dict
        e.g. {'n_simulations', 'n_epochs_ceiling', 'patience', 'seq_length',
        'seq_freq', 'loss_fn'}.
    latent_dims : dict
        e.g. {'level1', 'level2', 'level3'}.
    hparams_common : dict
    params_by_level : dict
        e.g. {'level1', 'level2', 'level3'}.
    pyrometer : dict or None
        Whether/how the simulated unreliable-pyrometer sensor model (see
        `simulate_unreliable_pyrometer`) fed Level 3 for this run -- e.g.
        {'use_noisy_pyro', 'threshold_C', 'bias_high_C', 'bias_low_base_C',
        'bias_low_slope', 'hold_high_mean_hours', 'hold_low_mean_hours',
        'min_gap_C', 'max_deviation_C', 'noise_seed'}. `None` if this run
        predates the sensor model (or always used the clean signal).
    timestamp_started : str or None
        ISO timestamp; defaults to "now" if not given.

    Returns
    -------
    dict, with an empty 'training_log' list ready to be appended to as
    (simulation, level) entries complete.
    """
    from datetime import datetime
    run_config = {
        'run_id': run_id,
        'timestamp_started': timestamp_started or datetime.now().isoformat(timespec='seconds'),
        'tensorflow_version': tensorflow_version,
        'seed': seed,
        'data': data,
        'pod': pod,
        'training': training,
        'latent_dims': latent_dims,
        'hparams_common': hparams_common,
        'params_by_level': params_by_level,
        'training_log': [],
    }
    if pyrometer is not None:
        run_config['pyrometer'] = pyrometer
    return run_config


def save_run_config(run_config, run_dir):
    """Write `run_config` to `<run_dir>/run_config.json` (indent=2, default=str).
    Safe to call repeatedly (e.g. after every completed (sim, level)) so an
    interrupted run still leaves a valid, complete-so-far record on disk."""
    with open(os.path.join(run_dir, 'run_config.json'), 'w') as f:
        json.dump(run_config, f, indent=2, default=str)


def simulate_unreliable_pyrometer(pyro_true, times, threshold_C=1500.0,
                                   bias_high_C=15.0, bias_low_base_C=60.0, bias_low_slope=0.12,
                                   hold_high_mean_hours=1.0, hold_low_mean_hours=1.5,
                                   min_gap_C=5.0, max_deviation_C=100.0, seed=0):
    """
    Simulate a pyrometer that becomes unreliable above `threshold_C`, cycling
    between two flat plateaus rather than tracking continuously: a "high"
    plateau close to the true value (small bias), and a "low" plateau it
    abruptly drops to (larger, growing bias), each held constant for a
    random dwell time before an abrupt transition to the other -- i.e. drop,
    stick, then jump back up, repeating for as long as the true temperature
    stays above threshold. Below threshold, the reading tracks the true
    value exactly.

    What it actually produces on the PW1-35 data (0.5 h steps, defaults,
    seed 7; checked 2026-10-20): the true pyrometer moves ~84 degC per step
    (median) while above threshold, so a held plateau hits the
    `max_deviation_C` clamp within one or two steps. Of the 889 above-threshold
    readings, 50 % sit exactly at true - 100 degC and 16 % at true - 5 degC
    (`min_gap_C`); the median gap is 99 degC. So the reading is mostly the
    true signal shifted down by a constant 100 degC (it follows the true
    dynamics rather than staying flat), and the 15/60 degC plateau biases
    matter little. Kept as is so earlier noisy-pyrometer results reproduce;
    lower `max_deviation_C` or finer time steps change this. Also: after the
    true value drops below threshold and rises again, the high plateau starts
    at the last below-threshold value, not at true - `bias_high_C`.

    Parameters
    ----------
    pyro_true : ndarray, shape (N_times,)
        True (noise-free) pyrometer temperature for one run, degC.
    times : ndarray, shape (N_times,)
        Time values (hours), used only to convert the `hold_*_mean_hours`
        into a mean number of timesteps (assumes a roughly uniform time grid).
    threshold_C : float
        Temperature above which the sensor becomes unreliable.
    bias_high_C : float
        Bias (degC) below true while on the "just caught up" plateau.
    bias_low_base_C : float
        Minimum bias (degC) below true right after dropping onto the "stuck
        low" plateau.
    bias_low_slope : float
        Extra low-plateau bias per degC of true temperature above `threshold_C`.
    hold_high_mean_hours : float
        Mean dwell time (hours) on the high plateau before the next drop.
    hold_low_mean_hours : float
        Mean dwell time (hours) on the low plateau before the next jump up.
    min_gap_C : float
        Hard floor enforced below the true value at every timestep once
        unreliable, so the reading can never equal or exceed the truth.
    max_deviation_C : float
        Hard ceiling on how far below the true value the reading may ever
        fall -- a plateau held while the true temperature keeps rising would
        otherwise drift arbitrarily far behind, so this pulls it back up to
        `true - max_deviation_C` rather than letting the gap grow unbounded.
    seed : int
        Seed for this run's random dwell-time draws (reproducible per run).

    Returns
    -------
    reading : ndarray, shape (N_times,)
        Simulated (possibly unreliable) pyrometer reading, degC.
    """
    rng = np.random.default_rng(seed)
    dt = float(np.mean(np.diff(times))) if len(times) > 1 else 1.0
    # Geometric distributions over timesteps -> integer dwell times with the
    # requested means, giving the visible flat plateaus between transitions.
    p_high = 1.0 / max(hold_high_mean_hours / dt, 1.0)
    p_low  = 1.0 / max(hold_low_mean_hours / dt, 1.0)

    reading = np.empty_like(pyro_true, dtype=float)
    reading[0] = pyro_true[0]
    state = 'high'  # 'high' = just caught up (small bias); 'low' = dropped (large bias)
    plateau_value = reading[0]
    countdown = rng.geometric(p_high)

    for t in range(1, len(pyro_true)):
        true_t = pyro_true[t]
        if true_t < threshold_C:
            reading[t] = true_t
            state, plateau_value, countdown = 'high', true_t, rng.geometric(p_high)
            continue

        countdown -= 1
        if countdown <= 0:
            # Abrupt transition -- drop onto the low plateau, or jump up onto
            # the high one -- rather than a gradual approach to it.
            if state == 'high':
                state = 'low'
                bias = bias_low_base_C + bias_low_slope * (true_t - threshold_C)
                countdown = rng.geometric(p_low)
            else:
                state = 'high'
                bias = bias_high_C
                countdown = rng.geometric(p_high)
            plateau_value = true_t - bias

        # Re-clamped every step (not just at a transition) so a fast-dropping
        # true temperature (e.g. during cooldown) can still pull a "stuck"
        # plateau down with it, preserving the never-exceeds-truth invariant.
        reading[t] = min(plateau_value, true_t - min_gap_C)
        # ...and the opposite direction: a plateau held while true keeps
        # rising can't lag more than max_deviation_C behind it either.
        reading[t] = max(reading[t], true_t - max_deviation_C)

    return reading



def simulate_unreliable_pyrometer_batch(pyro_true_2d, times, seed=0, **kwargs):
    """
    Apply `simulate_unreliable_pyrometer` independently to every run (row) in
    `pyro_true_2d`, each with its own seed (`seed + run_index`) so results
    are reproducible without every run sharing identical dwell-time draws.

    Parameters
    ----------
    pyro_true_2d : ndarray, shape (N_runs, N_times)
    times : ndarray, shape (N_times,)
    seed : int
        Base seed; run i uses seed `seed + i`, i.e. by position in
        `pyro_true_2d`, so a run's noise changes if the run list changes.
    **kwargs : passed through to `simulate_unreliable_pyrometer`.

    Returns
    -------
    ndarray, shape (N_runs, N_times)
    """
    out = np.empty_like(pyro_true_2d, dtype=float)
    for i in range(pyro_true_2d.shape[0]):
        out[i] = simulate_unreliable_pyrometer(pyro_true_2d[i], times, seed=seed + i, **kwargs)
    return out


def load_temperature_data(run_name, data_type, data_dir=DATA_DIR):
    """
    Load temperature data from CSV files in data format, or from a
    matching .npz (firedrake_port Sec.6 Step 2.5 output) if one is present.
    
    Parameters:
    -----------
    run_name : str
        Run identifier, e.g., 'PW1'
    data_type : str
        'T2D' or 'T3D' for 2D axisymmetric or 3D data
    data_dir : str
        Directory containing the data files
    
    Returns:
    --------
    coords : ndarray
        Spatial coordinates (N, 2) for T2D or (N, 3) for T3D
    T : ndarray
        Temperature data (N, T_steps)
    times : ndarray
        Time values (T_steps,) in hours
    df : pandas.DataFrame or None
        Full dataframe including coordinates and time series -- None when
        loaded from a .npz (Firedrake output has no COMSOL-style header/df,
        just coords/T/times; callers that only use coords/T/times, e.g. the
        POD tooling, need no changes)
    """
    # firedrake_port Sec.6 Step 2.5: model/solver_2d.py's --npz-out writes an
    # {run_name}_{data_type}.npz with exactly this function's own
    # (coords, T, times) contract -- coords in metres, T in degC, times in
    # hours, T shaped (N_nodes, N_times) -- so if one exists alongside the
    # COMSOL CSVs, prefer it with no change needed at any call site.
    npz_filepath = os.path.join(data_dir, f'{run_name}_{data_type}.npz')
    if os.path.exists(npz_filepath):
        with np.load(npz_filepath) as npz:
            coords = npz['coords']
            T = npz['T']
            times = npz['times']
        return coords, T, times, None

    filepath = os.path.join(data_dir, f'{run_name}_{data_type}.csv')
    
    # Read header (9th row, so skip 8)
    with open(filepath, 'r') as f:
        for i in range(8):
            next(f)
        header_line = next(f).lstrip('%').strip()
        columns = [col.strip() for col in header_line.split(',')]
    
    # Load data
    df = pd.read_csv(filepath, skiprows=9, names=columns)
    
    # Extract coordinates
    if data_type == 'T2D':
        r = df['R'].values
        z = df['Z'].values
        coords = np.column_stack([r, z])
    else:  # T3D
        x = df['X'].values
        y = df['Y'].values
        z = df['Z'].values
        coords = np.column_stack([x, y, z])
    
    # Extract temperature time series
    time_columns = [col for col in df.columns if col.startswith(data_type)]
    times = np.array([float(col.split('t=')[1].rstrip(')')) for col in time_columns])
    T = df[time_columns].values  # (N_nodes, N_times)
    
    return coords, T, times, df


def filter_region_2d(coords, T, region_type='all', **kwargs):
    """
    Filter 2D (R-Z) data to specific spatial regions.
    
    Parameters:
    -----------
    coords : ndarray
        Spatial coordinates (N, 2) with R and Z
    T : ndarray
        Temperature data (N, T_steps)
    region_type : str
        Type of region to extract:
        - 'all': all points (no filtering)
        - 'crucible_1': central crucible only
        - 'crucible_2': satellite crucible only
        - 'crucibles': both crucibles
        - 'treatment_zone': treatment zone (r <= 0.75 m)
        - 'treatment_zone_surface': surface region of treatment zone
        - 'custom': custom region with 'r_min', 'r_max', 'z_min', 'z_max'
    **kwargs : dict
        Additional parameters for specific regions
    
    Returns:
    --------
    coords_filt : ndarray
        Filtered coordinates
    T_filt : ndarray
        Filtered temperature data
    mask : ndarray
        Boolean mask for filtering
    """
    r = coords[:, 0]
    z = coords[:, 1]
    z_center_dist = np.abs(z - 0.6) # center z around 0 for easier boundary conditions, since crucibles are centered around z=0.6 m
    eps = 1e-2 # small tolerance for boundary conditions
    
    if region_type == 'all':
        mask = np.ones(len(r), dtype=bool)
    
    elif region_type == 'crucible_1':
        # Central crucible: 0 <= r <= 0.2 m, 0.1 <= z <= 1.1 m
        mask = (r <= 0.2 + eps) & (z_center_dist <= 0.5 + eps)
    
    elif region_type == 'crucible_2':
        # Satellite crucible: 0.3279 <= r <= 0.5521 m, 0.1 <= z <= 1.1 m
        mask = (r >= 0.3279 - eps) & (r <= 0.5521 + eps) & (z_center_dist <= 0.5 + eps)
    
    elif region_type == 'crucibles':
        # Both crucibles
        mask_c1 = (r <= 0.2 + eps) & (z_center_dist <= 0.5 + eps)
        mask_c2 = (r >= 0.3279 - eps) & (r <= 0.5521 + eps) & (z_center_dist <= 0.5 + eps)
        mask = mask_c1 | mask_c2
    
    elif region_type == 'solid_treatment_zone':
        # Treatment zone: 0 <= r <= 0.75 m, 0 <= z <= 1.2 m
        # We add a small tolerance to include points near the boundary,
        # then remove 
        mask = (r <= 0.75 + eps) & (z_center_dist <= 0.6 + eps)
    
    elif region_type == 'crucibles_and_wall':
        # Include crucibles and wall region, but exclude void between them
        # r from 0.75 m to +50 mm or z near 1.2 m (within 50 mm)
        r_surface_thickness = kwargs.get('r_surface_thickness', 0.05)
        z_surface_thickness = kwargs.get('z_surface_thickness', 0.05)
        mask_outer = (r <= 0.75 + r_surface_thickness) & (z_center_dist <= 0.6 + z_surface_thickness)
        mask_inner = ((r <= 0.75 - eps) & (z_center_dist <= 0.6 - eps))
        mask_wall = mask_outer & ~mask_inner
        mask_c1 = (r <= 0.2 + eps) & (z_center_dist <= 0.5 + eps)
        mask_c2 = (r >= 0.3279 - eps) & (r <= 0.5521 + eps) & (z_center_dist <= 0.5 + eps)
        mask = mask_wall | mask_c1 | mask_c2

    
    elif region_type == 'custom':
        # Custom region with explicit bounds
        r_min = kwargs.get('r_min', 0.0)
        r_max = kwargs.get('r_max', 0.75)
        z_min = kwargs.get('z_min', 0.0)
        z_max = kwargs.get('z_max', 1.2)
        mask = (r >= r_min) & (r <= r_max) & (z >= z_min) & (z <= z_max)
    
    else:
        raise ValueError(f"Unknown region_type: {region_type}")
    
    coords_filt = coords[mask]
    T_filt = T[mask]
    
    return coords_filt, T_filt, mask


def filter_region_3d(coords, T, region_type='all', **kwargs):
    """
    Filter 3D (X-Y-Z) data to specific spatial regions.
    
    Parameters:
    -----------
    coords : ndarray
        Spatial coordinates (N, 3) with X, Y, Z
    T : ndarray
        Temperature data (N, T_steps)
    region_type : str
        Type of region to extract:
        - 'all': all points (no filtering)
        - 'crucible_1': central crucible only
        - 'crucible_2': satellite crucible only
        - 'crucibles': both crucibles
        - 'treatment_zone': treatment zone (r <= 0.75 m)
        - 'treatment_zone_surface': surface region of treatment zone
        - 'custom': custom region with spatial bounds
    **kwargs : dict
        Additional parameters for specific regions
    
    Returns:
    --------
    coords_filt : ndarray
        Filtered coordinates
    T_filt : ndarray
        Filtered temperature data
    mask : ndarray
        Boolean mask for filtering
    """
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]
    rho = np.sqrt(x**2 + y**2)  # Cylindrical radius
    z_center_dist = np.abs(z - 0.6) # center z around 0 for easier boundary conditions, since crucibles are centered around z=0.6 m
    eps = 1e-2
    
    if region_type == 'all':
        mask = np.ones(len(x), dtype=bool)
    
    elif region_type == 'crucible_1':
        # Central crucible: rho <= 0.2 m, 0.1 <= z <= 1.1 m
        mask = (rho <= 0.2 + eps) & (z_center_dist <= 0.5 + eps)
    
    elif region_type == 'crucible_2':
        # Satellite crucible: center at (0.44, 0, z), radius 0.2 m
        # Distance from axis (0.44, 0) in XY plane
        dist_from_axis = np.sqrt((x - 0.44)**2 + y**2)
        mask = (dist_from_axis <= 0.2 + eps) & (z_center_dist <= 0.5 + eps)
    
    elif region_type == 'crucibles':
        # Both crucibles
        mask_c1 = (rho <= 0.2 + eps) & (z_center_dist <= 0.5 + eps)
        dist_from_axis = np.sqrt((x - 0.44)**2 + y**2)
        mask_c2 = (dist_from_axis <= 0.2 + eps) & (z_center_dist <= 0.5 + eps)
        mask = mask_c1 | mask_c2
    
    elif region_type == 'treatment_zone':
        # Treatment zone: rho <= 0.75 m, 0 <= z <= 1.2 m
        mask = (rho <= 0.75 + eps) & (z_center_dist <= 0.6 + eps)
    
    elif region_type == 'crucibles_and_wall':
        # Surface region of treatment zone
        rho_surface_thickness = kwargs.get('rho_surface_thickness', 0.05)
        z_surface_thickness = kwargs.get('z_surface_thickness', 0.05)
        mask_outer = (rho <= 0.75 + rho_surface_thickness) & (z_center_dist <= 0.6 + z_surface_thickness)
        mask_inner = (rho <= 0.75 - eps) & (z_center_dist <= 0.6 - eps)
        mask_wall = mask_outer & ~mask_inner
        mask_c1 = (rho <= 0.2 + eps) & (z_center_dist <= 0.5 + eps)
        dist_from_axis = np.sqrt((x - 0.44)**2 + y**2)
        mask_c2 = (dist_from_axis <= 0.2 + eps) & (z_center_dist <= 0.5 + eps)
        mask = mask_wall | mask_c1 | mask_c2
    
    elif region_type == 'custom':
        # Custom region with explicit bounds
        x_min = kwargs.get('x_min', -0.75)
        x_max = kwargs.get('x_max', 0.75)
        y_min = kwargs.get('y_min', -0.75)
        y_max = kwargs.get('y_max', 0.75)
        z_min = kwargs.get('z_min', 0.0)
        z_max = kwargs.get('z_max', 1.2)
        mask = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max) & \
               (z >= z_min) & (z <= z_max)
    
    else:
        raise ValueError(f"Unknown region_type: {region_type}")
    
    coords_filt = coords[mask]
    T_filt = T[mask]
    
    return coords_filt, T_filt, mask


def load_and_filter_2d(run_name, region_type='all', data_dir=DATA_DIR, **kwargs):
    """
    Load and filter 2D temperature data in one step.
    
    Parameters:
    -----------
    run_name : str
        Run identifier, e.g., 'PW1'
    region_type : str
        Type of region to extract (see filter_region_2d)
    data_dir : str
        Directory containing the data files
    **kwargs : dict
        Additional parameters for filtering
    
    Returns:
    --------
    coords_filt : ndarray
        Filtered coordinates
    T_filt : ndarray
        Filtered temperature data
    times : ndarray
        Time values
    mask : ndarray
        Boolean mask used for filtering
    """
    coords, T, times, _ = load_temperature_data(run_name, 'T2D', data_dir)
    coords_filt, T_filt, mask = filter_region_2d(coords, T, region_type, **kwargs)
    
    return coords_filt, T_filt, times, mask


def load_and_filter_3d(run_name, region_type='all', data_dir=DATA_DIR, **kwargs):
    """
    Load and filter 3D temperature data in one step.
    
    Parameters:
    -----------
    run_name : str
        Run identifier, e.g., 'PW1'
    region_type : str
        Type of region to extract (see filter_region_3d)
    data_dir : str
        Directory containing the data files
    **kwargs : dict
        Additional parameters for filtering
    
    Returns:
    --------
    coords_filt : ndarray
        Filtered coordinates
    T_filt : ndarray
        Filtered temperature data
    times : ndarray
        Time values
    mask : ndarray
        Boolean mask used for filtering
    """
    coords, T, times, _ = load_temperature_data(run_name, 'T3D', data_dir)
    coords_filt, T_filt, mask = filter_region_3d(coords, T, region_type, **kwargs)
    
    return coords_filt, T_filt, times, mask


def load_results(run_name, data_dir=DATA_DIR):
    """
    Load results CSV file (power, energy, point measurements).
    
    Parameters:
    -----------
    run_name : str
        Run identifier, e.g., 'PW1'
    data_dir : str
        Directory containing the data files
    
    Returns:
    --------
    df : pandas.DataFrame
        Results dataframe with time-dependent scalars
    times : ndarray
        Time values in hours
    """
    filepath = os.path.join(data_dir, f'{run_name}_Results.csv')
    
    with open(filepath, 'r') as f:
        for i in range(4):
            next(f)
        header_line = next(f).lstrip('%').strip()
        columns = [col.strip() for col in header_line.split(',')]
    
    df = pd.read_csv(filepath, skiprows=5, names=columns)
    times = df['Time (h)'].values
    
    return df, times


# Example usage:
if __name__ == '__main__':
    # Load crucible data
    coords_c1_2d, T_c1_2d, times, _ = load_and_filter_2d('PW1', region_type='crucible_1')
    print(f"Crucible 1 (2D): {T_c1_2d.shape[0]} spatial points, {T_c1_2d.shape[1]} time steps")
    
    # Load crucibles + wall surface
    coords_tz_2d, T_tz_2d, times, _ = load_and_filter_2d('PW1', region_type='crucibles_and_wall')
    print(f"Crucibles and wall (2D): {T_tz_2d.shape[0]} spatial points")
    
    # Load custom region
    coords_custom, T_custom, times, _ = load_and_filter_2d('PW1', region_type='custom', r_min=0.0, r_max=0.5, z_min=0.0, z_max=0.8)
    print(f"Custom region (2D): {T_custom.shape[0]} spatial points")
