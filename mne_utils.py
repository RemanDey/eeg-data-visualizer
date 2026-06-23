import numpy as np
import logging
import warnings

logger = logging.getLogger(__name__)

_MNE_AVAILABLE = False
try:
    import mne
    _MNE_AVAILABLE = True
except ImportError:
    logger.warning('MNE not installed; MNE features disabled')

if _MNE_AVAILABLE:
    from mne.io import RawArray
    from mne import create_info
    from mne.channels import make_standard_montage
    from mne.time_frequency import psd_array_welch, tfr_array_morlet
    from mne.preprocessing import ICA
    from mne.filter import filter_data, notch_filter
    from mne.bem import make_sphere_model
    from mne import setup_volume_source_space, make_forward_solution, make_ad_hoc_cov
    from mne.minimum_norm import make_inverse_operator, apply_inverse_raw


def is_available():
    return _MNE_AVAILABLE


def df_to_raw(df, ch_names, sfreq):
    if not _MNE_AVAILABLE:
        return None
    data = df[ch_names].values.T * 1e-6
    ch_types = ['eeg'] * len(ch_names)
    info = create_info(ch_names, sfreq, ch_types)
    raw = RawArray(data, info, verbose=False)
    try:
        montage = make_standard_montage('standard_1005')
        raw.set_montage(montage, match_case=False, on_missing='ignore', verbose=False)
    except Exception as e:
        logger.warning(f'Failed to set montage: {e}')
    try:
        raw.set_eeg_reference(projection=True, verbose=False)
    except Exception as e:
        logger.warning(f'Failed to set EEG reference: {e}')
    return raw


def raw_to_df(raw, ch_names):
    data, times = raw.get_data(return_times=True, verbose=False)
    df = {}
    df['time'] = times.tolist()
    for i, ch in enumerate(ch_names):
        df[ch] = (data[i] * 1e6).tolist()
    return df


def filter_mne(raw, l_freq, h_freq):
    if not _MNE_AVAILABLE:
        return None
    raw_copy = raw.copy().filter(
        l_freq=l_freq, h_freq=h_freq, picks='eeg',
        verbose=False
    )
    return raw_copy


def notch_mne(raw, freq, quality=30):
    if not _MNE_AVAILABLE:
        return None
    try:
        raw_copy = raw.copy().notch_filter(
            freq, picks='eeg', method='fir',
            filter_length='auto', phase='zero',
            verbose=False
        )
    except ValueError:
        return None
    return raw_copy


def compute_psd_mne(raw, fmin=0.5, fmax=50):
    if not _MNE_AVAILABLE:
        return None
    try:
        psd = raw.compute_psd(
            method='welch', fmin=fmin, fmax=fmax,
            n_fft=int(raw.info['sfreq']),
            n_per_seg=int(raw.info['sfreq']),
            n_overlap=int(raw.info['sfreq'] // 2),
            picks='eeg', verbose=False
        )
        freqs = psd.freqs
        psd_data = psd.get_data()
        result = {}
        for i, ch in enumerate(psd.ch_names):
            result[ch] = psd_data[i].tolist()
        return {'frequencies': freqs.tolist(), 'psd': result}
    except Exception as e:
        logger.warning(f'MNE PSD failed: {e}')
        return None


def compute_tfr_mne(raw, ch_name, freqs=None, n_cycles=None):
    if not _MNE_AVAILABLE:
        return None
    try:
        if freqs is None:
            freqs = np.arange(2, 50, 2)
        if n_cycles is None:
            n_cycles = freqs / 4.
        ch_idx = raw.ch_names.index(ch_name)
        data = raw.get_data(picks=ch_name, verbose=False)
        sfreq = raw.info['sfreq']
        if data.ndim == 2:
            data = data[np.newaxis, :, :]
        power = tfr_array_morlet(
            data, sfreq=sfreq, freqs=freqs,
            n_cycles=n_cycles, output='power',
            verbose=False
        )
        times = raw.times
        return {
            'channel': ch_name,
            'times': times.tolist(),
            'frequencies': freqs.tolist(),
            'power': power[0].tolist(),
            'method': 'morlet',
        }
    except Exception as e:
        logger.warning(f'MNE TFR failed: {e}')
        return None


def compute_ica(raw, n_components=None):
    if not _MNE_AVAILABLE:
        return None
    try:
        if n_components is None:
            n_components = min(len(raw.ch_names), 8)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            ica = ICA(
                n_components=n_components, method='fastica',
                random_state=42, max_iter=1000, verbose=False
            )
            ica.fit(raw, picks='eeg', verbose=False)
        sources = ica.get_sources(raw)
        src_data = sources.get_data(verbose=False)
        ch_names = raw.ch_names
        explained_var = ica.pca_explained_variance_
        n_chs = len(ch_names)
        try:
            topomaps = ica.get_components()
        except Exception:
            topomaps = np.zeros((n_chs, n_components))
        result = {
            'n_components': n_components,
            'component_variance': explained_var[:n_components].tolist() if explained_var is not None else [],
            'channels': ch_names,
        }
        comps = []
        for idx in range(n_components):
            comp_topo = topomaps[:, idx].tolist() if topomaps is not None else []
            comp_ts = src_data[idx].tolist() if idx < src_data.shape[0] else []
            comps.append({
                'index': idx,
                'name': f'ICA {idx:03d}',
                'variance': float(explained_var[idx]) if explained_var is not None and idx < len(explained_var) else 0,
                'topography': comp_topo,
                'time_series': comp_ts,
            })
        result['components'] = comps
        return result
    except Exception as e:
        logger.warning(f'MNE ICA failed: {e}')
        return None


def apply_ica(raw, exclude_indices):
    if not _MNE_AVAILABLE:
        return None, None
    try:
        n_components = min(len(raw.ch_names), 8)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            ica = ICA(
                n_components=n_components, method='fastica',
                random_state=42, max_iter=1000, verbose=False
            )
            ica.fit(raw, picks='eeg', verbose=False)
        raw_clean = ica.apply(raw, exclude=exclude_indices, verbose=False)
        return raw_clean, ica
    except Exception as e:
        logger.warning(f'MNE ICA apply failed: {e}')
        return None, None


def compute_forward_and_inverse(raw):
    if not _MNE_AVAILABLE:
        return None, None
    try:
        if len(raw.ch_names) < 5:
            logger.warning('Source localization requires at least 5 channels')
            return None, None
        sphere = make_sphere_model(r0=(0., 0., 0.), head_radius=0.09, info=raw.info, verbose=False)

        # Use volume source space avoiding the center where lead fields diverge
        src = setup_volume_source_space(
            sphere=sphere, pos=25, sphere_units='m',
            exclude=0, verbose=False
        )
        # Ensure no sources at the origin
        for s in src:
            rr = s['rr'][s['inuse'] > 0]
            dists = np.linalg.norm(rr, axis=1)
            if np.min(dists) < 0.005:
                logger.warning('Sources too close to origin, increasing spacing')
                src = setup_volume_source_space(
                    sphere=sphere, pos=30, sphere_units='m',
                    exclude=5, verbose=False
                )
                break

        fwd = make_forward_solution(
            raw.info, trans=None, src=src, bem=sphere,
            eeg=True, mindist=10.0, meg=False, verbose=False
        )

        gain = fwd['sol']['data']
        if np.any(np.isnan(gain)) or np.any(np.isinf(gain)):
            logger.warning('Forward gain contains NaN/Inf values')
            return None, None

        cov = make_ad_hoc_cov(raw.info, verbose=False)
        inv = make_inverse_operator(
            raw.info, fwd, cov, loose=0.0, depth=None,
            verbose=False, fixed=True
        )
        return fwd, inv
    except Exception as e:
        logger.warning(f'MNE forward/inverse failed: {e}')
        return None, None


def compute_source_estimate(raw, fwd, inv, tmin=None, tmax=None):
    if not _MNE_AVAILABLE:
        return None
    try:
        stc = apply_inverse_raw(
            raw, inv, lambda2=1.0 / 9.0,
            method='dSPM', pick_ori=None,
            verbose=False
        )
        vertices = stc.vertices
        data = stc.data
        times = stc.times
        if isinstance(vertices, list):
            verts = []
            for hemi_verts in vertices:
                verts.extend(hemi_verts.tolist())
        else:
            verts = vertices.tolist()
        result = {
            'vertices': verts,
            'times': times.tolist(),
            'data': data.tolist(),
            'src_positions': None,
        }
        src = fwd['src']
        positions = []
        for hemi in src:
            if hemi.get('rr') is not None:
                positions.append(hemi['rr'])
        if positions:
            all_pos = np.vstack(positions)
            used_indices = verts
            if used_indices and max(used_indices) < len(all_pos):
                result['src_positions'] = all_pos[used_indices].tolist()
        return result
    except Exception as e:
        logger.warning(f'MNE source estimate failed: {e}')
        return None


def compute_scalp_surface(n_phi=36, n_theta=24):
    rx, ry, rz = 0.08, 0.09, 0.10
    phi = np.linspace(0, 2 * np.pi, n_phi, endpoint=False)
    theta = np.linspace(0, np.pi, n_theta)
    Phi, Theta = np.meshgrid(phi, theta)
    x = rx * np.sin(Theta) * np.cos(Phi)
    y = ry * np.sin(Theta) * np.sin(Phi)
    z = rz * np.cos(Theta)
    vertices = np.column_stack([x.ravel(), y.ravel(), z.ravel()])
    faces = []
    for i in range(n_theta - 1):
        for j in range(n_phi):
            v0 = i * n_phi + j
            v1 = i * n_phi + (j + 1) % n_phi
            v2 = (i + 1) * n_phi + j
            v3 = (i + 1) * n_phi + (j + 1) % n_phi
            faces.append([v0, v2, v1])
            faces.append([v1, v2, v3])
    return {
        'vertices': vertices.tolist(),
        'faces': faces,
    }


def get_electrode_3d_positions(raw):
    montage = raw.get_montage()
    if montage is None:
        return {}
    positions = montage.get_positions()
    ch_pos = positions.get('ch_pos', {})
    result = {}
    for ch_name in raw.ch_names:
        if ch_name in ch_pos:
            pos = ch_pos[ch_name]
            result[ch_name] = {'x': float(pos[0]), 'y': float(pos[1]), 'z': float(pos[2])}
    return result


def interpolate_to_scalp_3d(electrode_positions, channel_values, scalp_vertices):
    if not electrode_positions or not channel_values:
        return [0.0] * len(scalp_vertices)
    from scipy.interpolate import griddata
    elec_pos = np.array([[p['x'], p['y'], p['z']] for p in electrode_positions.values()])
    elec_vals = np.array([channel_values[ch] for ch in electrode_positions.keys()])
    if len(elec_pos) < 4:
        from scipy.spatial import KDTree
        tree = KDTree(elec_pos)
        _, idx = tree.query(scalp_vertices)
        return elec_vals[idx].tolist()
    scalp_verts = np.array(scalp_vertices)
    try:
        grid_vals = griddata(elec_pos, elec_vals, scalp_verts, method='cubic', fill_value=0)
    except Exception:
        grid_vals = griddata(elec_pos, elec_vals, scalp_verts, method='linear', fill_value=0)
    return grid_vals.tolist()
