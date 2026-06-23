import os
import json
import time
import uuid
import numpy as np
import pandas as pd
from flask import (
    Flask, jsonify, render_template, request, session, Response,
    stream_with_context
)
from scipy import signal
from scipy import stats as scipy_stats
from scipy.interpolate import griddata

from mne_utils import (
    is_available as mne_available,
    df_to_raw, raw_to_df, filter_mne, notch_mne,
    compute_psd_mne, compute_tfr_mne,
    compute_ica, apply_ica,
    compute_forward_and_inverse, compute_source_estimate,
    compute_scalp_surface, get_electrode_3d_positions,
    interpolate_to_scalp_3d,
)

app = Flask(__name__)
app.secret_key = 'eeg-viz-secret-change-in-production'
app.config['DEBUG'] = True
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

CHANNELS = [
    'Fp1', 'Fp2', 'F3', 'F4', 'Fz', 'F1', 'F2',
    'F7', 'F8', 'FCz',
    'C3', 'C4', 'Cz', 'C1', 'C2', 'CPz',
    'T7', 'T8',
    'P3', 'P4', 'Pz', 'P1', 'P2',
    'P7', 'P8',
    'O1', 'O2', 'Oz',
    'AF3', 'AF4',
    'PO3', 'PO4',
]

ELECTRODE_POS = {
    'Fp1': (-1.2, 1.4), 'Fp2': (1.2, 1.4),
    'F3': (-1, 1), 'F4': (1, 1), 'Fz': (0, 1.1),
    'F7': (-1.5, 0.7), 'F8': (1.5, 0.7),
    'C3': (-1, 0), 'C4': (1, 0), 'Cz': (0, 0),
    'P3': (-1, -1), 'P4': (1, -1), 'Pz': (0, -1.1),
    'O1': (-0.8, -1.5), 'O2': (0.8, -1.5), 'Oz': (0, -1.6),
    'T7': (-1.6, 0), 'T8': (1.6, 0),
    'P7': (-1.5, -0.7), 'P8': (1.5, -0.7),
    'F1': (-0.5, 1.1), 'F2': (0.5, 1.1),
    'C1': (-0.5, 0.4), 'C2': (0.5, 0.4),
    'P1': (-0.5, -0.4), 'P2': (0.5, -0.4),
    'FCz': (0, 0.5), 'CPz': (0, -0.5),
    'AF3': (-0.8, 1.3), 'AF4': (0.8, 1.3),
    'PO3': (-0.5, -1.3), 'PO4': (0.5, -1.3),
}

FS = 100
DURATION = 10
N_SAMPLES = FS * DURATION

# Cache for expensive MNE computations, keyed by session file
_mne_cache = {}

BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 50),
}


# ── Data source ────────────────────────────────────────────────────────────

def get_eeg_dataframe(file_key='current_file'):
    if file_key in session:
        path = os.path.join(app.config['UPLOAD_FOLDER'], session[file_key])
        if os.path.exists(path):
            df = pd.read_csv(path)
            if 'time' not in df.columns:
                df.insert(0, 'time', np.linspace(0, DURATION, len(df), endpoint=False))
            return df
    return _mock_df()


def _mock_df(seed=42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, DURATION, N_SAMPLES, endpoint=False)
    df = pd.DataFrame({'time': t})

    REGIONS = {
        'frontal':  {'channels': ['Fp1','Fp2','F3','F4','Fz','F1','F2','AF3','AF4','FCz'], 'alpha': 3, 'beta': 10, 'theta': 4, 'delta': 1},
        'occipital':{'channels': ['O1','O2','Oz','PO3','PO4'],                      'alpha': 14, 'beta': 3, 'theta': 2, 'delta': 1},
        'central':  {'channels': ['C3','C4','Cz','C1','C2','CPz'],                  'alpha': 6, 'beta': 6, 'theta': 2, 'delta': 1},
        'temporal': {'channels': ['T7','T8','F7','F8','P7','P8'],                   'alpha': 4, 'beta': 5, 'theta': 3, 'delta': 1},
        'parietal': {'channels': ['P3','P4','Pz','P1','P2'],                         'alpha': 9, 'beta': 5, 'theta': 2, 'delta': 1},
    }

    # Generate base signals with per-channel frequency variation
    base = {}
    for ch in CHANNELS:
        ch_alpha_freq = 8 + rng.uniform(0, 5)
        ch_beta_freq = 13 + rng.uniform(0, 12)
        ch_theta_freq = 4 + rng.uniform(0, 3)
        ch_delta_freq = 0.5 + rng.uniform(0, 2)

        region = None
        for r, info in REGIONS.items():
            if ch in info['channels']:
                region = info
                break
        if region is None:
            amp_a, amp_b, amp_t, amp_d = 5, 5, 2, 1
        else:
            amp_a, amp_b, amp_t, amp_d = region['alpha'], region['beta'], region['theta'], region['delta']

        sig = (amp_a * np.sin(2 * np.pi * ch_alpha_freq * t) +
               amp_b * np.sin(2 * np.pi * ch_beta_freq * t) +
               amp_t * np.sin(2 * np.pi * ch_theta_freq * t) +
               amp_d * np.sin(2 * np.pi * ch_delta_freq * t) +
               rng.normal(0, 1.5, len(t)))
        base[ch] = sig

    # Add spatial correlation: blend each channel with nearest neighbors
    pos_list = [(ch,) for ch in CHANNELS]
    for i, ch in enumerate(CHANNELS):
        if ch not in ELECTRODE_POS:
            continue
        xi, yi = ELECTRODE_POS[ch]
        neighbors = []
        for j, other in enumerate(CHANNELS):
            if other == ch or other not in ELECTRODE_POS:
                continue
            xj, yj = ELECTRODE_POS[other]
            dist = np.hypot(xi - xj, yi - yj)
            if dist < 1.5:
                neighbors.append((other, dist))
        if neighbors:
            total_inv = sum(1 / (d + 0.1) for _, d in neighbors)
            blended = base[ch] * 0.7
            for other, dist in neighbors:
                weight = 0.3 * (1 / (dist + 0.1)) / total_inv
                blended += weight * base[other]
            df[ch] = blended.tolist()
        else:
            df[ch] = base[ch].tolist()

    # Synthesize occasional artifacts on frontal channels
    for ch in ['Fp1', 'Fp2', 'F3', 'F4', 'F7', 'F8']:
        idx = rng.integers(50, N_SAMPLES - 60)
        w = rng.integers(5, 20)
        vals = df[ch]
        artifact = rng.normal(60, 15, w).tolist()
        for k in range(w):
            if idx + k < len(vals):
                vals[idx + k] = (vals[idx + k] + artifact[k])
        df[ch] = vals

    return df


def get_data_channels(df):
    exclude = {'time', 'Time', 'timestamp', 'Timestamp', 't'}
    return [c for c in df.columns if c not in exclude]


def _synthesize_artifact(df, ch='F3'):
    y = df[ch].values.copy()
    rng = np.random.default_rng(99)
    for _ in range(3):
        pos = rng.integers(50, len(y) - 60)
        width = rng.integers(10, 30)
        y[pos:pos + width] += rng.normal(60, 15, width)
    return y


def _get_raw(file_key='current_file'):
    if not mne_available():
        return None, None, None
    df = get_eeg_dataframe(file_key)
    chs = get_data_channels(df)
    if not chs:
        return None, None, None
    t = df['time'].values
    dt = t[1] - t[0]
    sfreq = 1.0 / dt
    raw = df_to_raw(df, chs, sfreq)
    return raw, chs, sfreq


def _clear_mne_cache():
    _mne_cache.clear()


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('dashboard.html')


@app.route('/analysis')
def analysis():
    return render_template('analysis.html')


# ── Raw data ───────────────────────────────────────────────────────────────

@app.route('/api/eeg-data')
def eeg_data():
    df = get_eeg_dataframe()
    chs = get_data_channels(df)
    payload = {'time': df['time'].tolist()}
    for c in chs:
        payload[c] = df[c].tolist()
    payload['artifacts'] = _detect_artifacts(df, chs)
    return jsonify(payload)


# ── Upload ─────────────────────────────────────────────────────────────────

@app.route('/api/upload', methods=['POST'])
def upload_file():
    f = request.files.get('file')
    if not f or not f.filename.endswith('.csv'):
        return jsonify({'success': False, 'error': 'CSV file required'}), 400
    name = f'{uuid.uuid4().hex}.csv'
    f.save(os.path.join(app.config['UPLOAD_FOLDER'], name))
    session['current_file'] = name
    session.pop('compare_file', None)
    _clear_mne_cache()
    return jsonify({'success': True, 'filename': name})


@app.route('/api/upload/compare', methods=['POST'])
def upload_compare():
    f = request.files.get('file')
    if not f or not f.filename.endswith('.csv'):
        return jsonify({'success': False, 'error': 'CSV file required'}), 400
    name = f'{uuid.uuid4().hex}.csv'
    f.save(os.path.join(app.config['UPLOAD_FOLDER'], name))
    session['compare_file'] = name
    return jsonify({'success': True, 'filename': name})


@app.route('/api/upload/clear', methods=['DELETE'])
def clear_uploads():
    for key in ('current_file', 'compare_file'):
        if key in session:
            path = os.path.join(app.config['UPLOAD_FOLDER'], session[key])
            if os.path.exists(path):
                os.remove(path)
            session.pop(key, None)
    return jsonify({'success': True})


@app.route('/api/session/files')
def session_files():
    return jsonify({
        'current': session.get('current_file'),
        'compare': session.get('compare_file'),
    })


# ── Metadata ───────────────────────────────────────────────────────────────

@app.route('/api/metadata', methods=['GET', 'POST'])
def metadata():
    if request.method == 'POST':
        session['metadata'] = request.get_json()
        return jsonify({'success': True})
    return jsonify(session.get('metadata', {
        'subject_id': '',
        'date': '',
        'condition': '',
        'notes': '',
    }))


# ── Analysis ───────────────────────────────────────────────────────────────

@app.route('/api/eeg-analysis')
def eeg_analysis():
    df = get_eeg_dataframe()
    chs = get_data_channels(df)
    t = df['time'].values
    dt = t[1] - t[0]
    n = len(t)

    stats = {}
    for c in chs:
        y = df[c].values
        y_pos = np.abs(y) + 1e-12
        zc = int(np.sum(np.diff(np.signbit(y))))
        stats[c] = {
            'mean': float(np.mean(y)),
            'std': float(np.std(y)),
            'min': float(np.min(y)),
            'max': float(np.max(y)),
            'ptp': float(np.ptp(y)),
            'rms': float(np.sqrt(np.mean(y ** 2))),
            'skew': float(scipy_stats.skew(y)),
            'kurtosis': float(scipy_stats.kurtosis(y)),
            'zero_crossings': zc,
            'entropy': float(scipy_stats.entropy(y_pos)),
        }

    freqs = np.fft.rfftfreq(n, dt)
    psd = {}
    peaks = {}
    for c in chs:
        y = df[c].values
        fft_vals = np.fft.rfft(y - np.mean(y))
        psd_vals = (np.abs(fft_vals) ** 2) / n
        psd[c] = psd_vals.tolist()
        # Use Welch for smoother peak detection
        f_welch, psd_welch = signal.welch(y, fs=FS, nperseg=FS, noverlap=FS//2)
        pk_idx, props = signal.find_peaks(psd_welch, prominence=1.0, distance=5, height=np.max(psd_welch) * 0.1)
        valid = (f_welch[pk_idx] >= 0.5) & (f_welch[pk_idx] <= 50)
        pk_idx = pk_idx[valid]
        peaks[c] = {
            'frequencies': f_welch[pk_idx].tolist(),
            'powers': psd_welch[pk_idx].tolist(),
        }

    band_powers = {}
    for c in chs:
        y = df[c].values
        fft_vals = np.fft.rfft(y - np.mean(y))
        power = np.abs(fft_vals) ** 2
        bp = []
        for _, (lo, hi) in BANDS.items():
            mask = (freqs >= lo) & (freqs <= hi)
            bp.append(float(np.sum(power[mask])))
        band_powers[c] = bp

    result = {
        'stats': stats,
        'frequencies': freqs.tolist(),
        'psd': psd,
        'peaks': peaks,
        'bands': list(BANDS.keys()),
        'band_powers': band_powers,
        'artifacts': _detect_artifacts(df, chs),
        'channels': chs,
    }

    # Comparison data if available
    if 'compare_file' in session:
        df2 = get_eeg_dataframe('compare_file')
        chs2 = get_data_channels(df2)
        t2 = df2['time'].values
        dt2 = t2[1] - t2[0]
        n2 = len(t2)
        freqs2 = np.fft.rfftfreq(n2, dt2)
        psd2 = {}
        for c in chs2:
            y = df2[c].values
            fft_vals = np.fft.rfft(y - np.mean(y))
            psd2[c] = ((np.abs(fft_vals) ** 2) / n2).tolist()
        result['compare'] = {
            'frequencies': freqs2.tolist(),
            'psd': psd2,
            'channels': chs2,
        }

    return jsonify(result)


# ── Filter ─────────────────────────────────────────────────────────────────

@app.route('/api/eeg-filter')
def eeg_filter():
    lowcut = request.args.get('lowcut', None, type=float)
    highcut = request.args.get('highcut', None, type=float)
    if lowcut is None or highcut is None:
        return jsonify({'error': 'lowcut and highcut required'}), 400

    df = get_eeg_dataframe()
    chs = get_data_channels(df)
    t = df['time'].values
    dt = t[1] - t[0]
    nyq = 0.5 / dt

    sos = signal.butter(4, [lowcut / nyq, highcut / nyq], btype='band', output='sos')

    result = {'time': t.tolist(), 'channels': {}}
    for c in chs:
        result['channels'][c] = signal.sosfiltfilt(sos, df[c].values).tolist()
    return jsonify(result)


# ── Notch filter ────────────────────────────────────────────────────────────

@app.route('/api/eeg-notch')
def eeg_notch():
    notch_freq = request.args.get('freq', 50, type=float)
    quality = request.args.get('quality', 30, type=float)

    df = get_eeg_dataframe()
    chs = get_data_channels(df)
    t = df['time'].values

    b, a = signal.iirnotch(notch_freq, quality, FS)

    result = {'time': t.tolist(), 'channels': {}, 'notch_freq': notch_freq}
    for c in chs:
        result['channels'][c] = signal.filtfilt(b, a, df[c].values).tolist()
    return jsonify(result)


# ── Spectrogram ────────────────────────────────────────────────────────────

@app.route('/api/eeg-spectrogram')
def eeg_spectrogram():
    channel = request.args.get('channel', CHANNELS[0])
    df = get_eeg_dataframe()
    y = df[channel].values
    n = len(y)

    nperseg = FS
    noverlap = nperseg // 2
    step = nperseg - noverlap
    window = np.hanning(nperseg)
    n_windows = (n - noverlap) // step
    freqs = np.fft.rfftfreq(nperseg, 1 / FS)
    times = np.arange(n_windows) * step / FS + nperseg / (2 * FS)
    power = np.zeros((len(freqs), n_windows))
    for i in range(n_windows):
        start = i * step
        seg = y[start:start + nperseg] * window
        fft_vals = np.fft.rfft(seg - np.mean(seg))
        power[:, i] = np.abs(fft_vals) ** 2

    return jsonify({
        'channel': channel, 'times': times.tolist(),
        'frequencies': freqs.tolist(), 'power': power.tolist(),
    })


# ── Correlation ────────────────────────────────────────────────────────────

@app.route('/api/eeg-correlation')
def eeg_correlation():
    df = get_eeg_dataframe()
    chs = get_data_channels(df)
    corr = df[chs].corr()
    return jsonify({'channels': chs, 'matrix': corr.values.tolist()})


# ── Coherence ──────────────────────────────────────────────────────────────

@app.route('/api/eeg-coherence')
def eeg_coherence():
    df = get_eeg_dataframe()
    chs = get_data_channels(df)
    t = df['time'].values
    dt = t[1] - t[0]

    freqs = None
    coherence = {}
    for i in range(len(chs)):
        for j in range(i + 1, len(chs)):
            f, Cxy = signal.coherence(
                df[chs[i]].values, df[chs[j]].values,
                fs=FS, nperseg=FS
            )
            if freqs is None:
                freqs = f
            coherence[f'{chs[i]}-{chs[j]}'] = Cxy.tolist()

    return jsonify({
        'frequencies': freqs.tolist() if freqs is not None else [],
        'coherence': coherence,
        'pairs': list(coherence.keys()),
    })


# ── Topographic map ────────────────────────────────────────────────────────

@app.route('/api/eeg-topographic')
def eeg_topographic():
    band = request.args.get('band', 'alpha')
    df = get_eeg_dataframe()
    chs = get_data_channels(df)
    t = df['time'].values
    dt = t[1] - t[0]
    freqs = np.fft.rfftfreq(len(t), dt)

    lo, hi = BANDS.get(band, (8, 13))
    band_vals = {}
    for c in chs:
        fft_vals = np.fft.rfft(df[c].values - np.mean(df[c].values))
        power = np.abs(fft_vals) ** 2
        mask = (freqs >= lo) & (freqs <= hi)
        band_vals[c] = float(np.sum(power[mask]))

    # Build grid for interpolation
    grid_x, grid_y = np.meshgrid(
        np.linspace(-1.5, 1.5, 100),
        np.linspace(-0.5, 1.5, 80),
    )

    positions = []
    values = []
    ch_pos = {}
    for c in chs:
        if c in ELECTRODE_POS:
            x, y = ELECTRODE_POS[c]
        else:
            continue
        ch_pos[c] = {'x': x, 'y': y}
        positions.append([x, y])
        values.append(band_vals[c])

    if len(positions) >= 3:
        grid_z = griddata(np.array(positions), np.array(values),
                          (grid_x, grid_y), method='cubic', fill_value=0)
    else:
        grid_z = np.zeros_like(grid_x)

    return jsonify({
        'grid_x': grid_x.tolist(),
        'grid_y': grid_y.tolist(),
        'grid_z': grid_z.tolist(),
        'band': band,
        'band_vals': band_vals,
        'electrodes': ch_pos,
        'channels': chs,
    })


# ── Artifact detection ─────────────────────────────────────────────────────

def _detect_artifacts(df, chs, threshold=50):
    t = df['time'].values
    artifacts = {}
    for c in chs:
        y = df[c].values
        mask = np.abs(y) > threshold
        segments = []
        in_art = False
        start = 0
        for i in range(len(mask)):
            if mask[i] and not in_art:
                start = float(t[i])
                in_art = True
            elif not mask[i] and in_art:
                segments.append({'start': start, 'end': float(t[i])})
                in_art = False
        if in_art:
            segments.append({'start': start, 'end': float(t[-1])})
        artifacts[c] = segments
    return artifacts


@app.route('/api/artifacts')
def artifacts():
    df = get_eeg_dataframe()
    chs = get_data_channels(df)
    return jsonify(_detect_artifacts(df, chs))


# ── SSE real-time stream ───────────────────────────────────────────────────

@app.route('/api/eeg-stream')
def eeg_stream():
    def generate():
        rng = np.random.default_rng()
        t_val = 0.0
        while True:
            samples = {'time': []}
            for ch in CHANNELS:
                samples[ch] = []
            for _ in range(5):
                samples['time'].append(t_val)
                for ch in CHANNELS:
                    freq_a = 8 + (hash(ch) % 50) / 10
                    freq_b = 13 + (hash(ch + 'b') % 120) / 10
                    sig = (8 * np.sin(2 * np.pi * freq_a * t_val) +
                           4 * np.sin(2 * np.pi * freq_b * t_val) +
                           rng.normal(0, 1.5))
                    samples[ch].append(round(sig, 4))
                t_val = round(t_val + 0.01, 3)
            yield f'data: {json.dumps(samples)}\n\n'
            time.sleep(0.05)

    return Response(
        stream_with_context(generate()),
        mimetype='text/event-stream',
        headers={
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'X-Accel-Buffering': 'no',
        }
    )


# ── Compare ────────────────────────────────────────────────────────────────

@app.route('/api/eeg-compare')
def eeg_compare():
    if 'compare_file' not in session:
        return jsonify({'error': 'No comparison file uploaded'}), 400
    df1 = get_eeg_dataframe('current_file')
    df2 = get_eeg_dataframe('compare_file')
    chs1 = get_data_channels(df1)
    chs2 = get_data_channels(df2)

    def _get_psd(df, chs):
        t = df['time'].values
        dt = t[1] - t[0]
        freqs = np.fft.rfftfreq(len(t), dt)
        psd = {}
        for c in chs:
            y = df[c].values
            fft_vals = np.fft.rfft(y - np.mean(y))
            psd[c] = ((np.abs(fft_vals) ** 2) / len(t)).tolist()
        return freqs.tolist(), psd

    f1, p1 = _get_psd(df1, chs1)
    f2, p2 = _get_psd(df2, chs2)

    return jsonify({
        'file1': {'frequencies': f1, 'psd': p1, 'channels': chs1},
        'file2': {'frequencies': f2, 'psd': p2, 'channels': chs2},
    })


# ── MNE: ICA ───────────────────────────────────────────────────────────────

@app.route('/api/eeg-ica')
def eeg_ica():
    raw, chs, sfreq = _get_raw()
    if raw is None:
        return jsonify({'error': 'MNE not available or no data', 'mne_available': mne_available()}), 400
    cache_key = f'ica_{session.get("current_file", "mock")}'
    if cache_key not in _mne_cache:
        result = compute_ica(raw)
        if result is None:
            return jsonify({'error': 'ICA computation failed'}), 500
        _mne_cache[cache_key] = result
    ica_data = _mne_cache[cache_key]
    ica_data['mne_available'] = True
    return jsonify(ica_data)


@app.route('/api/eeg-ica-apply', methods=['POST'])
def eeg_ica_apply():
    raw, chs, sfreq = _get_raw()
    if raw is None:
        return jsonify({'error': 'MNE not available or no data'}), 400
    body = request.get_json(force=True)
    exclude = body.get('exclude', [])
    raw_clean, _ = apply_ica(raw, exclude)
    if raw_clean is None:
        return jsonify({'error': 'ICA application failed'}), 500
    df = raw_to_df(raw_clean, chs)
    return jsonify({
        'mne_available': True,
        'time': df['time'],
        'channels': {ch: df[ch] for ch in chs},
        'exclude': exclude,
    })


# ── MNE: Head Model ────────────────────────────────────────────────────────

@app.route('/api/eeg-head-model')
def eeg_head_model():
    raw, chs, sfreq = _get_raw()
    scalp = compute_scalp_surface()
    result = {'scalp': scalp, 'electrodes': [], 'mne_available': mne_available()}
    if raw is not None:
        elec_3d = get_electrode_3d_positions(raw)
        result['electrodes'] = [
            {'name': ch, **elec_3d[ch]}
            for ch in chs if ch in elec_3d
        ]
    if not result['electrodes']:
        result['electrodes'] = [
            {'name': ch, 'x': 0, 'y': 0, 'z': 0}
            for ch in chs
        ]
    return jsonify(result)


# ── MNE: Source Localization ───────────────────────────────────────────────

@app.route('/api/eeg-source-localization')
def eeg_source_localization():
    raw, chs, sfreq = _get_raw()
    if raw is None:
        return jsonify({'error': 'MNE not available or no data'}), 400
    cache_key = f'fwd_inv_{session.get("current_file", "mock")}'
    if cache_key not in _mne_cache:
        fwd, inv = compute_forward_and_inverse(raw)
        if fwd is None or inv is None:
            return jsonify({'error': 'Source localization requires ≥5 channels with valid 3D electrode positions. Current data is insufficient.', 'mne_available': True}), 400
        _mne_cache[cache_key] = {'fwd': fwd, 'inv': inv}
    fwd = _mne_cache[cache_key]['fwd']
    inv = _mne_cache[cache_key]['inv']
    stc = compute_source_estimate(raw, fwd, inv)
    if stc is None:
        return jsonify({'error': 'Source localization requires more channels (≥5) with known 3D positions. Current data has insufficient channels for stable source estimation.', 'mne_available': True}), 400
    stc['mne_available'] = True
    return jsonify(stc)


# ── MNE: Brain Map (3D animated scalp activity) ────────────────────────────

@app.route('/api/eeg-brain-map')
def eeg_brain_map():
    band = request.args.get('band', 'alpha')
    lo, hi = BANDS.get(band, (8, 13))
    df = get_eeg_dataframe()
    chs = get_data_channels(df)
    t = df['time'].values
    dt = t[1] - t[0]
    sfreq = 1.0 / dt
    raw, _, _ = _get_raw()

    # Compute band power per channel in sliding windows
    win_len = int(sfreq)
    step = int(sfreq // 4)
    n_windows = (len(t) - win_len) // step
    if n_windows < 1:
        n_windows = 1

    window_centers = []
    band_power_frames = []
    for wi in range(n_windows):
        start = wi * step
        end = start + win_len
        if end > len(t):
            break
        window_centers.append(float((t[start] + t[end - 1]) / 2))
        frame = {}
        for ch in chs:
            seg = df[ch].values[start:end] - np.mean(df[ch].values[start:end])
            fft_vals = np.fft.rfft(seg)
            freqs_ch = np.fft.rfftfreq(len(seg), dt)
            power = np.abs(fft_vals) ** 2
            mask = (freqs_ch >= lo) & (freqs_ch <= hi)
            frame[ch] = float(np.sum(power[mask]))
        band_power_frames.append(frame)

    # Get 3D positions for scalp interpolation
    electrode_positions = {}
    if raw is not None:
        elec_3d = get_electrode_3d_positions(raw)
        for ch in chs:
            if ch in elec_3d:
                electrode_positions[ch] = elec_3d[ch]
    for ch in chs:
        if ch not in electrode_positions and ch in ELECTRODE_POS:
            x, y = ELECTRODE_POS[ch]
            electrode_positions[ch] = {'x': x * 0.08, 'y': y * 0.08, 'z': 0.05}

    scalp = compute_scalp_surface()
    vertex_frames = []
    for frame in band_power_frames:
        vals = interpolate_to_scalp_3d(electrode_positions, frame, scalp['vertices'])
        vertex_frames.append(vals)

    return jsonify({
        'mne_available': mne_available(),
        'band': band,
        'scalp': scalp,
        'times': window_centers,
        'frames': vertex_frames,
        'electrodes': [
            {'name': ch, 'x': electrode_positions[ch]['x'], 'y': electrode_positions[ch]['y'], 'z': electrode_positions[ch]['z']}
            for ch in chs if ch in electrode_positions
        ],
    })


# ── MNE: Enhanced PSD ─────────────────────────────────────────────────────

@app.route('/api/eeg-psd-mne')
def eeg_psd_mne():
    raw, chs, sfreq = _get_raw()
    if raw is None:
        return jsonify({'error': 'MNE not available or no data'}), 400
    psd_result = compute_psd_mne(raw)
    if psd_result is None:
        return jsonify({'error': 'MNE PSD computation failed'}), 500
    psd_result['mne_available'] = True
    return jsonify(psd_result)


if __name__ == '__main__':
    app.run()
