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

app = Flask(__name__)
app.secret_key = 'eeg-viz-secret-change-in-production'
app.config['DEBUG'] = True
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

CHANNELS = ['F3', 'F4', 'Cz']
FS = 100
DURATION = 10
N_SAMPLES = FS * DURATION

ELECTRODE_POS = {'F3': (-1, 1), 'F4': (1, 1), 'Cz': (0, 0)}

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
    for ch in CHANNELS:
        alpha = 10 * np.sin(2 * np.pi * 10 * t)
        beta = 5 * np.sin(2 * np.pi * 20 * t)
        noise = rng.normal(0, 1.5, len(t))
        df[ch] = alpha + beta + noise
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
            samples = {'time': [], 'F3': [], 'F4': [], 'Cz': []}
            for _ in range(5):
                alpha = 10 * np.sin(2 * np.pi * 10 * t_val)
                beta = 5 * np.sin(2 * np.pi * 20 * t_val)
                n3 = rng.normal(0, 1.5)
                n4 = rng.normal(0, 1.5)
                nz = rng.normal(0, 1.5)
                samples['time'].append(t_val)
                samples['F3'].append(alpha + beta + n3)
                samples['F4'].append(alpha + beta + n4)
                samples['Cz'].append(alpha + beta + nz)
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


if __name__ == '__main__':
    app.run()
