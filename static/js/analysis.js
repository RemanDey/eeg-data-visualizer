(function () {
    var colors = ['#0072bd', '#d95319', '#edb120', '#7e2f8e', '#77ac30', '#4dbeee'];
    var icaState = { components: [], exclude: [], excludeInputs: [] };
    var brainState = { frames: [], currentFrame: 0, isPlaying: false, timer: null };
    var sourceState = { times: [], data: [], srcPositions: [] };

    // ── Metadata ────────────────────────────────────────────────────────

    function loadMetadata() {
        fetch('/api/metadata')
            .then(function (r) { return r.json(); })
            .then(function (d) {
                document.getElementById('meta-subject').value = d.subject_id || '';
                document.getElementById('meta-date').value = d.date || '';
                document.getElementById('meta-condition').value = d.condition || '';
                document.getElementById('meta-notes').value = d.notes || '';
            });
    }

    document.getElementById('meta-save').addEventListener('click', function () {
        fetch('/api/metadata', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                subject_id: document.getElementById('meta-subject').value,
                date: document.getElementById('meta-date').value,
                condition: document.getElementById('meta-condition').value,
                notes: document.getElementById('meta-notes').value,
            }),
        });
    });

    // ── Main analysis load ──────────────────────────────────────────────

    function loadAll() {
        fetch('/api/eeg-analysis')
            .then(function (r) { return r.json(); })
            .then(function (data) {
                renderStats(data.stats);
                renderPSD(data.frequencies, data.psd, 'psd-chart', data.peaks);
                renderBandpower(data.bands, data.band_powers);
                loadSpectrogram('F3');
                loadCorrelation();
                loadCoherence();
                loadTopographic('alpha');
                if (data.compare) {
                    renderCompare(data.compare);
                }
                loadMetadata();
                if (data.channels) {
                    document.getElementById('status-channels').textContent = 'Channels: ' + data.channels.join(', ');
                    var n = data.frequencies.length;
                    document.getElementById('status-samplerate').textContent = Math.round(2 * n / 10) + ' Hz';
                    var sel = document.getElementById('channel-select');
                    sel.innerHTML = data.channels.map(function (ch) { return '<option value="' + ch + '">' + ch + '</option>'; }).join('');
                }
                loadICA();
                loadHeadModel();
                loadSourceLocalization();
                loadBrainMap('alpha');
            })
            .catch(function () {
                document.getElementById('analysis-stats').innerHTML =
                    '<p style="color:#f97583;">Failed to load analysis data.</p>';
            });
    }

    document.getElementById('channel-select').addEventListener('change', function (e) {
        loadSpectrogram(e.target.value);
    });
    document.getElementById('band-select').addEventListener('change', function (e) {
        loadTopographic(e.target.value);
    });
    document.getElementById('brain-band-select').addEventListener('change', function (e) {
        loadBrainMap(e.target.value);
    });

    loadAll();

    // ── Comparison upload ───────────────────────────────────────────────

    var compareZone = document.getElementById('compare-zone');
    var compareInput = document.getElementById('compare-input');
    var compareStatus = document.getElementById('compare-status');
    var compareChart = document.getElementById('compare-chart');
    var clearCompare = document.getElementById('clear-compare-btn');

    compareZone.addEventListener('click', function () { compareInput.click(); });
    compareZone.addEventListener('dragover', function (e) { e.preventDefault(); compareZone.classList.add('dragover'); });
    compareZone.addEventListener('dragleave', function () { compareZone.classList.remove('dragover'); });
    compareZone.addEventListener('drop', function (e) {
        e.preventDefault();
        compareZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) handleCompare(e.dataTransfer.files[0]);
    });
    compareInput.addEventListener('change', function () {
        if (compareInput.files.length) handleCompare(compareInput.files[0]);
    });

    function handleCompare(file) {
        var fd = new FormData();
        fd.append('file', file);
        fetch('/api/upload/compare', { method: 'POST', body: fd })
            .then(function (r) { return r.json(); })
            .then(function (resp) {
                if (resp.success) {
                    compareStatus.textContent = file.name;
                    return fetch('/api/eeg-compare').then(function (r) { return r.json(); });
                }
            })
            .then(function (data) {
                if (data) renderCompare(data);
            });
    }

    clearCompare.addEventListener('click', function () {
        fetch('/api/upload/clear', { method: 'DELETE' }).then(function () {
            compareStatus.textContent = '';
            compareChart.style.display = 'none';
        });
    });

    // ── Stats ───────────────────────────────────────────────────────────

    function renderStats(stats) {
        var channels = Object.keys(stats);
        var fields = ['mean', 'std', 'min', 'max', 'ptp', 'rms', 'skew', 'kurtosis', 'zero_crossings', 'entropy'];
        var labels = {
            mean: 'Mean (µV)', std: 'Std (µV)', min: 'Min (µV)', max: 'Max (µV)', ptp: 'Pk–Pk (µV)',
            rms: 'RMS (µV)', skew: 'Skew', kurtosis: 'Kurtosis', zero_crossings: 'ZC', entropy: 'Entropy',
        };
        var html = '<div style="overflow-x:auto"><table class="stats-table"><thead><tr><th>Channel</th>';
        fields.forEach(function (f) { html += '<th>' + labels[f] + '</th>'; });
        html += '</tr></thead><tbody>';
        channels.forEach(function (ch) {
            html += '<tr><td><strong>' + ch + '</strong></td>';
            fields.forEach(function (f) {
                var v = stats[ch][f];
                if (f === 'zero_crossings') { html += '<td>' + v + '</td>'; }
                else { html += '<td>' + v.toFixed(3) + '</td>'; }
            });
            html += '</tr>';
        });
        html += '</tbody></table></div>';
        document.getElementById('analysis-stats').innerHTML = html;
    }

    // ── PSD ─────────────────────────────────────────────────────────────

    function renderPSD(freqs, psd, containerId, peaks) {
        var chs = Object.keys(psd);
        var traces = chs.map(function (ch, i) {
            var t = {
                x: freqs, y: psd[ch],
                type: 'scatter', mode: 'lines', name: ch,
                line: { width: 1.5, color: colors[i % colors.length] },
                hovertemplate: ch + ' %{y:.2f} µV²/Hz<extra></extra>',
            };
            return t;
        });
        if (peaks) {
            chs.forEach(function (ch, i) {
                var pk = peaks[ch];
                if (pk && pk.frequencies && pk.frequencies.length) {
                    traces.push({
                        x: pk.frequencies, y: pk.powers,
                        mode: 'markers', type: 'scatter',
                        name: ch + ' peaks',
                        marker: { size: 9, color: colors[i % colors.length], symbol: 'diamond', line: { color: '#fff', width: 1 } },
                        hovertemplate: ch + ' peak: %{x:.1f} Hz, %{y:.2f} µV²<extra></extra>',
                    });
                }
            });
        }
        var layout = makeLayout('Power Spectral Density', 'Frequency (Hz)', 'Power (µV²/Hz)');
        layout.hovermode = 'closest';
        Plotly.newPlot(containerId, traces, layout, { responsive: true, displaylogo: false });
    }

    // ── Band power ──────────────────────────────────────────────────────

    function renderBandpower(bands, bandPowers) {
        var chs = Object.keys(bandPowers);
        var traces = chs.map(function (ch, i) {
            return {
                x: bands, y: bandPowers[ch],
                type: 'bar', name: ch,
                marker: { color: colors[i % colors.length], opacity: 0.85 },
            };
        });
        var layout = makeLayout('EEG Band Power by Channel', 'Frequency Band', 'Power (µV²)');
        layout.barmode = 'group';
        layout.hovermode = 'closest';
        Plotly.newPlot('bandpower-chart', traces, layout, { responsive: true, displaylogo: false });
    }

    // ── Spectrogram ─────────────────────────────────────────────────────

    function loadSpectrogram(channel) {
        fetch('/api/eeg-spectrogram?channel=' + channel)
            .then(function (r) { return r.json(); })
            .then(function (data) {
                var trace = {
                    x: data.times, y: data.frequencies, z: data.power,
                    type: 'heatmap',
                    colorscale: 'Viridis',
                    colorbar: { title: { text: 'Power (µV²)' }, tickfont: { color: 'var(--text-secondary)' } },
                    hovertemplate: 'Time: %{x:.2f}s<br>Freq: %{y:.1f} Hz<br>Power: %{z:.2f} µV²<extra></extra>',
                };
                var layout = makeLayout('Spectrogram — ' + data.channel, 'Time (s)', 'Frequency (Hz)');
                layout.margin.r = 100;
                layout.hovermode = 'x unified';
                Plotly.newPlot('spectrogram-chart', [trace], layout, { responsive: true, displaylogo: false });
            });
    }

    // ── Correlation ─────────────────────────────────────────────────────

    function loadCorrelation() {
        fetch('/api/eeg-correlation')
            .then(function (r) { return r.json(); })
            .then(function (data) {
                var chs = data.channels;
                var annotations = [];
                for (var i = 0; i < chs.length; i++) {
                    for (var j = 0; j < chs.length; j++) {
                        annotations.push({
                            x: chs[j], y: chs[i],
                            text: data.matrix[i][j].toFixed(3),
                            font: { color: Math.abs(data.matrix[i][j]) > 0.5 ? '#fff' : 'var(--text-secondary)', size: 13 },
                            showarrow: false,
                        });
                    }
                }
                var trace = {
                    x: chs, y: chs, z: data.matrix,
                    type: 'heatmap',
                    colorscale: [[0, '#1f6feb'], [0.5, '#0d1117'], [1, '#f97583']],
                    zmin: -1, zmax: 1,
                    colorbar: { title: { text: 'r' }, tickfont: { color: 'var(--text-secondary)' } },
                    hovertemplate: '%{x} vs %{y}<br>r = %{z:.3f}<extra></extra>',
                };
                var layout = makeLayout('Channel Correlation Matrix', '', '');
                layout.xaxis.side = 'top';
                layout.yaxis.autorange = 'reversed';
                layout.annotations = annotations;
                layout.margin.l = 50;
                Plotly.newPlot('correlation-chart', [trace], layout, { responsive: true, displaylogo: false });
            });
    }

    // ── Coherence ───────────────────────────────────────────────────────

    function loadCoherence() {
        fetch('/api/eeg-coherence')
            .then(function (r) { return r.json(); })
            .then(function (data) {
                var pairColors = ['#58a6ff', '#f97583', '#3fb950'];
                var traces = data.pairs.map(function (pair, i) {
                    return {
                        x: data.frequencies, y: data.coherence[pair],
                        type: 'scatter', mode: 'lines', name: pair,
                        line: { width: 1.5, color: pairColors[i % pairColors.length] },
                    };
                });
                var layout = makeLayout('Magnitude-Squared Coherence', 'Frequency (Hz)', 'Coherence');
                layout.hovermode = 'closest';
                Plotly.newPlot('coherence-chart', traces, layout, { responsive: true, displaylogo: false });
            });
    }

    // ── Topographic map ─────────────────────────────────────────────────

    function loadTopographic(band) {
        fetch('/api/eeg-topographic?band=' + band)
            .then(function (r) { return r.json(); })
            .then(function (data) {
                var trace = {
                    x: data.grid_x[0], y: data.grid_y.map(function(row) { return row[0]; }), z: data.grid_z,
                    type: 'contour',
                    colorscale: 'Viridis',
                    contours: { coloring: 'heatmap' },
                    colorbar: { title: { text: 'Power (µV²)' } },
                    hovertemplate: 'x: %{x:.2f}<br>y: %{y:.2f}<br>Power: %{z:.2f} µV²<extra></extra>',
                };
                var chTrace = {
                    x: Object.values(data.electrodes).map(function (p) { return p.x; }),
                    y: Object.values(data.electrodes).map(function (p) { return p.y; }),
                    text: Object.keys(data.electrodes),
                    mode: 'markers+text', type: 'scatter',
                    marker: { size: 20, color: '#fff', line: { color: '#1f6feb', width: 2 } },
                    textposition: 'bottom center',
                    textfont: { color: '#fff', size: 12 },
                    name: 'Electrodes',
                    hoverinfo: 'text',
                };
                var layout = makeLayout('Topographic Map — ' + band.charAt(0).toUpperCase() + band.slice(1), 'x', 'y');
                layout.hovermode = 'closest';
                layout.xaxis.range = [-1.6, 1.6];
                layout.yaxis.range = [-0.6, 1.6];
                layout.xaxis.autorange = false;
                layout.yaxis.autorange = false;
                layout.yaxis.scaleanchor = 'x';
                layout.shapes = [{
                    type: 'circle', xref: 'x', yref: 'y',
                    x0: -1.3, y0: -0.3, x1: 1.3, y1: 1.3,
                    line: { color: 'var(--border-color)', width: 1 },
                    fillcolor: 'rgba(0,0,0,0)',
                }];
                Plotly.newPlot('topographic-chart', [trace, chTrace], layout, { responsive: true, displaylogo: false });
            });
    }

    // ── Comparison ──────────────────────────────────────────────────────

    function renderCompare(data) {
        var chart = document.getElementById('compare-chart');
        chart.style.display = 'block';
        var traces1 = data.file1.channels.map(function (ch, i) {
            return {
                x: data.file1.frequencies, y: data.file1.psd[ch],
                type: 'scatter', mode: 'lines',
                name: ch + ' (file1)',
                line: { width: 1.5, color: colors[i % colors.length], dash: 'dot' },
            };
        });
        var traces2 = data.file2.channels.map(function (ch, i) {
            return {
                x: data.file2.frequencies, y: data.file2.psd[ch],
                type: 'scatter', mode: 'lines',
                name: ch + ' (file2)',
                line: { width: 1.5, color: colors[i % colors.length] },
            };
        });
        var traces = traces1.concat(traces2);
        var layout = makeLayout('PSD Comparison', 'Frequency (Hz)', 'Power (µV²/Hz)');
        layout.hovermode = 'closest';
        Plotly.newPlot('compare-chart', traces, layout, { responsive: true, displaylogo: false });
    }

    // ── ICA ─────────────────────────────────────────────────────────────

    function loadICA() {
        fetch('/api/eeg-ica')
            .then(function (r) { return r.json(); })
            .then(function (data) {
                if (data.error) {
                    document.getElementById('ica-status').textContent = data.error;
                    return;
                }
                document.getElementById('ica-status').textContent = 'ICA computed — ' + data.n_components + ' components';
                icaState.components = data.components;
                renderICA(data);
            })
            .catch(function () {
                document.getElementById('ica-status').textContent = 'ICA not available (MNE required)';
            });
    }

    function renderICA(data) {
        var grid = document.getElementById('ica-components');
        var checksDiv = document.getElementById('ica-checkboxes');
        grid.innerHTML = '';
        checksDiv.innerHTML = '';
        icaState.excludeInputs = [];

        data.components.forEach(function (comp) {
            var div = document.createElement('div');
            div.className = 'ica-component';
            div.innerHTML = '<h4>ICA ' + comp.index + ' (' + (comp.variance * 100).toFixed(1) + '% var)</h4>' +
                '<div class="ica-topo" id="ica-topo-' + comp.index + '"></div>' +
                '<div class="ica-ts" id="ica-ts-' + comp.index + '"></div>';
            grid.appendChild(div);

            var topo = comp.topography;
            var n = topo.length;
            var side = Math.ceil(Math.sqrt(n));
            var rows = Math.ceil(n / side);
            var padded = new Array(side * rows).fill(0);
            for (var k = 0; k < n; k++) padded[k] = topo[k];
            var topoMat = [];
            for (var r = 0; r < rows; r++) {
                topoMat.push(padded.slice(r * side, (r + 1) * side));
            }
            var topoLayout = {
                paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
                font: { size: 8 }, margin: { l: 2, r: 2, t: 2, b: 2 },
                xaxis: { visible: false, showgrid: false },
                yaxis: { visible: false, showgrid: false, autorange: 'reversed' },
                annotations: [{
                    x: 0.5, y: 1.02, xref: 'paper', yref: 'paper',
                    text: 'ICA ' + comp.index, showarrow: false,
                    font: { size: 9, color: 'var(--text-secondary)' },
                }],
            };
            Plotly.newPlot('ica-topo-' + comp.index, [{
                z: topoMat, type: 'heatmap',
                colorscale: 'RdBu_r',
                showscale: false,
            }], topoLayout, { responsive: true, displaylogo: false });

            var ts = comp.time_series;
            var step = Math.max(1, Math.floor(ts.length / 500));
            var tsData = ts.filter(function(_, i) { return i % step === 0; });
            Plotly.newPlot('ica-ts-' + comp.index, [{
                y: tsData, type: 'scatter', mode: 'lines',
                line: { width: 1, color: '#58a6ff' },
                name: 'ICA ' + comp.index,
            }], {
                paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
                font: { size: 8 }, margin: { l: 2, r: 2, t: 2, b: 2 },
                xaxis: { visible: false, showgrid: false },
                yaxis: { visible: false, showgrid: false },
            }, { responsive: true, displaylogo: false });

            var label = document.createElement('label');
            var cb = document.createElement('input');
            cb.type = 'checkbox';
            cb.value = comp.index;
            icaState.excludeInputs.push(cb);
            label.appendChild(cb);
            label.appendChild(document.createTextNode(' ICA ' + comp.index));
            checksDiv.appendChild(label);
        });
    }

    document.getElementById('apply-ica-btn').addEventListener('click', function () {
        var exclude = [];
        icaState.excludeInputs.forEach(function (cb) {
            if (cb.checked) exclude.push(parseInt(cb.value));
        });
        if (!exclude.length) return;
        fetch('/api/eeg-ica-apply', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ exclude: exclude }),
        })
            .then(function (r) { return r.json(); })
            .then(function (data) {
                if (data.error) { alert(data.error); return; }
                var chs = Object.keys(data.channels);
                var traces = chs.map(function (ch, i) {
                    return {
                        x: data.time, y: data.channels[ch],
                        type: 'scattergl', mode: 'lines', name: ch,
                        line: { width: 1.5, color: colors[i % colors.length] },
                    };
                });
                var layout = {
                    title: { text: 'ICA Cleaned Signal', font: { size: 12 }, x: 0, xanchor: 'left' },
                    paper_bgcolor: 'var(--card-bg)', plot_bgcolor: 'var(--card-bg)',
                    font: { color: 'var(--text-secondary)', family: 'Inter, sans-serif', size: 10 },
                    xaxis: { title: { text: 'Time (s)' }, color: 'var(--text-secondary)', gridcolor: 'var(--border-color)', zeroline: false, showline: true, mirror: true, linecolor: 'var(--border-color)' },
                    yaxis: { title: { text: 'Amplitude (µV)' }, color: 'var(--text-secondary)', gridcolor: 'var(--border-color)', zeroline: false, showline: true, mirror: true, linecolor: 'var(--border-color)' },
                    margin: { l: 45, r: 15, t: 35, b: 40 },
                    legend: { orientation: 'h', y: 1.04, x: 0.5, xanchor: 'center', font: { size: 9 } },
                    hovermode: 'x unified',
                };
                var chart = document.getElementById('ica-cleaned-chart');
                chart.style.display = 'block';
                Plotly.newPlot(chart, traces, layout, { responsive: true, displaylogo: false });
                sessionStorage.setItem('ica-applied', 'true');
                sessionStorage.setItem('ica-cleaned', JSON.stringify(data));
            });
    });

    // ── 3D Head Model ───────────────────────────────────────────────────

    function loadHeadModel() {
        fetch('/api/eeg-head-model')
            .then(function (r) { return r.json(); })
            .then(function (data) {
                document.getElementById('head-electrodes').textContent = data.electrodes.length + ' electrodes';

                var scalp = data.scalp;
                var traces = [];

                traces.push({
                    x: scalp.vertices.map(function (v) { return v[0]; }),
                    y: scalp.vertices.map(function (v) { return v[1]; }),
                    z: scalp.vertices.map(function (v) { return v[2]; }),
                    i: scalp.faces.map(function (f) { return f[0]; }),
                    j: scalp.faces.map(function (f) { return f[1]; }),
                    k: scalp.faces.map(function (f) { return f[2]; }),
                    type: 'mesh3d',
                    opacity: 0.15,
                    color: 'var(--accent)',
                    name: 'Scalp',
                    hoverinfo: 'none',
                });

                if (data.electrodes.length) {
                    traces.push({
                        x: data.electrodes.map(function (e) { return e.x; }),
                        y: data.electrodes.map(function (e) { return e.y; }),
                        z: data.electrodes.map(function (e) { return e.z; }),
                        text: data.electrodes.map(function (e) { return e.name; }),
                        mode: 'markers+text',
                        type: 'scatter3d',
                        marker: { size: 6, color: '#fff', line: { color: '#1f6feb', width: 1 } },
                        textposition: 'top center',
                        textfont: { color: 'var(--text-primary)', size: 10 },
                        name: 'Electrodes',
                        hoverinfo: 'text',
                    });
                }

                var layout = {
                    title: { text: '3D Head Model', font: { size: 12 }, x: 0, xanchor: 'left' },
                    paper_bgcolor: 'var(--card-bg)',
                    font: { color: 'var(--text-secondary)', family: 'Inter, sans-serif', size: 10 },
                    scene: {
                        xaxis: { visible: false },
                        yaxis: { visible: false },
                        zaxis: { visible: false },
                        bgcolor: 'var(--card-bg)',
                        camera: { eye: { x: 1.5, y: -1.5, z: 0.8 } },
                        aspectmode: 'cube',
                    },
                    margin: { l: 5, r: 5, t: 30, b: 5 },
                };
                Plotly.newPlot('head-model-3d', traces, layout, { responsive: true, displaylogo: false });
            })
            .catch(function () {
                document.getElementById('head-electrodes').textContent = 'Head model unavailable';
            });
    }

    // ── Source Localization ─────────────────────────────────────────────

    function loadSourceLocalization() {
        fetch('/api/eeg-source-localization')
            .then(function (r) { return r.json(); })
            .then(function (data) {
                if (data.error) {
                    document.getElementById('source-status').textContent = data.error;
                    return;
                }
                document.getElementById('source-status').textContent = 'Source estimate computed (' + data.vertices.length + ' sources)';
                sourceState.times = data.times || [];
                sourceState.data = data.data || [];
                sourceState.srcPositions = data.src_positions || [];
                updateSourcePlot(0);
                var slider = document.getElementById('source-time-slider');
                var maxT = sourceState.times.length > 0 ? sourceState.times[sourceState.times.length - 1] : 0;
                slider.max = maxT;
                slider.step = maxT > 0 ? (maxT / (sourceState.times.length - 1)) : 0.1;
                slider.addEventListener('input', function (e) {
                    var t = parseFloat(e.target.value);
                    updateSourcePlot(t);
                });
            })
            .catch(function () {
                document.getElementById('source-status').textContent = 'Source localization unavailable (MNE required)';
            });
    }

    function updateSourcePlot(timeVal) {
        var idx = 0;
        if (sourceState.times.length > 1) {
            for (var i = 0; i < sourceState.times.length - 1; i++) {
                if (timeVal >= sourceState.times[i] && timeVal < sourceState.times[i + 1]) { idx = i; break; }
            }
            if (timeVal >= sourceState.times[sourceState.times.length - 1]) idx = sourceState.times.length - 1;
        }
        document.getElementById('source-time-label').textContent = sourceState.times[idx] !== undefined ? sourceState.times[idx].toFixed(2) + 's' : timeVal.toFixed(2) + 's';

        var traces = [];

        var scalp = { vertices: [], faces: [] };
        try { scalp = JSON.parse(JSON.stringify(computeDefaultScalp())); } catch(e) {}
        if (scalp.vertices && scalp.vertices.length) {
            traces.push({
                x: scalp.vertices.map(function (v) { return v[0]; }),
                y: scalp.vertices.map(function (v) { return v[1]; }),
                z: scalp.vertices.map(function (v) { return v[2]; }),
                i: scalp.faces.map(function (f) { return f[0]; }),
                j: scalp.faces.map(function (f) { return f[1]; }),
                k: scalp.faces.map(function (f) { return f[2]; }),
                type: 'mesh3d', opacity: 0.08, color: '#888', name: 'Scalp', hoverinfo: 'none',
            });
        }

        if (sourceState.srcPositions.length && sourceState.data.length > idx) {
            var srcData = sourceState.data[idx];
            var positions = sourceState.srcPositions;
            if (srcData && positions.length === srcData.length) {
                var maxVal = Math.max.apply(null, srcData.map(Math.abs));
                traces.push({
                    x: positions.map(function (p) { return p[0]; }),
                    y: positions.map(function (p) { return p[1]; }),
                    z: positions.map(function (p) { return p[2]; }),
                    mode: 'markers',
                    type: 'scatter3d',
                    marker: {
                        size: srcData.map(function (v) { return Math.max(1, Math.abs(v) / maxVal * 10); }),
                        color: srcData,
                        colorscale: 'Viridis',
                        cmin: -maxVal, cmax: maxVal,
                        colorbar: { title: { text: 'Activity' }, tickfont: { size: 9 } },
                        opacity: 0.8,
                    },
                    name: 'Sources',
                    hoverinfo: 'none',
                });
            }
        }

        var layout = {
            title: { text: 'Source Localization — t = ' + (sourceState.times[idx] !== undefined ? sourceState.times[idx].toFixed(2) + 's' : timeVal.toFixed(2) + 's'), font: { size: 12 }, x: 0, xanchor: 'left' },
            paper_bgcolor: 'var(--card-bg)',
            font: { color: 'var(--text-secondary)', family: 'Inter, sans-serif', size: 10 },
            scene: {
                xaxis: { visible: false },
                yaxis: { visible: false },
                zaxis: { visible: false },
                bgcolor: 'var(--card-bg)',
                camera: { eye: { x: 1.5, y: -1.5, z: 0.8 } },
                aspectmode: 'cube',
            },
            margin: { l: 5, r: 5, t: 30, b: 5 },
        };
        Plotly.newPlot('source-chart', traces, layout, { responsive: true, displaylogo: false });
    }

    function computeDefaultScalp() {
        var nPhi = 36, nTheta = 24;
        var rx = 0.08, ry = 0.09, rz = 0.10;
        var verts = [], faces = [];
        for (var it = 0; it < nTheta; it++) {
            var theta = Math.PI * it / (nTheta - 1);
            for (var ip = 0; ip < nPhi; ip++) {
                var phi = 2 * Math.PI * ip / nPhi;
                verts.push([
                    rx * Math.sin(theta) * Math.cos(phi),
                    ry * Math.sin(theta) * Math.sin(phi),
                    rz * Math.cos(theta)
                ]);
            }
        }
        for (var i = 0; i < nTheta - 1; i++) {
            for (var j = 0; j < nPhi; j++) {
                var v0 = i * nPhi + j;
                var v1 = i * nPhi + (j + 1) % nPhi;
                var v2 = (i + 1) * nPhi + j;
                var v3 = (i + 1) * nPhi + (j + 1) % nPhi;
                faces.push([v0, v2, v1]);
                faces.push([v1, v2, v3]);
            }
        }
        return { vertices: verts, faces: faces };
    }

    // ── Animated Brain Activity ─────────────────────────────────────────

    function loadBrainMap(band) {
        fetch('/api/eeg-brain-map?band=' + band)
            .then(function (r) { return r.json(); })
            .then(function (data) {
                if (data.error) {
                    document.getElementById('brain-status').textContent = data.error;
                    return;
                }
                stopBrainAnimation();
                document.getElementById('brain-status').textContent = data.frames.length + ' frames (' + data.band + ')';
                brainState.frames = data.frames;
                brainState.currentFrame = 0;
                brainState.scalpData = data.scalp;
                brainState.electrodes = data.electrodes || [];
                brainState.bandTimes = data.times || [];
                brainState.band = data.band;
                document.getElementById('brain-frame-label').textContent = 'Frame 0/' + (data.frames.length - 1 || 0);
                updateBrainPlot(0);
            })
            .catch(function () {
                document.getElementById('brain-status').textContent = 'Brain map unavailable (MNE required)';
            });
    }

    function updateBrainPlot(frameIdx) {
        var frames = brainState.frames;
        var scalp = brainState.scalpData;
        if (!frames || !frames.length || !scalp) return;
        if (frameIdx >= frames.length) frameIdx = frames.length - 1;
        var frameData = frames[frameIdx];
        var maxVal = Math.max.apply(null, frameData.map(Math.abs));
        if (maxVal === 0) maxVal = 1;

        var traces = [];

        traces.push({
            x: scalp.vertices.map(function (v) { return v[0]; }),
            y: scalp.vertices.map(function (v) { return v[1]; }),
            z: scalp.vertices.map(function (v) { return v[2]; }),
            i: scalp.faces.map(function (f) { return f[0]; }),
            j: scalp.faces.map(function (f) { return f[1]; }),
            k: scalp.faces.map(function (f) { return f[2]; }),
            type: 'mesh3d',
            intensity: frameData,
            colorscale: 'Viridis',
            cmin: -maxVal, cmax: maxVal,
            colorbar: { title: { text: 'Power (µV²)' }, tickfont: { size: 9 } },
            opacity: 0.85,
            name: brainState.band,
            hoverinfo: 'none',
            flatshading: true,
        });

        if (brainState.electrodes.length) {
            traces.push({
                x: brainState.electrodes.map(function (e) { return e.x; }),
                y: brainState.electrodes.map(function (e) { return e.y; }),
                z: brainState.electrodes.map(function (e) { return e.z; }),
                text: brainState.electrodes.map(function (e) { return e.name; }),
                mode: 'markers+text',
                type: 'scatter3d',
                marker: { size: 5, color: '#fff', line: { color: '#000', width: 1 } },
                textposition: 'top center',
                textfont: { color: 'var(--text-primary)', size: 9 },
                name: 'Electrodes',
                hoverinfo: 'text',
            });
        }

        var tStr = brainState.bandTimes[frameIdx] !== undefined ? brainState.bandTimes[frameIdx].toFixed(2) + 's' : frameIdx + '';
        var layout = {
            title: { text: brainState.band.charAt(0).toUpperCase() + brainState.band.slice(1) + ' Activity — ' + tStr, font: { size: 12 }, x: 0, xanchor: 'left' },
            paper_bgcolor: 'var(--card-bg)',
            font: { color: 'var(--text-secondary)', family: 'Inter, sans-serif', size: 10 },
            scene: {
                xaxis: { visible: false },
                yaxis: { visible: false },
                zaxis: { visible: false },
                bgcolor: 'var(--card-bg)',
                camera: { eye: { x: 1.5, y: -1.5, z: 0.8 } },
                aspectmode: 'manual',
                aspectratio: { x: 0.8, y: 0.9, z: 1 },
            },
            margin: { l: 5, r: 5, t: 30, b: 5 },
        };
        Plotly.newPlot('brain-map-chart', traces, layout, { responsive: true, displaylogo: false });
    }

    var brainAnimateBtn = document.getElementById('brain-animate-btn');
    brainAnimateBtn.addEventListener('click', function () {
        if (brainState.isPlaying) {
            stopBrainAnimation();
        } else {
            startBrainAnimation();
        }
    });

    function startBrainAnimation() {
        if (!brainState.frames || brainState.frames.length < 2) return;
        brainState.isPlaying = true;
        brainAnimateBtn.textContent = 'Stop';
        var speed = 200;
        brainState.timer = setInterval(function () {
            brainState.currentFrame++;
            if (brainState.currentFrame >= brainState.frames.length) {
                brainState.currentFrame = 0;
            }
            document.getElementById('brain-frame-label').textContent = 'Frame ' + brainState.currentFrame + '/' + (brainState.frames.length - 1);
            updateBrainPlot(brainState.currentFrame);
        }, speed);
    }

    function stopBrainAnimation() {
        brainState.isPlaying = false;
        if (brainState.timer) { clearInterval(brainState.timer); brainState.timer = null; }
        brainAnimateBtn.textContent = 'Play';
    }

    // ── Helpers ─────────────────────────────────────────────────────────

    function makeLayout(title, xlabel, ylabel) {
        return {
            title: { text: title, font: { size: 12, family: 'Inter, sans-serif' }, x: 0, xanchor: 'left' },
            paper_bgcolor: 'var(--card-bg)',
            plot_bgcolor: 'var(--card-bg)',
            font: { color: 'var(--text-secondary)', family: 'Inter, sans-serif', size: 10 },
            xaxis: {
                title: { text: xlabel, standoff: 6, font: { size: 10 } },
                color: 'var(--text-secondary)',
                gridcolor: 'var(--border-color)',
                gridwidth: 0.5,
                linecolor: 'var(--border-color)',
                linewidth: 1,
                mirror: true,
                showline: true,
                zeroline: false,
                tickfont: { size: 9 },
            },
            yaxis: {
                title: { text: ylabel, standoff: 6, font: { size: 10 } },
                color: 'var(--text-secondary)',
                gridcolor: 'var(--border-color)',
                gridwidth: 0.5,
                linecolor: 'var(--border-color)',
                linewidth: 1,
                mirror: true,
                showline: true,
                zeroline: false,
                tickfont: { size: 9 },
            },
            margin: { l: 45, r: 15, t: 35, b: 40 },
            legend: { orientation: 'h', y: 1.04, x: 0.5, xanchor: 'center', font: { size: 9 } },
            hovermode: 'closest',
        };
    }
})();
