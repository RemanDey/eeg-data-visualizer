(function () {
    var colors = ['#0072bd', '#d95319', '#edb120', '#7e2f8e', '#77ac30', '#4dbeee'];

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
            }
        })
        .catch(function () {
            document.getElementById('analysis-stats').innerHTML =
                '<p style="color:#f97583;">Failed to load analysis data.</p>';
        });

    document.getElementById('channel-select').addEventListener('change', function (e) {
        loadSpectrogram(e.target.value);
    });
    document.getElementById('band-select').addEventListener('change', function (e) {
        loadTopographic(e.target.value);
    });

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
                        x: pk.frequencies,
                        y: pk.powers,
                        mode: 'markers',
                        type: 'scatter',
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
                    colorscale: [
                        [0, '#1f6feb'], [0.5, '#0d1117'], [1, '#f97583']
                    ],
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
                    mode: 'markers+text',
                    type: 'scatter',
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
