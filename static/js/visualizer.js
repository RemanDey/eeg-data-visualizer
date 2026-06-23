(function () {
    var chartDiv = document.getElementById('eeg-chart');
    var state = {
        rawData: null,
        filteredData: null,
        notchData: null,
        artifacts: null,
        channels: [],
        colors: ['#0072bd', '#d95319', '#edb120', '#7e2f8e', '#77ac30', '#4dbeee', '#a2142f', '#0000ff', '#ff69b4', '#00ced1', '#ff8c00', '#32cd32', '#8b4513', '#daa520', '#1e90ff', '#ff1493', '#00fa9a', '#ff4500', '#9370db', '#3cb371', '#f0e68c', '#cd853f', '#b0c4de', '#f08080', '#98fb98'],
        isPlaying: false,
        playbackPos: 0,
        playbackTimer: null,
        streamActive: false,
        streamSource: null,
        streamBuffer: { time: [] },
        uploaded: false,
    };

    function getStreamChannels() {
        return Object.keys(state.streamBuffer).filter(function (k) { return k !== 'time'; });
    }

    var uploadZone = document.getElementById('upload-zone');
    var fileInput = document.getElementById('file-input');
    var fileStatus = document.getElementById('file-status');
    var clearBtn = document.getElementById('clear-data-btn');
    var applyFilter = document.getElementById('apply-filter');
    var clearFilter = document.getElementById('clear-filter');
    var filterLow = document.getElementById('filter-low');
    var filterHigh = document.getElementById('filter-high');
    var notchFreq = document.getElementById('notch-freq');
    var applyNotch = document.getElementById('apply-notch');
    var clearNotch = document.getElementById('clear-notch');
    var playBtn = document.getElementById('play-btn');
    var stopBtn = document.getElementById('stop-btn');
    var speedSelect = document.getElementById('speed-select');
    var playbackPos = document.getElementById('playback-pos');
    var artifactBar = document.getElementById('artifact-bar');
    var streamBtn = document.getElementById('stream-btn');
    var streamStatus = document.getElementById('stream-status');
    var streamGroup = document.getElementById('stream-group');

    // ── Upload ──────────────────────────────────────────────────────────

    uploadZone.addEventListener('click', function () { fileInput.click(); });
    uploadZone.addEventListener('dragover', function (e) { e.preventDefault(); uploadZone.classList.add('dragover'); });
    uploadZone.addEventListener('dragleave', function () { uploadZone.classList.remove('dragover'); });
    uploadZone.addEventListener('drop', function (e) {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener('change', function () {
        if (fileInput.files.length) handleFile(fileInput.files[0]);
    });

    function handleFile(file) {
        var fd = new FormData();
        fd.append('file', file);
        fetch('/api/upload', { method: 'POST', body: fd })
            .then(function (r) { return r.json(); })
            .then(function (resp) {
                if (resp.success) {
                    state.uploaded = true;
                    fileStatus.textContent = file.name;
                    loadData();
                    streamGroup.hidden = true;
                }
            })
            .catch(function () { fileStatus.textContent = 'Upload failed'; });
    }

    clearBtn.addEventListener('click', function () {
        fetch('/api/upload/clear', { method: 'DELETE' })
            .then(function () {
                state.uploaded = false;
                fileStatus.textContent = '';
                document.getElementById('upload-label').textContent = 'Drop CSV or click to upload';
                streamGroup.hidden = false;
                loadData();
            });
    });

    // ── Data loading ────────────────────────────────────────────────────

    function loadData() {
        fetch('/api/eeg-data')
            .then(function (r) { return r.json(); })
            .then(function (data) {
                state.rawData = data;
                state.channels = Object.keys(data).filter(function (k) { return k !== 'time' && k !== 'artifacts'; });
                state.artifacts = data.artifacts || {};
                state.filteredData = null;
                renderArtifacts();
                renderChart();
                var n = data.time.length;
                var fs = Math.round(n / (data.time[n - 1] - data.time[0]));
                document.getElementById('status-channels').textContent = 'Channels: ' + state.channels.join(', ');
                document.getElementById('status-samplerate').textContent = fs + ' Hz';
                document.getElementById('status-data').textContent = state.uploaded ? 'Uploaded' : 'Mock Data';
            })
            .catch(function () {
                chartDiv.innerHTML = '<p style="color:#f97583;text-align:center;padding:2rem;">Failed to load EEG data.</p>';
            });
    }

    // ── Artifacts ───────────────────────────────────────────────────────

    function renderArtifacts() {
        if (!state.artifacts) return;
        var allSegs = [];
        state.channels.forEach(function (ch) {
            (state.artifacts[ch] || []).forEach(function (seg) {
                allSegs.push(seg);
            });
        });
        if (!allSegs.length) { artifactBar.innerHTML = ''; return; }
        var maxT = state.rawData.time[state.rawData.time.length - 1];
        var html = '<div class="artifact-label">Artifacts (>±50µV):</div><div class="artifact-track">';
        allSegs.forEach(function (seg) {
            var left = (seg.start / maxT) * 100;
            var w = ((seg.end - seg.start) / maxT) * 100;
            html += '<div class="artifact-seg" style="left:' + left + '%;width:' + w + '%"></div>';
        });
        html += '</div>';
        artifactBar.innerHTML = html;
    }

    // ── Filter ──────────────────────────────────────────────────────────

    applyFilter.addEventListener('click', function () {
        var lo = parseFloat(filterLow.value);
        var hi = parseFloat(filterHigh.value);
        if (isNaN(lo) || isNaN(hi) || lo >= hi) return;
        fetch('/api/eeg-filter?lowcut=' + lo + '&highcut=' + hi)
            .then(function (r) { return r.json(); })
            .then(function (data) {
                state.filteredData = data;
                renderChart();
            });
    });

    clearFilter.addEventListener('click', function () {
        state.filteredData = null;
        renderChart();
    });

    // ── Notch Filter ────────────────────────────────────────────────────

    applyNotch.addEventListener('click', function () {
        var freq = parseFloat(notchFreq.value);
        fetch('/api/eeg-notch?freq=' + freq)
            .then(function (r) { return r.json(); })
            .then(function (data) {
                state.notchData = data;
                renderChart();
            });
    });

    clearNotch.addEventListener('click', function () {
        state.notchData = null;
        renderChart();
    });

    // ── Chart rendering ─────────────────────────────────────────────────

    function renderChart() {
        if (!state.rawData) return;
        var traces = [];

        state.channels.forEach(function (ch, i) {
            traces.push({
                x: state.rawData.time,
                y: state.rawData[ch],
                type: 'scattergl',
                mode: 'lines',
                name: ch + ' (raw)',
                line: { width: 1.2, color: state.colors[i % state.colors.length], dash: 'dot' },
                hovertemplate: ch + ' %{y:.1f} µV<extra></extra>',
                legendgroup: ch,
            });
            if (state.filteredData && state.filteredData.channels[ch]) {
                traces.push({
                    x: state.filteredData.time,
                    y: state.filteredData.channels[ch],
                    type: 'scattergl',
                    mode: 'lines',
                    name: ch + ' (bp)',
                    line: { width: 2, color: state.colors[i % state.colors.length] },
                    hovertemplate: ch + ' bandpass %{y:.1f} µV<extra></extra>',
                    legendgroup: ch,
                });
            }
            if (state.notchData && state.notchData.channels[ch]) {
                traces.push({
                    x: state.notchData.time,
                    y: state.notchData.channels[ch],
                    type: 'scattergl',
                    mode: 'lines',
                    name: ch + ' (notch ' + state.notchData.notch_freq + 'Hz)',
                    line: { width: 1.8, color: state.colors[i % state.colors.length], dash: 'dash' },
                    hovertemplate: ch + ' notch %{y:.1f} µV<extra></extra>',
                    legendgroup: ch,
                });
            }
        });

        var layout = {
            title: { text: 'Multichannel EEG (µV)', font: { size: 13 }, x: 0, xanchor: 'left' },
            paper_bgcolor: 'var(--card-bg)',
            plot_bgcolor: 'var(--card-bg)',
            font: { color: 'var(--text-secondary)', family: 'Inter, sans-serif', size: 10 },
            xaxis: {
                title: { text: 'Time (s)', standoff: 6, font: { size: 10 } },
                color: 'var(--text-secondary)',
                gridcolor: 'var(--border-color)',
                gridwidth: 0.5,
                linecolor: 'var(--border-color)',
                linewidth: 1,
                mirror: true,
                showline: true,
                zeroline: false,
                tickfont: { size: 9 },
                range: state.isPlaying ? [state.playbackPos - 2, state.playbackPos] : undefined,
                rangeslider: { visible: !state.isPlaying, thickness: 0.05 },
            },
            yaxis: {
                title: { text: 'Amplitude (µV)', standoff: 6, font: { size: 10 } },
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
            margin: { l: 50, r: 20, t: 35, b: 45 },
            legend: { orientation: 'h', y: 1.04, x: 0.5, xanchor: 'center', font: { size: 9 } },
            hovermode: 'x unified',
        };

        Plotly.newPlot(chartDiv, traces, layout, {
            responsive: true, displaylogo: false, displayModeBar: true,
            modeBarButtonsToRemove: ['sendDataToCloud'],
        });
    }

    // ── Playback ────────────────────────────────────────────────────────

    playBtn.addEventListener('click', function () {
        if (!state.rawData) return;
        if (state.isPlaying) { stopPlayback(); return; }
        state.isPlaying = true;
        state.playbackPos = 2;
        playBtn.textContent = '⏸';
        var speed = parseFloat(speedSelect.value);
        var step = 0.05 * speed;
        var maxT = state.rawData.time[state.rawData.time.length - 1];
        state.playbackTimer = setInterval(function () {
            state.playbackPos += step;
            if (state.playbackPos > maxT) { state.playbackPos = 2; }
            playbackPos.textContent = state.playbackPos.toFixed(1) + 's / ' + maxT.toFixed(1) + 's';
            Plotly.relayout(chartDiv, { 'xaxis.range': [state.playbackPos - 2, state.playbackPos] });
        }, 50);
    });

    stopBtn.addEventListener('click', function () {
        stopPlayback();
        state.playbackPos = 0;
        playbackPos.textContent = '0.0s / 10.0s';
        Plotly.relayout(chartDiv, { 'xaxis.autorange': true });
    });

    function stopPlayback() {
        state.isPlaying = false;
        if (state.playbackTimer) { clearInterval(state.playbackTimer); state.playbackTimer = null; }
        playBtn.textContent = '▶';
    }

    // ── Real-time stream ────────────────────────────────────────────────

    streamBtn.addEventListener('click', function () {
        if (state.streamActive) { stopStream(); return; }
        state.streamBuffer = { time: [] };
        state.streamActive = true;
        streamBtn.textContent = 'Stop Stream';
        streamStatus.textContent = 'Connecting...';
        state.streamSource = new EventSource('/api/eeg-stream');
        state.streamSource.onmessage = function (e) {
            var chunk = JSON.parse(e.data);
            var streamChs = Object.keys(chunk).filter(function (k) { return k !== 'time'; });
            streamChs.forEach(function (ch) {
                if (!state.streamBuffer[ch]) state.streamBuffer[ch] = [];
                state.streamBuffer[ch] = state.streamBuffer[ch].concat(chunk[ch]);
            });
            state.streamBuffer.time = state.streamBuffer.time.concat(chunk.time);
            var maxLen = 1000;
            if (state.streamBuffer.time.length > maxLen) {
                var n = state.streamBuffer.time.length - maxLen;
                state.streamBuffer.time = state.streamBuffer.time.slice(-maxLen);
                streamChs.forEach(function (ch) {
                    state.streamBuffer[ch] = state.streamBuffer[ch].slice(-maxLen);
                });
            }
            streamStatus.textContent = state.streamBuffer.time.length + ' samples';
            renderStreamChart();
        };
        state.streamSource.onerror = function () {
            streamStatus.textContent = 'Stream error';
            stopStream();
        };
    });

    function stopStream() {
        state.streamActive = false;
        if (state.streamSource) { state.streamSource.close(); state.streamSource = null; }
        streamBtn.textContent = 'Start Stream';
    }

    function renderStreamChart() {
        var buf = state.streamBuffer;
        if (!buf.time.length) return;
        var streamChs = Object.keys(buf).filter(function (k) { return k !== 'time'; });
        var traces = streamChs.map(function (ch, i) {
            return {
                x: buf.time, y: buf[ch],
                type: 'scattergl', mode: 'lines',
                name: ch,
                line: { width: 1.5, color: state.colors[i % state.colors.length] },
            };
        });
        var tMax = buf.time[buf.time.length - 1];
        var layout = {
            title: { text: 'Live EEG Stream', font: { size: 13 }, x: 0, xanchor: 'left' },
            paper_bgcolor: 'var(--card-bg)', plot_bgcolor: 'var(--card-bg)',
            font: { color: 'var(--text-secondary)', family: 'Inter, sans-serif', size: 10 },
            xaxis: {
                title: { text: 'Time (s)', standoff: 6, font: { size: 10 } },
                color: 'var(--text-secondary)', gridcolor: 'var(--border-color)', gridwidth: 0.5,
                linecolor: 'var(--border-color)', linewidth: 1, mirror: true, showline: true, zeroline: false,
                tickfont: { size: 9 },
                range: [Math.max(0, tMax - 2), tMax],
            },
            yaxis: {
                title: { text: 'Amplitude (µV)', standoff: 6, font: { size: 10 } },
                color: 'var(--text-secondary)', gridcolor: 'var(--border-color)', gridwidth: 0.5,
                linecolor: 'var(--border-color)', linewidth: 1, mirror: true, showline: true, zeroline: false,
                tickfont: { size: 9 },
            },
            margin: { l: 50, r: 20, t: 35, b: 45 },
            legend: { orientation: 'h', y: 1.04, x: 0.5, xanchor: 'center', font: { size: 9 } },
            hovermode: 'x unified',
        };
        Plotly.react(chartDiv, traces, layout, { responsive: true, displaylogo: false });
    }

    // ── Brain / ICA buttons ────────────────────────────────────────────

    document.getElementById('brain-btn').addEventListener('click', function () {
        window.location.href = '/analysis';
    });

    var icaToggleBtn = document.getElementById('ica-toggle-btn');
    var icaApplied = sessionStorage.getItem('ica-applied');
    if (icaApplied === 'true') {
        icaToggleBtn.style.display = 'inline-block';
    }
    icaToggleBtn.addEventListener('click', function () {
        var cleaned = sessionStorage.getItem('ica-cleaned');
        if (cleaned) {
            try {
                var data = JSON.parse(cleaned);
                state.rawData = data;
                state.channels = Object.keys(data).filter(function (k) { return k !== 'time' && k !== 'artifacts'; });
                renderArtifacts();
                renderChart();
            } catch (e) {}
        }
    });

    // ── Init ────────────────────────────────────────────────────────────

    fetch('/api/session/files').then(function (r) { return r.json(); }).then(function (data) {
        if (data.current) {
            state.uploaded = true;
            fileStatus.textContent = data.current;
            streamGroup.hidden = true;
        }
        loadData();
    });
})();
