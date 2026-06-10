/**
 * AI Hardware Defect Detection — Dashboard
 */

// ── Auth guard ───────────────────────────────────────────────────────────────
(function () {
    if (sessionStorage.getItem('dd_auth') !== 'true') {
        window.location.href = '/login';
    }
})();

// ── API endpoints ────────────────────────────────────────────────────────────
const API = {
    health:        '/api/v1/health',
    detectImage:   '/api/v1/detect/image',
    detectImages:  '/api/v1/detect/images',   // batch endpoint
    detectVideo:   '/api/v1/detect/video',
    webcamStream:  '/api/v1/detect/webcam/stream',
    modelInfo:     '/api/v1/model/info',
    trainingStats: '/api/v1/stats/training',
    trainingPlot:  (name) => `/api/v1/stats/training/plot/${name}`,
    sessionFiles:  (id)   => `/api/v1/download/session/${id}/list`,
};

// ── State ────────────────────────────────────────────────────────────────────
let selectedImages = [];   // always an array now
let selectedVideo  = null;
let webcamActive   = false;

// ── Init ─────────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initImageUpload();
    initVideoUpload();
    initWebcam();
    initSessionLookup();
    loadHealth();
    loadModelInfo();
});

// ── Navigation ───────────────────────────────────────────────────────────────
function initNavigation() {
    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
            btn.classList.add('active');
            const tab = btn.dataset.tab;
            document.getElementById('tab-' + tab).classList.add('active');
            const titles = { detect: 'Defect Detection', results: 'Detection Results', stats: 'Model Statistics', webcam: 'Live Webcam' };
            document.getElementById('page-title').textContent = titles[tab] || 'Dashboard';
            if (tab === 'stats') loadTrainingStats();
        });
    });
}

// ── Image upload (multi) ─────────────────────────────────────────────────────
function initImageUpload() {
    const input    = document.getElementById('image-input');
    const dropZone = document.getElementById('image-drop-zone');
    const btn      = document.getElementById('btn-detect-image');
    input.addEventListener('change', () => setSelectedImages(Array.from(input.files)));
    setupDropZone(dropZone, 'image', input);
    btn.addEventListener('click', detectImages);
}

function setSelectedImages(files) {
    if (!files.length) return;
    selectedImages = files;
    document.getElementById('btn-detect-image').disabled = false;

    // Update label
    const label = files.length === 1
        ? 'Selected: <strong>' + files[0].name + '</strong>'
        : 'Selected: <strong>' + files.length + ' images</strong>';
    document.querySelector('#image-drop-zone .drop-content p').innerHTML = label;

    // Thumbnail strip
    const previews = document.getElementById('image-previews');
    if (!previews) return;
    previews.innerHTML = '';
    const show = files.slice(0, 8);
    show.forEach(f => {
        const img = document.createElement('img');
        img.src = URL.createObjectURL(f);
        img.title = f.name;
        img.style.cssText = 'width:64px;height:64px;object-fit:cover;border-radius:6px;border:2px solid var(--border);cursor:pointer';
        img.addEventListener('mouseover', () => img.style.borderColor = 'var(--accent)');
        img.addEventListener('mouseout',  () => img.style.borderColor = 'var(--border)');
        previews.appendChild(img);
    });
    if (files.length > 8) {
        const more = document.createElement('div');
        more.style.cssText = 'width:64px;height:64px;display:flex;align-items:center;justify-content:center;background:var(--bg-secondary);border-radius:6px;border:2px solid var(--border);font-size:13px;color:var(--text-muted)';
        more.textContent = '+' + (files.length - 8);
        previews.appendChild(more);
    }
}

// ── Video upload ─────────────────────────────────────────────────────────────
function initVideoUpload() {
    const input    = document.getElementById('video-input');
    const dropZone = document.getElementById('video-drop-zone');
    const btn      = document.getElementById('btn-detect-video');
    input.addEventListener('change', () => { if (input.files[0]) setSelectedVideo(input.files[0]); });
    setupDropZone(dropZone, 'video', input);
    btn.addEventListener('click', detectVideo);
}

function setSelectedVideo(file) {
    selectedVideo = file;
    document.getElementById('btn-detect-video').disabled = false;
    document.querySelector('#video-drop-zone .drop-content p').innerHTML =
        'Selected: <strong>' + file.name + '</strong>';
}

// ── Drop zone ────────────────────────────────────────────────────────────────
function setupDropZone(zone, type, input) {
    zone.addEventListener('click', () => input.click());
    zone.addEventListener('dragover',  (e) => { e.preventDefault(); zone.classList.add('dragover'); });
    zone.addEventListener('dragleave', ()  => zone.classList.remove('dragover'));
    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.classList.remove('dragover');
        if (!e.dataTransfer.files.length) return;
        if (type === 'image') setSelectedImages(Array.from(e.dataTransfer.files));
        else setSelectedVideo(e.dataTransfer.files[0]);
    });
}

// ── Detection: images (single or batch) ──────────────────────────────────────
async function detectImages() {
    if (!selectedImages.length) return;

    showLoading(true);
    hideResult();

    try {
        if (selectedImages.length === 1) {
            // Single image — use single endpoint
            const formData = new FormData();
            formData.append('file', selectedImages[0]);
            const res  = await fetch(API.detectImage, { method: 'POST', body: formData });
            const data = await res.json();
            if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
            displaySingleResult(data);
        } else {
            // Multiple images — use batch endpoint
            const formData = new FormData();
            selectedImages.forEach(f => formData.append('files', f));
            const res  = await fetch(API.detectImages, { method: 'POST', body: formData });
            const data = await res.json();
            if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
            displayBatchResult(data);
        }
        showToast('Detection complete', 'success');
    } catch (err) {
        showToast(err.message, 'error');
    } finally {
        showLoading(false);
    }
}

// ── Detection: video ─────────────────────────────────────────────────────────
async function detectVideo() {
    if (!selectedVideo) return;
    showLoading(true);
    hideResult();
    const formData = new FormData();
    formData.append('file', selectedVideo);
    try {
        const res  = await fetch(API.detectVideo, { method: 'POST', body: formData });
        const data = await res.json();
        if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
        displayVideoResult(data);
        showToast('Video detection complete', 'success');
    } catch (err) {
        showToast(err.message, 'error');
    } finally {
        showLoading(false);
    }
}

// ── Display: single image ─────────────────────────────────────────────────────
function displaySingleResult(data) {
    document.getElementById('detection-result').classList.remove('hidden');
    const single = document.getElementById('single-result-body');
    const batch  = document.getElementById('batch-results-container');
    if (single) single.classList.remove('hidden');
    if (batch)  batch.classList.add('hidden');

    document.getElementById('result-summary').innerHTML =
        '<strong>' + data.total_defects + '</strong> defect(s) found in <em>' + data.source + '</em>';

    const img = document.getElementById('result-image');
    if (data.result_image_url) {
        img.src = data.result_image_url + '?t=' + Date.now();
        img.classList.remove('hidden');
    } else {
        img.classList.add('hidden');
    }
    renderCounts(data.defect_counts);
    renderDetectionsTable(data.detections);
    renderDownloads(data.download_urls, data.session_id);
}

// ── Display: batch images ─────────────────────────────────────────────────────
function displayBatchResult(data) {
    document.getElementById('detection-result').classList.remove('hidden');
    const single = document.getElementById('single-result-body');
    const batch  = document.getElementById('batch-results-container');
    if (single) single.classList.add('hidden');

    // Summary line
    document.getElementById('result-summary').innerHTML =
        '<strong>' + data.total_defects + '</strong> total defects across ' +
        '<strong>' + data.processed_images + '/' + data.total_images + '</strong> images' +
        (data.errors.length ? ' &nbsp;<span style="color:var(--warning)">(' + data.errors.length + ' failed)</span>' : '');

    // Combined counts in the counts panel (if visible)
    renderCounts(data.combined_defect_counts);

    // Batch grid
    if (!batch) return;
    batch.classList.remove('hidden');
    batch.innerHTML = '';

    // Summary stats bar
    const statsBar = document.createElement('div');
    statsBar.style.cssText = 'display:flex;gap:16px;flex-wrap:wrap;margin-bottom:20px;';
    const statsItems = [
        ['Total Images',  data.total_images],
        ['Processed',     data.processed_images],
        ['Total Defects', data.total_defects],
        ['Failed',        data.errors.length],
    ];
    statsItems.forEach(([label, val]) => {
        statsBar.innerHTML +=
            '<div style="background:var(--bg-card);border:1px solid var(--border);border-radius:8px;padding:12px 20px;text-align:center;min-width:100px">' +
            '<div style="font-size:11px;color:var(--text-muted);text-transform:uppercase;">' + label + '</div>' +
            '<div style="font-size:22px;font-weight:700;color:var(--accent)">' + val + '</div></div>';
    });
    batch.appendChild(statsBar);

    // Per-image cards
    data.results.forEach((item, idx) => {
        const card = document.createElement('div');
        card.style.cssText = 'display:grid;grid-template-columns:200px 1fr;gap:16px;background:var(--bg-card);border:1px solid var(--border);border-radius:10px;padding:16px;';

        // Annotated image thumbnail
        let imgHtml = '';
        if (item.result_image_url) {
            imgHtml = '<img src="' + item.result_image_url + '?t=' + Date.now() + '" style="width:100%;border-radius:6px;object-fit:cover;" alt="Result ' + idx + '">';
        } else {
            imgHtml = '<div style="width:100%;height:160px;background:var(--bg-secondary);border-radius:6px;display:flex;align-items:center;justify-content:center;color:var(--text-muted);">No preview</div>';
        }

        // Counts
        let countsHtml = '';
        Object.entries(item.defect_counts || {}).forEach(([name, cnt]) => {
            countsHtml += '<div style="background:var(--bg-secondary);border-radius:6px;padding:6px 12px;font-size:12px;"><span style="color:var(--text-muted)">' + name + '</span> <strong style="color:var(--accent)">' + cnt + '</strong></div>';
        });
        if (!countsHtml) countsHtml = '<span style="color:var(--text-muted);font-size:12px;">No defects detected</span>';

        // Downloads
        let dlHtml = '';
        Object.entries(item.download_urls || {}).forEach(([key, url]) => {
            dlHtml += '<a href="' + url + '" download class="download-btn" style="font-size:12px;padding:5px 10px;">&#128229; ' + formatKey(key) + '</a>';
        });

        card.innerHTML =
            '<div>' + imgHtml + '</div>' +
            '<div>' +
            '<div style="font-size:14px;font-weight:600;margin-bottom:8px;word-break:break-all;">' + item.source + '</div>' +
            '<div style="font-size:12px;color:var(--text-muted);margin-bottom:10px;">' + item.total_defects + ' defect(s) found</div>' +
            '<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;">' + countsHtml + '</div>' +
            '<div style="display:flex;flex-wrap:wrap;gap:6px;">' + dlHtml + '</div>' +
            '</div>';

        batch.appendChild(card);
    });

    // Show errors if any
    if (data.errors.length) {
        const errBlock = document.createElement('div');
        errBlock.style.cssText = 'background:rgba(239,68,68,0.08);border:1px solid rgba(239,68,68,0.3);border-radius:8px;padding:14px;';
        errBlock.innerHTML = '<div style="color:var(--danger);font-size:13px;font-weight:600;margin-bottom:8px;">Failed files:</div>';
        data.errors.forEach(e => {
            errBlock.innerHTML += '<div style="font-size:12px;color:var(--text-muted);padding:2px 0;">' + e.file + ' — ' + e.error + '</div>';
        });
        batch.appendChild(errBlock);
    }
}

// ── Display: video ────────────────────────────────────────────────────────────
function displayVideoResult(data) {
    document.getElementById('detection-result').classList.remove('hidden');
    const single = document.getElementById('single-result-body');
    const batch  = document.getElementById('batch-results-container');
    if (single) single.classList.remove('hidden');
    if (batch)  batch.classList.add('hidden');

    document.getElementById('result-summary').innerHTML =
        '<strong>' + data.total_defects + '</strong> defects in <strong>' + data.frames_processed +
        '</strong> frames (' + data.elapsed_seconds.toFixed(1) + 's) — <em>' + data.source + '</em>';

    document.getElementById('result-image').classList.add('hidden');
    renderCounts(data.defect_counts);
    document.getElementById('detections-table').innerHTML =
        '<p style="color:var(--text-muted);padding:12px;">Per-frame detections saved in results JSON.</p>';
    renderDownloads(data.download_urls, data.session_id);
}

// ── Render helpers ────────────────────────────────────────────────────────────
function renderCounts(counts) {
    const container = document.getElementById('defect-counts');
    if (!container) return;
    container.innerHTML = '';
    const entries = Object.entries(counts || {});
    if (!entries.length) { container.innerHTML = '<p style="color:var(--text-muted)">No defects detected.</p>'; return; }
    entries.forEach(([name, count]) => {
        container.innerHTML += '<div class="count-item"><div class="label">' + name + '</div><div class="value">' + count + '</div></div>';
    });
}

function renderDetectionsTable(detections) {
    const container = document.getElementById('detections-table');
    if (!container) return;
    if (!detections || !detections.length) {
        container.innerHTML = '<p style="color:var(--text-muted);padding:12px;">No detections.</p>';
        return;
    }
    let html = '<table><thead><tr><th>Class</th><th>Confidence</th><th>Bounding Box</th></tr></thead><tbody>';
    detections.forEach(d => {
        const b = d.bbox;
        html += '<tr><td>' + d.class_name + '</td><td>' + (d.confidence * 100).toFixed(1) + '%</td><td>[' + b.x1 + ', ' + b.y1 + ', ' + b.x2 + ', ' + b.y2 + ']</td></tr>';
    });
    html += '</tbody></table>';
    container.innerHTML = html;
}

function renderDownloads(urls, sessionId) {
    const container = document.getElementById('download-links');
    if (!container) return;
    container.innerHTML = '';
    if (!urls || !Object.keys(urls).length) return;
    Object.entries(urls).forEach(([key, url]) => {
        container.innerHTML += '<a class="download-btn" href="' + url + '" download>&#128229; ' + formatKey(key) + '</a>';
    });
    if (sessionId) { const inp = document.getElementById('session-id-input'); if (inp) inp.value = sessionId; }
}

function formatKey(k) { return k.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase()); }
function showLoading(show) { document.getElementById('detection-loading').classList.toggle('hidden', !show); }
function hideResult() { document.getElementById('detection-result').classList.add('hidden'); }

// ── Health ────────────────────────────────────────────────────────────────────
async function loadHealth() {
    const el = document.getElementById('health-status');
    try {
        const res = await fetch(API.health); const data = await res.json();
        el.textContent = data.model_loaded ? 'Model Ready' : 'Model Not Loaded';
        el.className   = 'health-badge ' + (data.model_loaded ? 'ok' : 'error');
    } catch { el.textContent = 'API Offline'; el.className = 'health-badge error'; }
}

// ── Model info ────────────────────────────────────────────────────────────────
async function loadModelInfo() {
    try {
        const res = await fetch(API.modelInfo); if (!res.ok) return;
        const data = await res.json();
        document.getElementById('model-device').textContent  = 'Device: ' + data.device;
        document.getElementById('model-classes').textContent = 'Classes: ' + data.num_classes;
        const el = document.getElementById('model-info');
        if (el) el.innerHTML =
            row('Weights', shortPath(data.weights)) + row('Device', data.device) +
            row('Classes', data.num_classes) + row('Confidence', data.confidence_threshold) +
            row('IoU', data.iou_threshold) + row('Image Size', data.image_size + 'px') +
            row('CUDA', data.hardware && data.hardware.cuda_available ? 'Available' : 'Not Available');
    } catch { /* not loaded yet */ }
}
function row(label, value) {
    return '<div class="info-item"><span class="key">' + label + '</span><span>' + value + '</span></div>';
}

// ── Training stats ─────────────────────────────────────────────────────────────
async function loadTrainingStats() {
    try {
        const res = await fetch(API.trainingStats); const data = await res.json();
        renderMetrics('best-metrics', data.best_metrics);
        renderMetrics('final-metrics', data.final_metrics);
        renderTrainingHistory(data.training_history);
        renderTrainingPlots(data.plots_available);
    } catch { showToast('Failed to load training stats', 'error'); }
}
function renderMetrics(id, metrics) {
    const el = document.getElementById(id); if (!el) return;
    if (!metrics || !Object.keys(metrics).length) { el.innerHTML = '<p style="color:var(--text-muted)">No data yet.</p>'; return; }
    el.innerHTML = '';
    Object.entries(metrics).forEach(([k, v]) => {
        if (k === 'epoch') return;
        el.innerHTML += '<div class="metric-box"><div class="metric-label">' + k + '</div><div class="metric-value">' + (typeof v === 'number' ? v.toFixed(4) : v) + '</div></div>';
    });
    if (metrics.epoch !== undefined) el.innerHTML += '<div class="metric-box"><div class="metric-label">Epoch</div><div class="metric-value">' + metrics.epoch + '</div></div>';
}
function renderTrainingHistory(history) {
    const el = document.getElementById('training-history'); if (!el) return;
    if (!history || !history.length) { el.innerHTML = '<p style="color:var(--text-muted);padding:12px;">No history.</p>'; return; }
    const keys = Object.keys(history[0]).filter(k => k !== 'epoch');
    let html = '<table><thead><tr><th>Epoch</th>' + keys.map(k => '<th>' + k + '</th>').join('') + '</tr></thead><tbody>';
    history.forEach(r => {
        html += '<tr><td>' + r.epoch + '</td>' + keys.map(k => '<td>' + (typeof r[k] === 'number' ? r[k].toFixed(4) : r[k]) + '</td>').join('') + '</tr>';
    });
    el.innerHTML = html + '</tbody></table>';
}
function renderTrainingPlots(plots) {
    const el = document.getElementById('training-plots'); if (!el) return;
    if (!plots || !plots.length) { el.innerHTML = '<p style="color:var(--text-muted)">No plots yet.</p>'; return; }
    el.innerHTML = plots.map(n => '<div class="plot-item"><img src="' + API.trainingPlot(n) + '?t=' + Date.now() + '" alt="' + n + '"></div>').join('');
}

// ── Session lookup ─────────────────────────────────────────────────────────────
function initSessionLookup() {
    const btn = document.getElementById('btn-lookup-session');
    if (btn) btn.addEventListener('click', lookupSession);
}
async function lookupSession() {
    const sessionId = document.getElementById('session-id-input').value.trim(); if (!sessionId) return;
    const el = document.getElementById('session-files');
    try {
        const res = await fetch(API.sessionFiles(sessionId)); const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Session not found');
        if (!data.files.length) { el.innerHTML = '<p style="color:var(--text-muted)">No files in this session.</p>'; return; }
        el.innerHTML = data.files.map(f =>
            '<div class="session-file"><span>' + f.name + ' (' + (f.size_bytes/1024).toFixed(1) + ' KB)</span>' +
            '<a class="download-btn" href="' + f.url + '" download>Download</a></div>'
        ).join('');
    } catch (err) { el.innerHTML = '<p style="color:var(--danger)">' + err.message + '</p>'; }
}

// ── Webcam ─────────────────────────────────────────────────────────────────────
function initWebcam() {
    const startBtn = document.getElementById('btn-start-webcam');
    const stopBtn  = document.getElementById('btn-stop-webcam');
    const streamImg = document.getElementById('webcam-stream');
    const placeholder = document.getElementById('webcam-placeholder');
    if (!startBtn) return;
    startBtn.addEventListener('click', () => {
        streamImg.src = API.webcamStream + '?t=' + Date.now();
        streamImg.classList.remove('hidden'); placeholder.classList.add('hidden');
        webcamActive = true; startBtn.disabled = true; stopBtn.disabled = false;
    });
    stopBtn.addEventListener('click', () => {
        streamImg.src = ''; streamImg.classList.add('hidden'); placeholder.classList.remove('hidden');
        webcamActive = false; startBtn.disabled = false; stopBtn.disabled = true;
    });
}

// ── Utilities ──────────────────────────────────────────────────────────────────
function shortPath(p) {
    if (!p) return '--';
    const parts = p.replace(/\\/g, '/').split('/');
    return parts.length > 2 ? '.../' + parts.slice(-2).join('/') : p;
}
function showToast(message, type) {
    const toast = document.getElementById('toast');
    toast.textContent = message;
    toast.className = 'toast ' + (type || 'success');
    toast.classList.remove('hidden');
    setTimeout(() => toast.classList.add('hidden'), 4000);
}
