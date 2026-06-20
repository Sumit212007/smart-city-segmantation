/* app.js — Smart City Segmentation Frontend */

// ── DOM refs ──────────────────────────────────────────────────────
const uploadArea    = document.getElementById('uploadArea');
const fileInput     = document.getElementById('fileInput');
const browseBtn     = document.getElementById('browseBtn');
const uploadInner   = document.getElementById('uploadInner');
const uploadPreview = document.getElementById('uploadPreview');
const previewImg    = document.getElementById('previewImg');
const previewName   = document.getElementById('previewName');
const previewSize   = document.getElementById('previewSize');
const clearBtn      = document.getElementById('clearBtn');
const analyseBtn    = document.getElementById('analyseBtn');
const btnText       = document.querySelector('.btn-text');
const btnSpinner    = document.getElementById('btnSpinner');
const progressWrap  = document.getElementById('progressWrap');
const progressBar   = document.getElementById('progressBar');
const progressLabel = document.getElementById('progressLabel');
const demoNotice    = document.getElementById('demoNotice');

const resultsSection = document.getElementById('results');
const resOriginal    = document.getElementById('resOriginal');
const resMask        = document.getElementById('resMask');
const resOverlay     = document.getElementById('resOverlay');
const coverageBars   = document.getElementById('coverageBars');
const dlMask         = document.getElementById('dlMask');
const dlOverlay      = document.getElementById('dlOverlay');
const newAnalysisBtn = document.getElementById('newAnalysis');

let selectedFile = null;
let donutChart   = null;

// ── File selection ────────────────────────────────────────────────
browseBtn.addEventListener('click', () => fileInput.click());
uploadArea.addEventListener('click', (e) => {
  if (e.target === uploadArea || e.target === uploadInner) fileInput.click();
});

fileInput.addEventListener('change', () => {
  if (fileInput.files.length) handleFile(fileInput.files[0]);
});

// ── Drag & drop ───────────────────────────────────────────────────
uploadArea.addEventListener('dragover', (e) => {
  e.preventDefault();
  uploadArea.classList.add('drag-over');
});

uploadArea.addEventListener('dragleave', () => {
  uploadArea.classList.remove('drag-over');
});

uploadArea.addEventListener('drop', (e) => {
  e.preventDefault();
  uploadArea.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

// ── Handle file ───────────────────────────────────────────────────
function handleFile(file) {
  const allowed = ['image/png','image/jpeg','image/tiff','image/tif'];
  if (!allowed.includes(file.type) && !file.name.match(/\.(png|jpg|jpeg|tif|tiff)$/i)) {
    showError('Unsupported file type. Please upload PNG, JPG, or TIFF.');
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    showError('File too large. Maximum size is 16 MB.');
    return;
  }

  selectedFile = file;

  // Show preview
  const reader = new FileReader();
  reader.onload = (e) => {
    previewImg.src = e.target.result;
    previewName.textContent = file.name;
    previewSize.textContent = formatBytes(file.size);
    uploadInner.style.display = 'none';
    uploadPreview.style.display = 'flex';
  };
  reader.readAsDataURL(file);

  analyseBtn.disabled = false;
}

// ── Clear ─────────────────────────────────────────────────────────
clearBtn.addEventListener('click', () => {
  selectedFile = null;
  fileInput.value = '';
  previewImg.src = '';
  uploadInner.style.display = '';
  uploadPreview.style.display = 'none';
  analyseBtn.disabled = true;
  hideProgress();
  demoNotice.style.display = 'none';
});

// ── New analysis ──────────────────────────────────────────────────
newAnalysisBtn.addEventListener('click', () => {
  resultsSection.style.display = 'none';
  clearBtn.click();
  document.getElementById('analyse').scrollIntoView({ behavior: 'smooth' });
});

// ── Submit analysis ───────────────────────────────────────────────
analyseBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  setLoading(true);
  showProgress(0, 'Uploading image...');

  const formData = new FormData();
  formData.append('image', selectedFile);

  try {
    // Simulate progress during upload
    let progress = 0;
    const progressInterval = setInterval(() => {
      progress = Math.min(progress + Math.random() * 12, 85);
      setProgress(progress, progress < 40 ? 'Uploading image...' : 'Running inference...');
    }, 300);

    const resp = await fetch('/predict', {
      method: 'POST',
      body: formData,
    });

    clearInterval(progressInterval);

    if (!resp.ok) {
      const err = await resp.json();
      throw new Error(err.error || 'Server error');
    }

    setProgress(100, 'Complete!');
    const data = await resp.json();

    setTimeout(() => {
      renderResults(data);
      setLoading(false);
      hideProgress();
    }, 400);

  } catch (err) {
    setLoading(false);
    hideProgress();
    showError('Error: ' + err.message);
  }
});

// ── Render results ────────────────────────────────────────────────
function renderResults(data) {
  // Images
  resOriginal.src = data.original;
  resMask.src     = data.mask;
  resOverlay.src  = data.overlay;

  // Download links
  dlMask.href    = data.mask;
  dlMask.download = 'segmentation_mask.png';
  dlOverlay.href  = data.overlay;
  dlOverlay.download = 'overlay_result.png';

  // Demo notice
  if (data.demo_mode) {
    demoNotice.style.display = 'block';
  }

  // Coverage bars
  renderCoverageBars(data.coverage, data.classes, data.colors);

  // Donut chart
  renderDonut(data.coverage, data.classes, data.colors);

  // Show section
  resultsSection.style.display = 'block';
  setTimeout(() => {
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, 100);
}

// ── Coverage bars ─────────────────────────────────────────────────
function renderCoverageBars(coverage, classes, colors) {
  coverageBars.innerHTML = '';
  const sorted = [...classes]
    .map((name, i) => ({ name, pct: coverage[name] || 0, color: colors[i] }))
    .sort((a, b) => b.pct - a.pct);

  sorted.forEach(({ name, pct, color }) => {
    const rgb = `rgb(${color[0]},${color[1]},${color[2]})`;
    const div = document.createElement('div');
    div.className = 'coverage-bar-item';
    div.innerHTML = `
      <div class="cov-header">
        <span class="cov-name">
          <span class="swatch" style="background:${rgb}"></span>
          ${name}
        </span>
        <span class="cov-pct">${pct.toFixed(1)}%</span>
      </div>
      <div class="cov-track">
        <div class="cov-fill" style="width:0%;background:${rgb}" data-target="${pct}"></div>
      </div>
    `;
    coverageBars.appendChild(div);
  });

  // Animate bars
  requestAnimationFrame(() => {
    document.querySelectorAll('.cov-fill').forEach(el => {
      el.style.width = el.dataset.target + '%';
    });
  });
}

// ── Donut chart ───────────────────────────────────────────────────
function renderDonut(coverage, classes, colors) {
  const canvas = document.getElementById('donutChart');
  const ctx    = canvas.getContext('2d');
  const cx     = canvas.width / 2;
  const cy     = canvas.height / 2;
  const R      = 100;   // outer radius
  const r      = 62;    // inner radius (donut hole)

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const data   = classes.map((name, i) => ({
    name,
    pct:   coverage[name] || 0,
    color: `rgb(${colors[i][0]},${colors[i][1]},${colors[i][2]})`
  })).filter(d => d.pct > 0);

  const total   = data.reduce((s, d) => s + d.pct, 0);
  let startAngle = -Math.PI / 2;

  // Animate
  let progress = 0;
  const duration = 900;
  const start = performance.now();

  function draw(now) {
    progress = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    let angle = -Math.PI / 2;
    data.forEach(({ pct, color }) => {
      const slice = (pct / total) * 2 * Math.PI * eased;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.arc(cx, cy, R, angle, angle + slice);
      ctx.closePath();
      ctx.fillStyle = color;
      ctx.fill();
      angle += slice;
    });

    // Cut inner hole
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = getComputedStyle(document.body).getPropertyValue('--bg2') || '#091525';
    ctx.fill();

    // Gap between slices
    ctx.beginPath();
    ctx.arc(cx, cy, R + 1, 0, Math.PI * 2);
    ctx.arc(cx, cy, r - 1, 0, Math.PI * 2, true);
    ctx.fillStyle = 'transparent';

    if (progress < 1) requestAnimationFrame(draw);
  }

  requestAnimationFrame(draw);
}

// ── Helpers ───────────────────────────────────────────────────────
function setLoading(loading) {
  analyseBtn.disabled = loading;
  btnText.style.display     = loading ? 'none' : '';
  btnSpinner.style.display  = loading ? 'flex' : 'none';
}

function showProgress(pct, label) {
  progressWrap.style.display = 'block';
  setProgress(pct, label);
}

function setProgress(pct, label) {
  progressBar.style.width    = pct + '%';
  progressLabel.textContent  = label;
}

function hideProgress() {
  setTimeout(() => { progressWrap.style.display = 'none'; }, 600);
}

function showError(msg) {
  const el = document.createElement('div');
  el.style.cssText = `
    position:fixed; bottom:24px; right:24px; z-index:9999;
    background:#1e293b; border:1px solid #ef4444; border-radius:10px;
    padding:16px 22px; color:#ef4444; font-size:0.9rem;
    box-shadow:0 8px 32px rgba(0,0,0,0.4); max-width:360px;
    font-family:'Space Grotesk',sans-serif;
  `;
  el.textContent = msg;
  document.body.appendChild(el);
  setTimeout(() => el.remove(), 4500);
}

function formatBytes(bytes) {
  if (bytes < 1024)        return bytes + ' B';
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
  return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
}

// ── Smooth nav scroll ─────────────────────────────────────────────
document.querySelectorAll('a[href^="#"]').forEach(a => {
  a.addEventListener('click', e => {
    const target = document.querySelector(a.getAttribute('href'));
    if (target) {
      e.preventDefault();
      target.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  });
});