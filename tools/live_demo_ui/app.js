import * as THREE from 'three';
import { OrbitControls } from '/vendor/three/OrbitControls.js';
import { GLTFLoader } from '/vendor/three/GLTFLoader.js';
import { LiveTrackerApp } from '/static/live.js?v=5';

const state = {
  q: '',
  source: 'all',
  category: '',
  minSize: '',
  maxSize: '',
  sort: 'featured',
  featuredOnly: false,
  readyOnly: false,
  page: 1,
  pageSize: 48,
  items: [],
  selectedId: null,
  selectedAsset: null,
  categoriesLoaded: false,
};

const SOURCE_LABELS = {
  curated: '精选实拍',
  robodojo: 'RoboDojo',
  robotwin: 'RoboTwin',
  upload: '自定义',
};

const $ = (id) => document.getElementById(id);

function showToast(msg, ms = 2400) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.remove('show'), ms);
}

function escapeHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function formatExtents(ext) {
  if (!Array.isArray(ext) || ext.length !== 3 || Math.max(...ext) <= 0) return '尺寸待测';
  return `${Math.round(ext[0])}×${Math.round(ext[1])}×${Math.round(ext[2])} mm`;
}

// ---------------------------------------------------------------------------
// Three.js Interactive 3D Studio Viewer
// ---------------------------------------------------------------------------
class AssetViewer3D {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.5, 50000);
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    // 3-point studio lighting
    this.scene.add(new THREE.AmbientLight(0xdbe8ff, 0.95));
    const key = new THREE.DirectionalLight(0xffffff, 1.45);
    key.position.set(400, 600, 500);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0x8bc9ff, 0.7);
    fill.position.set(-500, 200, -300);
    this.scene.add(fill);
    const rim = new THREE.DirectionalLight(0x00e5ff, 0.55);
    rim.position.set(0, -300, -500);
    this.scene.add(rim);

    this.rootGroup = new THREE.Group();
    this.scene.add(this.rootGroup);

    this.modelGroup = null;
    this.bboxHelper = null;
    this.axesGroup = null;
    this.gridHelper = null;

    this.showBbox = true;
    this.wireframe = false;
    this.showAxes = true;
    this.autoSpin = true;
    this.currentRadius = 100;
    this.loader = new GLTFLoader();
    this._loadSeq = 0;

    this._onResize = () => this.resize();
    window.addEventListener('resize', this._onResize);
    this.resize();
    this._animate();
  }

  resize() {
    const w = Math.max(100, this.container.clientWidth);
    const h = Math.max(100, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  _clearCurrent() {
    while (this.rootGroup.children.length > 0) {
      const child = this.rootGroup.children[0];
      this.rootGroup.remove(child);
      child.traverse?.((obj) => {
        obj.geometry?.dispose?.();
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose?.());
        else obj.material?.dispose?.();
      });
    }
    this.modelGroup = null;
    this.bboxHelper = null;
    this.axesGroup = null;
    this.gridHelper = null;
  }

  async loadAsset(asset) {
    const seq = ++this._loadSeq;
    const overlay = $('viewerLoading');
    const txt = $('viewerLoadingText');
    overlay.classList.remove('hidden');
    txt.textContent = !asset.has_normalized_glb
      ? '首次打开此资产，正在从云端按需拉取 / 规范化标准 GLB（约 1–4 秒）...'
      : '正在加载 3D 网格与贴图...';

    const url = `/api/assets/${encodeURIComponent(asset.id)}/mesh?t=${encodeURIComponent(asset.updated_at || Date.now())}`;
    try {
      const gltf = await new Promise((resolve, reject) => {
        this.loader.load(url, resolve, undefined, reject);
      });
      if (seq !== this._loadSeq) return;

      this._clearCurrent();
      this.modelGroup = gltf.scene;
      this.rootGroup.add(this.modelGroup);
      this.rootGroup.rotation.set(0, 0, 0);

      // Compute exact mm bounding box
      const box = new THREE.Box3().setFromObject(this.modelGroup);
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);
      this.modelGroup.position.sub(center);

      const sphere = new THREE.Sphere();
      new THREE.Box3().setFromObject(this.modelGroup).getBoundingSphere(sphere);
      this.currentRadius = Math.max(10, sphere.radius);

      // Bounding box helper
      const centeredBox = new THREE.Box3().setFromObject(this.modelGroup);
      this.bboxHelper = new THREE.Box3Helper(centeredBox, 0x00e5ff);
      this.bboxHelper.visible = this.showBbox;
      this.rootGroup.add(this.bboxHelper);

      // Axes + optional highlighted symmetry axis
      this.axesGroup = new THREE.Group();
      const axLen = this.currentRadius * 1.15;
      this.axesGroup.add(new THREE.AxesHelper(axLen));
      if (Array.isArray(asset.symmetry_axis) && asset.symmetry_axis.length === 3) {
        const dir = new THREE.Vector3(...asset.symmetry_axis).normalize();
        const pts = [dir.clone().multiplyScalar(-axLen * 1.25), dir.clone().multiplyScalar(axLen * 1.25)];
        const geom = new THREE.BufferGeometry().setFromPoints(pts);
        const mat = new THREE.LineBasicMaterial({ color: 0x38ff94 });
        this.axesGroup.add(new THREE.Line(geom, mat));
      }
      this.axesGroup.visible = this.showAxes;
      this.rootGroup.add(this.axesGroup);

      // Turntable floor grid right below object
      const gridSize = Math.max(80, Math.ceil((this.currentRadius * 3.4) / 20) * 20);
      this.gridHelper = new THREE.GridHelper(gridSize, 12, 0x294466, 0x162438);
      this.gridHelper.position.y = centeredBox.min.y - Math.max(1.5, this.currentRadius * 0.03);
      this.rootGroup.add(this.gridHelper);

      this.setWireframe(this.wireframe);
      this.resetCamera();

      $('viewerHudDims').textContent =
        `${size.x.toFixed(1)} × ${size.y.toFixed(1)} × ${size.z.toFixed(1)} mm` +
        (asset.num_faces ? `  ·  ${asset.num_faces.toLocaleString()} faces` : '');
      overlay.classList.add('hidden');
    } catch (err) {
      if (seq !== this._loadSeq) return;
      txt.textContent = `3D 加载失败: ${err?.message || err}`;
    }
  }

  resetCamera() {
    const d = this.currentRadius * 2.55;
    this.camera.near = Math.max(0.2, d / 200);
    this.camera.far = Math.max(5000, d * 40);
    this.camera.position.set(d * 0.72, d * 0.45, d * 0.88);
    this.camera.updateProjectionMatrix();
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  setBbox(v) {
    this.showBbox = v;
    if (this.bboxHelper) this.bboxHelper.visible = v;
  }

  setAxes(v) {
    this.showAxes = v;
    if (this.axesGroup) this.axesGroup.visible = v;
  }

  setSpin(v) {
    this.autoSpin = v;
  }

  setWireframe(v) {
    this.wireframe = v;
    if (!this.modelGroup) return;
    this.modelGroup.traverse((obj) => {
      if (obj.isMesh && obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => {
          m.wireframe = v;
        });
      }
    });
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    if (this.autoSpin && this.modelGroup) {
      this.rootGroup.rotation.y += 0.0055;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

let viewer = null;

// ---------------------------------------------------------------------------
// API calls & rendering
// ---------------------------------------------------------------------------
async function fetchAssets() {
  const params = new URLSearchParams({
    q: state.q,
    source: state.source,
    category: state.category,
    sort: state.sort,
    page: String(state.page),
    page_size: String(state.pageSize),
    featured_only: String(state.featuredOnly),
    ready_only: String(state.readyOnly),
  });
  if (state.minSize !== '') params.set('min_size_mm', state.minSize);
  if (state.maxSize !== '') params.set('max_size_mm', state.maxSize);

  const res = await fetch(`/api/assets?${params.toString()}`);
  if (!res.ok) {
    showToast('加载资产列表失败');
    return;
  }
  const data = await res.json();
  state.items = data.items || [];
  updateStatsAndFacets(data.stats, data.facets);
  renderGrid(data);
}

function updateStatsAndFacets(stats, facets) {
  if (stats) {
    $('statTotal').textContent = stats.total ?? 0;
    $('statThumb').textContent = stats.ready_thumb ?? 0;
    $('statGlb').textContent = stats.ready_glb ?? 0;
    $('statBank').textContent = stats.ready_bank ?? 0;
  }
  if (facets?.by_source) {
    const bs = facets.by_source;
    document.querySelector('[data-cnt="all"]').textContent = stats?.total ?? 0;
    for (const key of ['curated', 'robodojo', 'robotwin', 'upload']) {
      const el = document.querySelector(`[data-cnt="${key}"]`);
      if (el) el.textContent = bs[key] || 0;
    }
  }
  if (facets?.by_category && !state.categoriesLoaded) {
    const sel = $('categorySelect');
    const prev = state.category;
    sel.innerHTML = '<option value="">全部分类</option>';
    for (const [cat, cnt] of Object.entries(facets.by_category)) {
      const opt = document.createElement('option');
      opt.value = cat;
      opt.textContent = `${cat} (${cnt})`;
      sel.appendChild(opt);
    }
    sel.value = prev;
    state.categoriesLoaded = true;
  }
}

function renderPagination(el, page, totalPages) {
  el.innerHTML = `
    <button class="page-btn" data-p="1" ${page <= 1 ? 'disabled' : ''}>首页</button>
    <button class="page-btn" data-p="${page - 1}" ${page <= 1 ? 'disabled' : ''}>上一页</button>
    <span class="page-info">${page} / ${totalPages}</span>
    <button class="page-btn" data-p="${page + 1}" ${page >= totalPages ? 'disabled' : ''}>下一页</button>
    <button class="page-btn" data-p="${totalPages}" ${page >= totalPages ? 'disabled' : ''}>末页</button>
  `;
  el.querySelectorAll('.page-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const np = Number(btn.dataset.p);
      if (np >= 1 && np <= totalPages && np !== state.page) {
        state.page = np;
        fetchAssets();
        window.scrollTo({ top: 0, behavior: 'smooth' });
      }
    });
  });
}

function renderGrid(data) {
  const grid = $('cardGrid');
  $('resultSummary').textContent = `共匹配 ${data.total} 件资产（当前第 ${data.page}/${data.total_pages} 页）`;
  renderPagination($('paginationTop'), data.page, data.total_pages);
  renderPagination($('paginationBottom'), data.page, data.total_pages);

  if (!data.items.length) {
    grid.innerHTML = `
      <div style="grid-column: 1 / -1; text-align:center; padding: 48px 16px; color: var(--text-dim);">
        没有找到符合条件的 3D 资产，试试换个关键词或清空筛选条件。
      </div>`;
    return;
  }

  grid.innerHTML = data.items
    .map((item) => {
      const title = item.name_zh ? `${item.name_zh} · ${item.name}` : item.name;
      const srcBadge = `<span class="badge badge-${escapeHtml(item.source)}">${escapeHtml(SOURCE_LABELS[item.source] || item.source)}</span>`;
      const capChip = item.capacity_spec
        ? `<span class="spec-chip spec-chip-cap">${escapeHtml(item.capacity_spec)}</span>`
        : '';
      const pattern = item.pattern_notes || (item.colors || []).join(', ') || item.description || item.source_ref;
      const thumbHtml = item.has_thumb
        ? `<img src="/api/assets/${encodeURIComponent(item.id)}/thumb?generate=0&v=${encodeURIComponent(item.updated_at || '')}" loading="lazy" alt="${escapeHtml(item.name)}" />`
        : `<div class="thumb-placeholder">
             <div class="ph-cat">${escapeHtml(item.category)}</div>
             <div class="ph-hint">${escapeHtml(formatExtents(item.extents_mm))}</div>
             <div class="ph-hint">点击加载 3D 预览</div>
           </div>`;

      return `
        <article class="asset-card ${item.id === state.selectedId ? 'selected' : ''}" data-id="${escapeHtml(item.id)}">
          <div class="card-thumb-wrap">
            ${thumbHtml}
            <div class="card-top-badges">
              ${srcBadge}
              <button class="card-fav ${item.featured ? 'on' : ''}" data-fav-id="${escapeHtml(item.id)}" type="button" title="精选收藏">${item.featured ? '★' : '☆'}</button>
            </div>
          </div>
          <div class="card-info">
            <div class="card-name" title="${escapeHtml(title)}">${escapeHtml(title)}</div>
            <div class="card-specs-row">
              <span class="spec-chip">${escapeHtml(formatExtents(item.extents_mm))}</span>
              ${capChip}
            </div>
            <div class="card-pattern" title="${escapeHtml(pattern)}">${escapeHtml(pattern)}</div>
            <div class="card-footer-row">
              <span>${escapeHtml(item.category)}</span>
              <div class="status-dots">
                <button class="card-track-btn" data-track-id="${escapeHtml(item.id)}" type="button" title="用此物体开始实时追踪">追踪</button>
                <span class="dot ${item.has_normalized_glb ? 'ok' : ''}">GLB</span>
                <span class="dot ${item.has_template_bank ? 'ok' : ''}">600T</span>
              </div>
            </div>
          </div>
        </article>`;
    })
    .join('');

  grid.querySelectorAll('.asset-card').forEach((card) => {
    card.addEventListener('click', (e) => {
      const trackBtn = e.target.closest('.card-track-btn');
      if (trackBtn) {
        e.stopPropagation();
        startTrackingAssetById(trackBtn.dataset.trackId);
        return;
      }
      const favBtn = e.target.closest('.card-fav');
      if (favBtn) {
        e.stopPropagation();
        toggleFavorite(favBtn.dataset.favId);
        return;
      }
      selectAsset(card.dataset.id);
    });
  });
}

async function toggleFavorite(assetId) {
  const item = state.items.find((x) => x.id === assetId) || (state.selectedAsset?.id === assetId ? state.selectedAsset : null);
  if (!item) return;
  const res = await fetch(`/api/assets/${encodeURIComponent(assetId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ featured: !item.featured }),
  });
  if (!res.ok) return showToast('更新收藏失败');
  const data = await res.json();
  if (state.selectedId === assetId) fillInspector(data.asset, false);
  fetchAssets();
}

async function selectAsset(assetId) {
  state.selectedId = assetId;
  document.querySelectorAll('.asset-card').forEach((el) => {
    el.classList.toggle('selected', el.dataset.id === assetId);
  });

  const res = await fetch(`/api/assets/${encodeURIComponent(assetId)}`);
  if (!res.ok) {
    showToast('读取资产详情失败');
    return;
  }
  const { asset } = await res.json();
  fillInspector(asset, true);
}

function symAxisToOption(axis) {
  if (!Array.isArray(axis) || axis.length !== 3) return 'none';
  const [x, y, z] = axis.map((v) => Math.abs(Number(v)));
  if (y >= x && y >= z && y > 0.5) return 'y';
  if (z >= x && z >= y && z > 0.5) return 'z';
  if (x > 0.5) return 'x';
  return 'none';
}

function optionToSymAxis(opt) {
  if (opt === 'x') return [1.0, 0.0, 0.0];
  if (opt === 'y') return [0.0, 1.0, 0.0];
  if (opt === 'z') return [0.0, 0.0, 1.0];
  return null;
}

async function fillInspector(asset, loadMesh = true) {
  state.selectedAsset = asset;
  $('inspectorEmpty').classList.add('hidden');
  $('inspectorBody').classList.remove('hidden');

  const badges = [
    `<span class="badge badge-${escapeHtml(asset.source)}">${escapeHtml(SOURCE_LABELS[asset.source] || asset.source)}</span>`,
    `<span class="badge">${escapeHtml(asset.category)}</span>`,
  ];
  if (asset.capacity_spec) badges.push(`<span class="badge badge-cap">${escapeHtml(asset.capacity_spec)}</span>`);
  if (asset.has_template_bank) badges.push(`<span class="badge badge-curated">已建 600 模板库</span>`);
  $('inspBadges').innerHTML = badges.join('');

  $('inspTitle').textContent = asset.name_zh || asset.name;
  $('inspSubtitle').textContent = `${asset.id}  ·  ${asset.source_ref || ''}`;

  const favBtn = $('btnFavToggle');
  favBtn.textContent = asset.featured ? '★' : '☆';
  favBtn.classList.toggle('fav-on', !!asset.featured);

  $('kpiExtents').textContent = formatExtents(asset.extents_mm);
  $('kpiMaxExt').textContent = asset.max_extent_mm > 0 ? `${asset.max_extent_mm} mm` : '-';
  $('kpiDiam').textContent = asset.diameter_mm > 0 ? `${asset.diameter_mm} mm` : '-';

  $('fNameZh').value = asset.name_zh || '';
  $('fName').value = asset.name || '';
  $('fCategory').value = asset.category || '';
  $('fCapacity').value = asset.capacity_spec || '';
  $('fMass').value = asset.mass_kg ?? '';
  $('fRescaleMm').value = '';
  $('fPattern').value = asset.pattern_notes || '';
  $('fColors').value = (asset.colors || []).join(', ');
  $('fMaterials').value = (asset.materials || []).join(', ');
  $('fShapes').value = (asset.shapes || []).join(', ');
  $('fDescription').value = asset.description || '';
  $('fPrompts').value = (asset.prompts || []).join(', ');
  $('fSymmetry').value = symAxisToOption(asset.symmetry_axis);

  $('btnDownloadGlb').href = `/api/assets/${encodeURIComponent(asset.id)}/mesh`;
  $('btnDeleteAsset').classList.toggle('hidden', !asset.is_custom);

  if (!viewer) {
    viewer = new AssetViewer3D($('viewerContainer'));
  }
  viewer.resize();

  if (loadMesh) {
    const hadThumb = asset.has_thumb;
    const hadGlb = asset.has_normalized_glb;
    await viewer.loadAsset(asset);
    // Refresh metadata & card thumb if backend converted USDZ / rendered thumb on demand
    if (!hadGlb || !hadThumb) {
      const r2 = await fetch(`/api/assets/${encodeURIComponent(asset.id)}`);
      if (r2.ok) {
        const d2 = await r2.json();
        fillInspector(d2.asset, false);
        fetchAssets();
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Event Wiring
// ---------------------------------------------------------------------------
let searchTimer = null;
$('searchInput').addEventListener('input', (e) => {
  state.q = e.target.value;
  $('btnClearSearch').classList.toggle('hidden', !state.q);
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    state.page = 1;
    fetchAssets();
  }, 160);
});

$('btnClearSearch').addEventListener('click', () => {
  $('searchInput').value = '';
  state.q = '';
  $('btnClearSearch').classList.add('hidden');
  state.page = 1;
  fetchAssets();
});

$('quickHints').querySelectorAll('.hint-chip').forEach((btn) => {
  btn.addEventListener('click', () => {
    const q = btn.dataset.q || '';
    $('searchInput').value = q;
    state.q = q;
    $('btnClearSearch').classList.remove('hidden');
    state.page = 1;
    fetchAssets();
  });
});

$('sourceTabs').querySelectorAll('.pill-tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    $('sourceTabs').querySelectorAll('.pill-tab').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    state.source = btn.dataset.source;
    state.page = 1;
    fetchAssets();
  });
});

$('categorySelect').addEventListener('change', (e) => {
  state.category = e.target.value;
  state.page = 1;
  fetchAssets();
});

$('sortSelect').addEventListener('change', (e) => {
  state.sort = e.target.value;
  state.page = 1;
  fetchAssets();
});

for (const [id, key] of [['minSizeInput', 'minSize'], ['maxSizeInput', 'maxSize']]) {
  $(id).addEventListener('change', (e) => {
    state[key] = e.target.value.trim();
    state.page = 1;
    fetchAssets();
  });
}

$('chkFeatured').addEventListener('change', (e) => {
  state.featuredOnly = e.target.checked;
  state.page = 1;
  fetchAssets();
});
$('chkReady').addEventListener('change', (e) => {
  state.readyOnly = e.target.checked;
  state.page = 1;
  fetchAssets();
});

$('btnFavToggle').addEventListener('click', () => {
  if (state.selectedId) toggleFavorite(state.selectedId);
});

// Viewer toggles
$('vBtnBbox').addEventListener('click', (e) => {
  const on = !e.currentTarget.classList.contains('active');
  e.currentTarget.classList.toggle('active', on);
  viewer?.setBbox(on);
});
$('vBtnWire').addEventListener('click', (e) => {
  const on = !e.currentTarget.classList.contains('active');
  e.currentTarget.classList.toggle('active', on);
  viewer?.setWireframe(on);
});
$('vBtnAxes').addEventListener('click', (e) => {
  const on = !e.currentTarget.classList.contains('active');
  e.currentTarget.classList.toggle('active', on);
  viewer?.setAxes(on);
});
$('vBtnSpin').addEventListener('click', (e) => {
  const on = !e.currentTarget.classList.contains('active');
  e.currentTarget.classList.toggle('active', on);
  viewer?.setSpin(on);
});
$('vBtnReset').addEventListener('click', () => viewer?.resetCamera());

// Save specs
$('specForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!state.selectedId) return;
  const btn = $('btnSaveSpec');
  btn.disabled = true;
  const rescaleVal = $('fRescaleMm').value.trim();
  const payload = {
    name_zh: $('fNameZh').value.trim(),
    name: $('fName').value.trim(),
    category: $('fCategory').value.trim(),
    capacity_spec: $('fCapacity').value.trim(),
    mass_kg: $('fMass').value.trim() === '' ? null : Number($('fMass').value),
    pattern_notes: $('fPattern').value.trim(),
    colors: $('fColors').value,
    materials: $('fMaterials').value,
    shapes: $('fShapes').value,
    description: $('fDescription').value.trim(),
    prompts: $('fPrompts').value,
    symmetry_axis: optionToSymAxis($('fSymmetry').value),
  };
  if (rescaleVal !== '') payload.target_max_extent_mm = Number(rescaleVal);

  try {
    const res = await fetch(`/api/assets/${encodeURIComponent(state.selectedId)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || '保存失败');
    showToast(rescaleVal ? '规格与新尺寸已保存，已重新生成标准网格' : '规格已保存');
    await fillInspector(data.asset, Boolean(rescaleVal));
    fetchAssets();
  } catch (err) {
    showToast(`错误：${err.message}`, 3500);
  } finally {
    btn.disabled = false;
  }
});

// Build template bank
$('btnBuildBank').addEventListener('click', async () => {
  if (!state.selectedId) return;
  const btn = $('btnBuildBank');
  btn.disabled = true;
  btn.textContent = '建库中 (~1-3s)...';
  try {
    const res = await fetch(`/api/assets/${encodeURIComponent(state.selectedId)}/build-bank`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || '模板库构建失败');
    showToast(`600 视角模板库已就绪（耗时 ${data.elapsed_s}s）`);
    fillInspector(data.asset, false);
    fetchAssets();
  } catch (err) {
    showToast(`构建失败：${err.message}`, 3500);
  } finally {
    btn.disabled = false;
    btn.textContent = '预建 600 模板库';
  }
});

// Delete custom asset
$('btnDeleteAsset').addEventListener('click', async () => {
  if (!state.selectedId || !state.selectedAsset?.is_custom) return;
  if (!confirm(`确定删除自定义资产「${state.selectedAsset.name_zh || state.selectedAsset.name}」吗？`)) return;
  const res = await fetch(`/api/assets/${encodeURIComponent(state.selectedId)}`, { method: 'DELETE' });
  if (!res.ok) {
    const d = await res.json().catch(() => ({}));
    return showToast(d.detail || '删除失败');
  }
  showToast('已删除自定义资产');
  state.selectedId = null;
  state.selectedAsset = null;
  $('inspectorBody').classList.add('hidden');
  $('inspectorEmpty').classList.remove('hidden');
  fetchAssets();
});

// Reindex
$('btnReindex').addEventListener('click', async () => {
  const btn = $('btnReindex');
  btn.disabled = true;
  btn.textContent = '扫描中...';
  try {
    const res = await fetch('/api/assets/reindex', { method: 'POST' });
    const d = await res.json();
    if (!res.ok) throw new Error(d.detail || '扫描失败');
    state.categoriesLoaded = false;
    showToast(`重新索引完成：共 ${d.count} 件资产（${d.elapsed_s}s）`);
    fetchAssets();
  } catch (err) {
    showToast(`失败：${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = '重新索引';
  }
});

// Upload Modal
const uploadModal = $('uploadModal');
$('btnOpenUpload').addEventListener('click', () => uploadModal.classList.remove('hidden'));
for (const id of ['btnCloseUpload', 'btnCancelUpload']) {
  $(id).addEventListener('click', () => uploadModal.classList.add('hidden'));
}
$('uploadUnitMode').addEventListener('change', (e) => {
  $('uploadTargetWrap').classList.toggle('hidden', e.target.value !== 'target');
});
$('uploadFile').addEventListener('change', (e) => {
  const f = e.target.files?.[0];
  $('uploadFileName').textContent = f ? `${f.name} (${(f.size / 1024 / 1024).toFixed(2)} MB)` : '尚未选择文件';
});
$('uploadForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = $('btnSubmitUpload');
  btn.disabled = true;
  btn.textContent = '规范化入库中...';
  try {
    const fd = new FormData($('uploadForm'));
    const f = $('uploadFile').files?.[0];
    if (!f) throw new Error('请选择 3D 文件');
    fd.set('file', f);
    const res = await fetch('/api/assets/upload', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || '上传失败');
    uploadModal.classList.add('hidden');
    $('uploadForm').reset();
    $('uploadFileName').textContent = '尚未选择文件';
    $('uploadTargetWrap').classList.add('hidden');
    state.categoriesLoaded = false;
    showToast(`已入库：${data.asset.name_zh || data.asset.name}`);
    await fetchAssets();
    selectAsset(data.asset.id);
  } catch (err) {
    showToast(`导入失败：${err.message}`, 4000);
  } finally {
    btn.disabled = false;
    btn.textContent = '规范化并入库';
  }
});

// Clone Modal
const cloneModal = $('cloneModal');
$('btnOpenClone').addEventListener('click', () => {
  const a = state.selectedAsset;
  if (!a) return;
  $('cNameZh').value = a.name_zh ? `${a.name_zh} (新尺寸)` : `${a.name} (新尺寸)`;
  $('cName').value = `${a.name} (Custom Size)`;
  $('cCapacity').value = a.capacity_spec || '';
  $('cTargetMm').value = a.max_extent_mm > 0 ? Math.round(a.max_extent_mm) : '';
  $('cPattern').value = a.pattern_notes || '';
  cloneModal.classList.remove('hidden');
});
for (const id of ['btnCloseClone', 'btnCancelClone']) {
  $(id).addEventListener('click', () => cloneModal.classList.add('hidden'));
}
$('cloneForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!state.selectedId) return;
  const btn = $('btnSubmitClone');
  btn.disabled = true;
  try {
    const body = {
      name: $('cName').value.trim(),
      name_zh: $('cNameZh').value.trim(),
      capacity_spec: $('cCapacity').value.trim(),
      pattern_notes: $('cPattern').value.trim(),
      target_max_extent_mm: $('cTargetMm').value.trim() ? Number($('cTargetMm').value) : null,
    };
    const res = await fetch(`/api/assets/${encodeURIComponent(state.selectedId)}/clone`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || '复制失败');
    cloneModal.classList.add('hidden');
    state.categoriesLoaded = false;
    showToast(`已创建新尺寸副本：${data.asset.name_zh || data.asset.name}`);
    await fetchAssets();
    selectAsset(data.asset.id);
  } catch (err) {
    showToast(`复制失败：${err.message}`, 3500);
  } finally {
    btn.disabled = false;
  }
});

// ---------------------------------------------------------------------------
// View switching & Live Tracking Integration
// ---------------------------------------------------------------------------
let liveApp = null;

function switchView(viewName) {
  const isTrack = viewName === 'tracking';
  $('assetView').classList.toggle('hidden', isTrack);
  $('trackingView').classList.toggle('hidden', !isTrack);
  $('tabAssets').classList.toggle('active', !isTrack);
  $('tabTracking').classList.toggle('active', isTrack);
  if (isTrack) {
    if (!liveApp) {
      liveApp = new LiveTrackerApp({
        onPickAssetClick: () => switchView('assets'),
        showToast,
      });
      liveApp.init();
    }
    requestAnimationFrame(() => liveApp.resize());
  }
}

async function startTrackingAssetById(assetId) {
  const res = await fetch(`/api/assets/${encodeURIComponent(assetId)}`);
  if (!res.ok) {
    showToast('读取资产失败');
    return;
  }
  const { asset } = await res.json();
  switchView('tracking');
  await liveApp.selectAsset(asset);
}

$('tabAssets').addEventListener('click', () => switchView('assets'));
$('tabTracking').addEventListener('click', () => switchView('tracking'));
$('btnTrackThisAsset').addEventListener('click', () => {
  if (state.selectedAsset) {
    switchView('tracking');
    liveApp.selectAsset(state.selectedAsset);
  }
});

// Initial load
fetchAssets();
