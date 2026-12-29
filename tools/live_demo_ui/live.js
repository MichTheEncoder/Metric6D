import * as THREE from 'three';
import { OrbitControls } from '/vendor/three/OrbitControls.js';
import { GLTFLoader } from '/vendor/three/GLTFLoader.js';

const $ = (id) => document.getElementById(id);

const TRACK_PALETTE = [
  0x00e5ff, // electric cyan
  0x38ff94, // neon mint
  0xff9138, // tangerine
  0xa880ff, // violet
  0xff5692, // coral
  0xffda48, // gold
];

const SINGLE_MINT_COLOR = new THREE.Vector3(64 / 255, 255 / 255, 158 / 255); // #40ff9e (video_demo.py)
const STUDIO_EDGE_TINT = new THREE.Vector3(92 / 255, 240 / 255, 198 / 255);  // #5cf0c6 (compose_studio_3d)
const GUIDE_CYAN_COLOR = new THREE.Vector3(0.0, 229 / 255, 1.0);             // #00e5ff

function hexToSrgbVec3(hex) {
  return new THREE.Vector3(((hex >> 16) & 255) / 255, ((hex >> 8) & 255) / 255, (hex & 255) / 255);
}

// ---------------------------------------------------------------------------
// Exact OpenCV -> Three.js projection & pose conversion (matches live_engine.py)
// ---------------------------------------------------------------------------
export function cvPoseToThreeMatrix(R, t) {
  // diag(1, -1, -1, 1) @ [R | t; 0 1]
  const m = new THREE.Matrix4();
  m.set(
    R[0][0], R[0][1], R[0][2], t[0],
    -R[1][0], -R[1][1], -R[1][2], -t[1],
    -R[2][0], -R[2][1], -R[2][2], -t[2],
    0, 0, 0, 1
  );
  return m;
}

export function cvIntrinsicsToThreeProjection(K, w, h, near = 10.0, far = 20000.0) {
  const fx = K[0][0];
  const fy = K[1][1];
  const cx = K[0][2];
  const cy = K[1][2];
  const p = new THREE.Matrix4();
  p.set(
    (2 * fx) / w, 0, -(2 * cx - w) / w, 0,
    0, (2 * fy) / h, -(h - 2 * cy) / h, 0,
    0, 0, -(far + near) / (far - near), -(2 * far * near) / (far - near),
    0, 0, -1, 0
  );
  return p;
}

function estimateKFromFov(w, h, fovDeg) {
  const f = (0.5 * w) / Math.tan(0.5 * ((fovDeg * Math.PI) / 180));
  return [
    [f, 0, 0.5 * w],
    [0, f, 0.5 * h],
    [0, 0, 1],
  ];
}

// ---------------------------------------------------------------------------
// Cinema Screen-Space Depth + Normal Sobel Silhouette/Crease Glow Composer
// Replicates src/metric6d/demo/renderer.py (compose_pose_overlay / compose_studio_3d)
// at 60 FPS in WebGL with zero CPU EdgesGeometry cost even on 145K+ tri scans.
// ---------------------------------------------------------------------------
const GBUF_VERT = `
  varying vec3 vViewNormal;
  varying float vLinearDepth;
  void main() {
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vec3 vn = normalMatrix * normal;
    float vLen = length(vn);
    vViewNormal = (vLen > 1e-5) ? (vn / vLen) : vec3(0.0, 0.0, 1.0);
    vLinearDepth = max(10.0, -mvPos.z);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const GBUF_FRAG = `
  uniform float uSlot;
  varying vec3 vViewNormal;
  varying float vLinearDepth;
  void main() {
    vec3 n = normalize(vViewNormal);
    if (!gl_FrontFacing) n = -n;
    float logD = clamp(log2(clamp(vLinearDepth, 40.0, 5120.0) / 40.0) / 7.0, 0.0, 1.0);
    gl_FragColor = vec4(n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, logD, uSlot);
  }
`;

const QUAD_VERT = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position.xy, 0.0, 1.0);
  }
`;

const EDGE_EXTRACT_FRAG = `
  uniform sampler2D tGbuf;
  uniform vec2 uTexel;
  uniform vec3 uPalette[6];
  uniform vec3 uUniformColor;
  uniform float uUseUniformColor;
  varying vec2 vUv;

  vec3 decodeNormal(vec4 g) {
    vec2 xy = g.rg * 2.0 - 1.0;
    float z = sqrt(max(0.0, 1.0 - dot(xy, xy)));
    return vec3(xy, z);
  }

  vec3 slotToColor(float slot) {
    int idx = int(floor(slot * 255.0 + 0.5));
    if (idx == 7) return vec3(0.0, 0.898, 1.0);
    if (uUseUniformColor > 0.5) return uUniformColor;
    vec3 base = uPalette[0];
    if (idx == 2) base = uPalette[1];
    else if (idx == 3) base = uPalette[2];
    else if (idx == 4) base = uPalette[3];
    else if (idx == 5) base = uPalette[4];
    else if (idx >= 6) base = uPalette[5];
    return clamp(base * 1.18 + vec3(0.21), 0.0, 1.0);
  }

  void main() {
    vec4 c  = texture2D(tGbuf, vUv);
    vec4 l  = texture2D(tGbuf, vUv + vec2(-uTexel.x, 0.0));
    vec4 r  = texture2D(tGbuf, vUv + vec2( uTexel.x, 0.0));
    vec4 u  = texture2D(tGbuf, vUv + vec2(0.0,  uTexel.y));
    vec4 d  = texture2D(tGbuf, vUv + vec2(0.0, -uTexel.y));

    float fg = step(0.002, c.a);
    float outer = 0.0;
    float colorSlot = c.a;

    if (fg > 0.5) {
      if (abs(l.a - c.a) > 0.002 || abs(r.a - c.a) > 0.002 ||
          abs(u.a - c.a) > 0.002 || abs(d.a - c.a) > 0.002) {
        outer = 1.0;
      }
    } else {
      // 1-pixel outer expansion for crisp 2px silhouette contour (matches cv2.dilate 2x2)
      float adjSlot = max(max(l.a, r.a), max(u.a, d.a));
      if (adjSlot > 0.002) {
        outer = 0.92;
        colorSlot = adjSlot;
      }
    }

    float crease = 0.0;
    if (fg > 0.5 && outer < 0.5) {
      vec4 tl = texture2D(tGbuf, vUv + vec2(-uTexel.x,  uTexel.y));
      vec4 tr = texture2D(tGbuf, vUv + vec2( uTexel.x,  uTexel.y));
      vec4 bl = texture2D(tGbuf, vUv + vec2(-uTexel.x, -uTexel.y));
      vec4 br = texture2D(tGbuf, vUv + vec2( uTexel.x, -uTexel.y));
      bool sameInst =
        abs(tl.a - c.a) < 0.002 && abs(tr.a - c.a) < 0.002 &&
        abs(bl.a - c.a) < 0.002 && abs(br.a - c.a) < 0.002;
      if (sameInst) {
        // 3x3 Sobel on surface normals & log-depth (matches renderer.py)
        vec3 nTL = decodeNormal(tl), nU = decodeNormal(u), nTR = decodeNormal(tr);
        vec3 nL  = decodeNormal(l),                        nR  = decodeNormal(r);
        vec3 nBL = decodeNormal(bl), nD = decodeNormal(d), nBR = decodeNormal(br);

        vec3 gxN = (-nTL + nTR - 2.0 * nL + 2.0 * nR - nBL + nBR) * 0.125;
        vec3 gyN = (-nTL - 2.0 * nU - nTR + nBL + 2.0 * nD + nBR) * 0.125;
        float nMag = sqrt(dot(gxN, gxN) + dot(gyN, gyN));

        float gxD = (-tl.b + tr.b - 2.0 * l.b + 2.0 * r.b - bl.b + br.b) * 0.125;
        float gyD = (-tl.b - 2.0 * u.b - tr.b + bl.b + 2.0 * d.b + br.b) * 0.125;
        float dMag = sqrt(gxD * gxD + gyD * gyD);

        float sharpN = smoothstep(0.22, 0.34, nMag);
        float sharpD = smoothstep(0.008, 0.016, dMag);
        crease = max(sharpN, sharpD);
      }
    }

    float edge = max(outer, crease);
    if (edge < 0.01) {
      gl_FragColor = vec4(0.0);
    } else {
      vec3 ec = slotToColor(colorSlot);
      // Store premultiplied so linear blur sampling has zero dark fringes
      gl_FragColor = vec4(ec * edge, edge);
    }
  }
`;

const CINEMA_COMP_FRAG = `
  uniform sampler2D tAlbedo;
  uniform sampler2D tGbuf;
  uniform sampler2D tEdge;
  uniform vec2 uTexel;
  uniform float uShowFill;
  uniform float uShowEdges;
  uniform float uFillAlpha;
  uniform float uEdgeAlpha;
  uniform float uEdgeGlow;
  uniform float uRimStrength;
  uniform vec3 uRimColor;
  varying vec2 vUv;

  void main() {
    vec4 g = texture2D(tGbuf, vUv);
    float fg = step(0.002, g.a);
    float isGuide = step(6.5 / 255.0, g.a);

    vec3 col = vec3(0.0);
    float a = 0.0;

    if (fg > 0.5 && uShowFill > 0.5) {
      vec3 linAlb = texture2D(tAlbedo, vUv).rgb;
      vec3 srgb = pow(clamp(linAlb, 0.0, 1.0), vec3(1.0 / 2.2));
      // Lift very dark albedo slightly so CAD geometry stays legible (matches shade_studio)
      srgb = clamp(vec3(0.14) + 0.86 * srgb, 0.0, 1.0);
      vec2 nxy = g.rg * 2.0 - 1.0;
      float nz = sqrt(max(0.0, 1.0 - dot(nxy, nxy)));
      float rim = pow(1.0 - nz, 2.6);
      vec3 rimTint = (isGuide > 0.5) ? vec3(0.0, 0.90, 1.0) : uRimColor;
      col = clamp(srgb + uRimStrength * rim * rimTint, 0.0, 1.0);
      if (isGuide > 0.5) {
        col = mix(vec3(0.0, 0.82, 1.0), col, 0.35);
        a = clamp(0.12 + rim * 0.22, 0.0, 0.38);
      } else {
        a = (uFillAlpha > 0.9) ? 1.0 : clamp(uFillAlpha + rim * 0.16, 0.0, 0.42);
      }
    }

    if (uShowEdges > 0.5) {
      // Crisp anti-aliased edge core (5-tap cross at 0.75px)
      vec4 e0 = texture2D(tEdge, vUv);
      vec4 eCore = e0 * 0.56
        + (texture2D(tEdge, vUv + vec2( uTexel.x * 0.75, 0.0))
         + texture2D(tEdge, vUv + vec2(-uTexel.x * 0.75, 0.0))
         + texture2D(tEdge, vUv + vec2(0.0,  uTexel.y * 0.75))
         + texture2D(tEdge, vUv + vec2(0.0, -uTexel.y * 0.75))) * 0.11;

      // Soft neon glow halo (12-tap two-ring circular Gaussian kernel)
      vec4 glowAcc = vec4(0.0);
      if (uEdgeGlow > 0.01) {
        vec2 r1 = uTexel * 2.1;
        vec2 r2 = uTexel * 4.3;
        glowAcc += texture2D(tEdge, vUv + vec2( 1.0,  0.0) * r1) * 0.105;
        glowAcc += texture2D(tEdge, vUv + vec2(-1.0,  0.0) * r1) * 0.105;
        glowAcc += texture2D(tEdge, vUv + vec2( 0.5,  0.866) * r1) * 0.105;
        glowAcc += texture2D(tEdge, vUv + vec2(-0.5,  0.866) * r1) * 0.105;
        glowAcc += texture2D(tEdge, vUv + vec2( 0.5, -0.866) * r1) * 0.105;
        glowAcc += texture2D(tEdge, vUv + vec2(-0.5, -0.866) * r1) * 0.105;

        glowAcc += texture2D(tEdge, vUv + vec2( 0.866,  0.5) * r2) * 0.062;
        glowAcc += texture2D(tEdge, vUv + vec2(-0.866,  0.5) * r2) * 0.062;
        glowAcc += texture2D(tEdge, vUv + vec2( 0.866, -0.5) * r2) * 0.062;
        glowAcc += texture2D(tEdge, vUv + vec2(-0.866, -0.5) * r2) * 0.062;
        glowAcc += texture2D(tEdge, vUv + vec2( 0.0,  1.0) * r2) * 0.062;
        glowAcc += texture2D(tEdge, vUv + vec2( 0.0, -1.0) * r2) * 0.062;
      }

      float glowA = clamp(glowAcc.a * 1.45, 0.0, 0.65) * uEdgeGlow;
      if (glowA > 0.002) {
        vec3 glowCol = glowAcc.rgb / max(glowAcc.a, 1e-4);
        float a1 = glowA + a * (1.0 - glowA);
        col = (glowCol * glowA + col * a * (1.0 - glowA)) / max(a1, 1e-4);
        a = a1;
      }

      float coreA = clamp(eCore.a * 1.38, 0.0, 1.0) * uEdgeAlpha;
      if (coreA > 0.002) {
        vec3 coreCol = eCore.rgb / max(eCore.a, 1e-4);
        vec3 brightCore = mix(coreCol, vec3(1.0), 0.20);
        float a2 = coreA + a * (1.0 - coreA);
        col = (brightCore * coreA + col * a * (1.0 - coreA)) / max(a2, 1e-4);
        a = a2;
      }
    }

    if (a < 0.002) discard;
    gl_FragColor = vec4(clamp(col, 0.0, 1.0), clamp(a, 0.0, 1.0));
  }
`;

class CinemaEdgeComposer {
  constructor(width, height, opts = {}) {
    const w = Math.max(2, Math.round(width));
    const h = Math.max(2, Math.round(height));
    this.albedoRT = new THREE.WebGLRenderTarget(w, h, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      type: THREE.UnsignedByteType,
    });
    this.gbufRT = new THREE.WebGLRenderTarget(w, h, {
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      type: THREE.UnsignedByteType,
    });
    this.edgeRT = new THREE.WebGLRenderTarget(w, h, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      type: THREE.UnsignedByteType,
    });

    this.quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    const quadGeo = new THREE.PlaneGeometry(2, 2);
    const paletteVecs = TRACK_PALETTE.map(hexToSrgbVec3);

    this.edgeMat = new THREE.ShaderMaterial({
      vertexShader: QUAD_VERT,
      fragmentShader: EDGE_EXTRACT_FRAG,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        tGbuf: { value: this.gbufRT.texture },
        uTexel: { value: new THREE.Vector2(1 / w, 1 / h) },
        uPalette: { value: paletteVecs },
        uUniformColor: { value: (opts.uniformColor || SINGLE_MINT_COLOR).clone() },
        uUseUniformColor: { value: opts.useUniformColor ? 1.0 : 0.0 },
      },
    });
    this.edgeScene = new THREE.Scene();
    this.edgeScene.add(new THREE.Mesh(quadGeo, this.edgeMat));

    this.compMat = new THREE.ShaderMaterial({
      vertexShader: QUAD_VERT,
      fragmentShader: CINEMA_COMP_FRAG,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        tAlbedo: { value: this.albedoRT.texture },
        tGbuf: { value: this.gbufRT.texture },
        tEdge: { value: this.edgeRT.texture },
        uTexel: { value: new THREE.Vector2(1 / w, 1 / h) },
        uShowFill: { value: 1.0 },
        uShowEdges: { value: 1.0 },
        uFillAlpha: { value: opts.fillAlpha ?? 0.16 },
        uEdgeAlpha: { value: opts.edgeAlpha ?? 0.96 },
        uEdgeGlow: { value: opts.edgeGlow ?? 0.72 },
        uRimStrength: { value: opts.rimStrength ?? 0.34 },
        uRimColor: { value: new THREE.Vector3(0.52, 0.82, 1.0) },
      },
    });
    this.compScene = new THREE.Scene();
    this.compScene.add(new THREE.Mesh(quadGeo, this.compMat));
  }

  resize(width, height) {
    const w = Math.max(2, Math.round(width));
    const h = Math.max(2, Math.round(height));
    this.albedoRT.setSize(w, h);
    this.gbufRT.setSize(w, h);
    this.edgeRT.setSize(w, h);
    this.edgeMat.uniforms.uTexel.value.set(1 / w, 1 / h);
    this.compMat.uniforms.uTexel.value.set(1 / w, 1 / h);
  }

  render(renderer, albedoScene, gbufScene, camera, opts = {}) {
    if (opts.useUniformColor !== undefined) {
      this.edgeMat.uniforms.uUseUniformColor.value = opts.useUniformColor ? 1.0 : 0.0;
    }
    if (opts.uniformColor) {
      this.edgeMat.uniforms.uUniformColor.value.copy(opts.uniformColor);
    }
    if (opts.showFill !== undefined) {
      this.compMat.uniforms.uShowFill.value = opts.showFill ? 1.0 : 0.0;
    }
    if (opts.showEdges !== undefined) {
      this.compMat.uniforms.uShowEdges.value = opts.showEdges ? 1.0 : 0.0;
    }

    const prevAutoClear = renderer.autoClear;
    renderer.autoClear = true;

    if (this.compMat.uniforms.uShowFill.value > 0.5) {
      renderer.setRenderTarget(this.albedoRT);
      renderer.setClearColor(0x000000, 0);
      renderer.render(albedoScene, camera);
    }

    renderer.setRenderTarget(this.gbufRT);
    renderer.setClearColor(0x000000, 0);
    renderer.render(gbufScene, camera);

    if (this.compMat.uniforms.uShowEdges.value > 0.5) {
      renderer.setRenderTarget(this.edgeRT);
      renderer.setClearColor(0x000000, 0);
      renderer.render(this.edgeScene, this.quadCam);
    }

    renderer.setRenderTarget(null);
    if (opts.clearScreen !== false) {
      renderer.setClearColor(0x000000, 0);
      renderer.clear();
    } else {
      renderer.autoClear = false;
    }
    renderer.render(this.compScene, this.quadCam);
    renderer.autoClear = prevAutoClear;
  }
}

function createGbufMaterial(slotIdx) {
  return new THREE.ShaderMaterial({
    vertexShader: GBUF_VERT,
    fragmentShader: GBUF_FRAG,
    side: THREE.DoubleSide,
    uniforms: {
      uSlot: { value: slotIdx / 255.0 },
    },
  });
}

function buildTrackPair(templateScene, slotIdx) {
  const solid = new THREE.Group();
  solid.matrixAutoUpdate = false;
  solid.add(templateScene.clone(true));

  const gbufMat = createGbufMaterial(slotIdx);
  const gbuf = new THREE.Group();
  gbuf.matrixAutoUpdate = false;
  const gbufInner = templateScene.clone(true);
  gbufInner.traverse((obj) => {
    if (obj.isMesh) {
      obj.material = gbufMat;
    }
  });
  gbuf.add(gbufInner);
  return { solid, gbuf, gbufMat };
}

function buildBoldAxes3D(axisLen = 55) {
  const grp = new THREE.Group();
  grp.matrixAutoUpdate = false;
  const r = Math.max(1.2, axisLen * 0.036);
  const tipR = r * 1.9;
  const colors = [0xff4c62, 0x40f594, 0x30d2ff];
  const dirs = [
    new THREE.Vector3(1, 0, 0),
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(0, 0, 1),
  ];
  const cylGeo = new THREE.CylinderGeometry(r, r, axisLen, 10);
  const tipGeo = new THREE.SphereGeometry(tipR, 12, 10);
  const up = new THREE.Vector3(0, 1, 0);

  dirs.forEach((dir, i) => {
    const mat = new THREE.MeshBasicMaterial({ color: colors[i] });
    const shaft = new THREE.Mesh(cylGeo, mat);
    shaft.quaternion.setFromUnitVectors(up, dir);
    shaft.position.copy(dir).multiplyScalar(axisLen * 0.5);
    const tip = new THREE.Mesh(tipGeo, mat);
    tip.position.copy(dir).multiplyScalar(axisLen);
    grp.add(shaft, tip);
  });
  const hub = new THREE.Mesh(
    new THREE.SphereGeometry(tipR * 1.05, 12, 10),
    new THREE.MeshBasicMaterial({ color: 0xf5faff })
  );
  grp.add(hub);
  return grp;
}

function buildTurntableGrid(maxRadius = 260) {
  const group = new THREE.Group();
  const nSeg = 72;
  const radii = [0.25, 0.5, 0.75, 1.0].map((f) => f * maxRadius);
  radii.forEach((rad, rIdx) => {
    const pts = [];
    for (let i = 0; i <= nSeg; i++) {
      const a = (i / nSeg) * Math.PI * 2;
      pts.push(new THREE.Vector3(Math.cos(a) * rad, 0, Math.sin(a) * rad));
    }
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({
      color: (rIdx === 1 || rIdx === 3) ? 0x344d73 : 0x1d2b42,
      transparent: true,
      opacity: 0.62,
    });
    group.add(new THREE.Line(geo, mat));
  });
  for (let deg = 0; deg < 180; deg += 30) {
    const a = (deg * Math.PI) / 180;
    const pts = [
      new THREE.Vector3(-Math.cos(a) * maxRadius, 0, -Math.sin(a) * maxRadius),
      new THREE.Vector3(Math.cos(a) * maxRadius, 0, Math.sin(a) * maxRadius),
    ];
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    const mat = new THREE.LineBasicMaterial({
      color: (deg === 0 || deg === 90) ? 0x2e4568 : 0x1a263a,
      transparent: true,
      opacity: 0.55,
    });
    group.add(new THREE.Line(geo, mat));
  }
  return group;
}

function disposeTrackPair(pair) {
  // Note: never dispose geometries cloned from templateScene (shared GPU buffers)
  pair?.gbufMat?.dispose?.();
}

function disposeOwnedGroup(group) {
  if (!group) return;
  const seenGeo = new Set();
  const seenMat = new Set();
  group.traverse((obj) => {
    if (obj.geometry && !seenGeo.has(obj.geometry)) {
      seenGeo.add(obj.geometry);
      obj.geometry.dispose?.();
    }
    const mats = Array.isArray(obj.material) ? obj.material : (obj.material ? [obj.material] : []);
    mats.forEach((m) => {
      if (m && !seenMat.has(m)) {
        seenMat.add(m);
        m.dispose?.();
      }
    });
  });
}

// ---------------------------------------------------------------------------
// Live 6DoF Tracking Controller
// ---------------------------------------------------------------------------
export class LiveTrackerApp {
  constructor({ onPickAssetClick, showToast }) {
    this.onPickAssetClick = onPickAssetClick;
    this.showToast = showToast;

    this.selectedAsset = null;
    this.templateScene = null;
    this.assetDiamMm = 150;
    this.loader = new GLTFLoader();

    this.ws = null;
    this.wsConnected = false;
    this.isStreaming = false;
    this.sourceMode = 'camera'; // 'camera' | 'video'
    this.mediaStream = null;
    this.frameSeq = 0;
    this.lastSendTs = 0;
    this.captureTimer = null;
    this.encoding = false;
    this.serverBusy = false;
    this.serverState = 'IDLE';
    this.awaitingInitialLock = false;
    this.initialLockDeadline = 0;
    this.videoBackpressured = false;
    this.lastVideoTime = 0;
    this.pendingFrames = new Map(); // seq -> { sentTs, bitmap, closed }
    this.streamPoseTimes = [];
    this.rttEmaMs = 0;
    this.hasSyncedFrame = false;

    this.captureCanvas = document.createElement('canvas');
    this.captureCtx = this.captureCanvas.getContext('2d', { willReadFrequently: false });

    this.config = {
      mode: 'auto',
      fov_deg: 62,
      fast_motion: true,
      symmetry_lock: false,
      sync_frames: true,
      max_instances: 1,
      guide_yaw_deg: 0,
      guide_pitch_deg: 12,
      show_fill: true,
      show_edges: true,
      show_axes: true,
      show_hud: false,
      mirror: false,
      resolution: '640x480',
    };

    this.lastPoseMsg = null;
    this.clickRipple = null;
    this.clickContour = null;
    this.clickContourUntil = 0;

    // Three.js Cinema AR overlay scenes & screen-space edge composer
    this.arScene = null;
    this.arGbufScene = null;
    this.arCamera = null;
    this.arRenderer = null;
    this.arComposer = null;
    this.arTrackObjs = new Map(); // tid -> { solid, gbuf, gbufMat, slot }
    this.arGuidePair = null;

    // Three.js Cinema Digital Twin scenes & composer
    this.twinScene = null;
    this.twinGbufScene = null;
    this.twinBgScene = null;
    this.twinAxesScene = null;
    this.twinCamera = null;
    this.twinRenderer = null;
    this.twinComposer = null;
    this.twinControls = null;
    this.twinTrackObjs = new Map(); // tid -> { solid, gbuf, gbufMat, axes }
    this.twinTurntable = null;
    this.twinFramedOnce = false;

    this._initialized = false;
  }

  init() {
    if (this._initialized) return;
    this._initialized = true;
    this._initRenderers();
    this._wireControls();
    this._loadDemoVideos();
    this._enumerateCameras();
    this._animate();
  }

  _initRenderers() {
    // 1. Cinema AR WebGL canvas over <video> / #liveFrameCanvas
    const arCanvas = $('liveArCanvas');
    this.arScene = new THREE.Scene();
    this.arGbufScene = new THREE.Scene();
    this.arCamera = new THREE.PerspectiveCamera(60, 4 / 3, 10, 20000);
    this.arCamera.matrixAutoUpdate = false;
    this.arCamera.matrixWorld.identity();
    this.arCamera.matrixWorldInverse.identity();

    this.arRenderer = new THREE.WebGLRenderer({
      canvas: arCanvas,
      antialias: true,
      alpha: true,
      premultipliedAlpha: false,
      preserveDrawingBuffer: false,
    });
    this.arRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.arRenderer.outputColorSpace = THREE.SRGBColorSpace;
    this.arRenderer.setClearColor(0x000000, 0);

    // 3-point cinema lighting matching shade_studio() in renderer.py
    this.arScene.add(new THREE.HemisphereLight(0xdcebff, 0x263248, 0.95));
    const arKey = new THREE.DirectionalLight(0xfffdf7, 1.45);
    arKey.position.set(-420, 520, 740);
    this.arScene.add(arKey);
    const arFill = new THREE.DirectionalLight(0xbddbff, 0.65);
    arFill.position.set(650, -250, 720);
    this.arScene.add(arFill);

    this.arComposer = new CinemaEdgeComposer(640, 480, {
      fillAlpha: 0.16,
      edgeAlpha: 0.96,
      edgeGlow: 0.72,
      rimStrength: 0.34,
      uniformColor: SINGLE_MINT_COLOR,
      useUniformColor: true,
    });

    // 2. Interactive 3D Digital Twin Studio viewport (matches compose_studio_3d)
    const twinWrap = $('twinContainer');
    this.twinScene = new THREE.Scene();
    this.twinGbufScene = new THREE.Scene();
    this.twinBgScene = new THREE.Scene();
    this.twinAxesScene = new THREE.Scene();
    this.twinCamera = new THREE.PerspectiveCamera(42, 1, 1, 20000);
    this.twinCamera.position.set(-160, 120, -140);
    this.twinRenderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      premultipliedAlpha: false,
    });
    this.twinRenderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    this.twinRenderer.outputColorSpace = THREE.SRGBColorSpace;
    this.twinRenderer.setClearColor(0x000000, 0);
    twinWrap.appendChild(this.twinRenderer.domElement);

    this.twinControls = new OrbitControls(this.twinCamera, this.twinRenderer.domElement);
    this.twinControls.enableDamping = true;
    this.twinControls.dampingFactor = 0.08;
    this.twinControls.target.set(0, 0, -450);

    this.twinScene.add(new THREE.HemisphereLight(0xdcebff, 0x263248, 1.0));
    const tk = new THREE.DirectionalLight(0xfffdf7, 1.5);
    tk.position.set(-420, 520, 740);
    this.twinScene.add(tk);
    const tf = new THREE.DirectionalLight(0xbddbff, 0.7);
    tf.position.set(650, -250, 720);
    this.twinScene.add(tf);

    this.twinComposer = new CinemaEdgeComposer(360, 360, {
      fillAlpha: 1.0,
      edgeAlpha: 0.56,
      edgeGlow: 0.25,
      rimStrength: 0.34,
      uniformColor: STUDIO_EDGE_TINT,
      useUniformColor: true,
    });

    this.twinTurntable = buildTurntableGrid(240);
    this.twinTurntable.position.set(0, -110, -450);
    this.twinBgScene.add(this.twinTurntable);

    window.addEventListener('resize', () => this.resize());
    this.resize();
  }

  resize() {
    const stage = $('liveStage');
    const video = $('liveVideo');
    if (stage && this.arRenderer) {
      const vw = video.videoWidth || 640;
      const vh = video.videoHeight || 480;
      const boxW = Math.max(240, stage.clientWidth);
      const boxH = Math.max(180, stage.clientHeight);
      const scale = Math.min(boxW / vw, boxH / vh);
      const dispW = Math.max(160, Math.round(vw * scale));
      const dispH = Math.max(120, Math.round(vh * scale));

      const frameWrap = $('liveFrameWrap');
      frameWrap.style.width = `${dispW}px`;
      frameWrap.style.height = `${dispH}px`;

      this.arRenderer.setSize(dispW, dispH, false);
      const dpr = this.arRenderer.getPixelRatio();
      this.arComposer?.resize(dispW * dpr, dispH * dpr);

      const frameCanvas = $('liveFrameCanvas');
      if (frameCanvas && (frameCanvas.width !== dispW || frameCanvas.height !== dispH)) {
        frameCanvas.width = dispW;
        frameCanvas.height = dispH;
      }
      const hud = $('liveHudCanvas');
      if (hud.width !== dispW || hud.height !== dispH) {
        hud.width = dispW;
        hud.height = dispH;
      }
    }

    const twinWrap = $('twinContainer');
    if (twinWrap && this.twinRenderer) {
      const tw = Math.max(160, twinWrap.clientWidth);
      const th = Math.max(160, twinWrap.clientHeight);
      this.twinCamera.aspect = tw / th;
      this.twinCamera.updateProjectionMatrix();
      this.twinRenderer.setSize(tw, th, false);
      const tdpr = this.twinRenderer.getPixelRatio();
      this.twinComposer?.resize(tw * tdpr, th * tdpr);
    }
  }

  _wireControls() {
    $('btnChangeAsset').addEventListener('click', () => this.onPickAssetClick?.());
    $('btnPickAssetEmpty').addEventListener('click', () => this.onPickAssetClick?.());

    $('btnStartCam').addEventListener('click', () => this.startCamera());
    $('btnStopStream').addEventListener('click', () => this.stopStream());
    $('btnPlayDemoVideo').addEventListener('click', () => this.startDemoVideo());
    $('liveLocalVideoFile').addEventListener('change', (e) => {
      const f = e.target.files?.[0];
      if (f) this.startLocalVideoFile(f);
    });
    $('liveCamSelect').addEventListener('change', () => {
      if (this.isStreaming && this.sourceMode === 'camera') this.startCamera();
    });
    $('liveResSelect').addEventListener('change', (e) => {
      this.config.resolution = e.target.value;
      if (this.isStreaming && this.sourceMode === 'camera') this.startCamera();
    });

    // Lock-on mode tabs
    $('lockModeSeg').querySelectorAll('.seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        $('lockModeSeg').querySelectorAll('.seg-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        this.config.mode = btn.dataset.mode;
        $('guideControlsWrap').classList.toggle('hidden', this.config.mode !== 'guide');
        this._sendConfig();
      });
    });

    $('btnLockGuideNow').addEventListener('click', () => this._sendWs({ cmd: 'lock_guide' }));
    $('btnResetTrack').addEventListener('click', () => {
      this._clearAllTrackMeshes();
      this._sendWs({ cmd: 'reset' });
    });
    $('btnSnapshot').addEventListener('click', () => this._downloadSnapshot());
    $('btnTwinReset').addEventListener('click', () => {
      this.twinFramedOnce = false;
      if (this.lastPoseMsg?.tracks?.length) {
        this._frameTwinOnTrack(this.lastPoseMsg.tracks[0]);
      } else {
        this.twinCamera.position.set(-140, 110, -140);
        this.twinControls.target.set(0, 0, -450);
        this.twinControls.update();
      }
    });

    // Sliders & toggles
    $('liveFovSlider').addEventListener('input', (e) => {
      const v = Number(e.target.value);
      this.config.fov_deg = v;
      $('liveFovVal').textContent = `${v}°`;
      this._sendConfig();
    });
    $('guideYawSlider').addEventListener('input', (e) => {
      const v = Number(e.target.value);
      this.config.guide_yaw_deg = v;
      $('guideYawVal').textContent = `${v}°`;
      this._sendConfig();
    });
    $('guidePitchSlider').addEventListener('input', (e) => {
      const v = Number(e.target.value);
      this.config.guide_pitch_deg = v;
      $('guidePitchVal').textContent = `${v}°`;
      this._sendConfig();
    });
    $('liveMaxInst').addEventListener('change', (e) => {
      this.config.max_instances = Number(e.target.value);
      this._sendConfig();
    });
    $('chkSyncFrames').addEventListener('change', (e) => {
      this.config.sync_frames = e.target.checked;
      this._updateSyncCanvasVisibility();
    });
    $('chkFastMotion').addEventListener('change', (e) => {
      this.config.fast_motion = e.target.checked;
      this._sendConfig();
    });
    $('chkSymLock').addEventListener('change', (e) => {
      this.config.symmetry_lock = e.target.checked;
      this._sendConfig();
    });
    $('chkShowFill').addEventListener('change', (e) => {
      this.config.show_fill = e.target.checked;
      this._syncOverlayVisibility();
    });
    $('chkShowEdges').addEventListener('change', (e) => {
      this.config.show_edges = e.target.checked;
      this._syncOverlayVisibility();
    });
    $('chkShowAxes').addEventListener('change', (e) => {
      this.config.show_axes = e.target.checked;
      this._syncOverlayVisibility();
    });
    $('chkShowHud').addEventListener('change', (e) => {
      this.config.show_hud = e.target.checked;
    });
    $('chkMirror').addEventListener('change', (e) => {
      this.config.mirror = e.target.checked;
      $('liveFrameWrap').classList.toggle('mirrored', this.config.mirror);
    });

    // Click on live video stage to segment & lock-on
    $('liveFrameWrap').addEventListener('click', (e) => {
      if (!this.isStreaming || !this.selectedAsset) return;
      const rect = $('liveFrameWrap').getBoundingClientRect();
      let xNorm = (e.clientX - rect.left) / Math.max(1, rect.width);
      const yNorm = (e.clientY - rect.top) / Math.max(1, rect.height);
      if (this.config.mirror) xNorm = 1.0 - xNorm;

      if (this.config.mode === 'guide') {
        this._sendWs({ cmd: 'lock_guide' });
        return;
      }
      // In click or auto mode, clicking directly locks the clicked object
      this.clickRipple = { x: xNorm, y: yNorm, ts: performance.now() };
      this._sendWs({
        cmd: 'click',
        x_norm: xNorm,
        y_norm: yNorm,
        replace: this.config.max_instances <= 1,
      });
    });

    // Spacebar shortcut for guide-box lock
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && !$('trackingView').classList.contains('hidden')) {
        if (document.activeElement?.tagName === 'INPUT' || document.activeElement?.tagName === 'TEXTAREA') return;
        if (this.config.mode === 'guide' && this.isStreaming && this.selectedAsset) {
          e.preventDefault();
          this._sendWs({ cmd: 'lock_guide' });
        }
      }
    });
  }

  async _enumerateCameras(preferredId = null) {
    const sel = $('liveCamSelect');
    if (!navigator.mediaDevices?.enumerateDevices) {
      sel.innerHTML = '<option value="">浏览器不支持摄像头枚举（需 localhost / HTTPS）</option>';
      return;
    }
    try {
      const prevVal = preferredId ?? sel.value;
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter((d) => d.kind === 'videoinput');
      sel.innerHTML = '';
      if (!cams.length) {
        sel.innerHTML = '<option value="">未检测到物理摄像头（可用下方测试视频）</option>';
        return;
      }
      const counts = new Map();
      cams.forEach((d) => {
        const k = d.label || '';
        counts.set(k, (counts.get(k) || 0) + 1);
      });
      const seen = new Map();
      cams.forEach((d, idx) => {
        const opt = document.createElement('option');
        opt.value = d.deviceId;
        const base = d.label || `摄像头 #${idx + 1}`;
        const total = counts.get(d.label || '') || 1;
        if (d.label && total > 1) {
          const k = (seen.get(d.label) || 0) + 1;
          seen.set(d.label, k);
          const isRealSenseLast = /realsense/i.test(d.label) && k === total;
          opt.textContent = isRealSenseLast ? `${base} [${k}/${total} · RGB推荐]` : `${base} [${k}/${total}]`;
        } else {
          opt.textContent = base;
        }
        sel.appendChild(opt);
      });
      if (prevVal && cams.some((c) => c.deviceId === prevVal)) {
        sel.value = prevVal;
      } else {
        // Default to the last RealSense RGB node if present
        const rsCams = cams.filter((c) => /realsense/i.test(c.label || ''));
        if (rsCams.length) sel.value = rsCams[rsCams.length - 1].deviceId;
      }
    } catch {
      sel.innerHTML = '<option value="">默认摄像头</option>';
    }
  }

  async _loadDemoVideos() {
    try {
      const res = await fetch('/api/demo-videos');
      if (!res.ok) return;
      const { videos } = await res.json();
      const sel = $('liveDemoVideoSelect');
      sel.innerHTML = '';
      if (!videos || !videos.length) {
        sel.innerHTML = '<option value="">无内置测试视频</option>';
        $('btnPlayDemoVideo').disabled = true;
        return;
      }
      this._demoVideos = videos;
      videos.forEach((v) => {
        const opt = document.createElement('option');
        opt.value = v.id;
        opt.textContent = v.label;
        sel.appendChild(opt);
      });
    } catch {
      // ignore
    }
  }

  // -------------------------------------------------------------------------
  // Asset selection & Three.js template mesh loading
  // -------------------------------------------------------------------------
  async selectAsset(asset) {
    this.selectedAsset = asset;
    this.assetDiamMm = Math.max(40, Number(asset.diameter_mm || asset.max_extent_mm || 150));
    $('liveAssetEmpty').classList.add('hidden');
    $('liveAssetCard').classList.remove('hidden');

    $('liveAssetName').textContent = asset.name_zh || asset.name;
    $('liveAssetMeta').textContent =
      `${Math.round(asset.extents_mm?.[0] || 0)}×${Math.round(asset.extents_mm?.[1] || 0)}×${Math.round(asset.extents_mm?.[2] || 0)} mm` +
      (asset.capacity_spec ? ` · ${asset.capacity_spec}` : '');
    const thumb = $('liveAssetThumb');
    thumb.src = `/api/assets/${encodeURIComponent(asset.id)}/thumb?generate=1&v=${encodeURIComponent(asset.updated_at || '')}`;

    this._setStatusPill('LOADING', '正在加载 3D 网格与追踪模型...');
    this._clearAllTrackMeshes();
    if (this.arGuidePair) {
      this.arScene.remove(this.arGuidePair.solid);
      this.arGbufScene.remove(this.arGuidePair.gbuf);
      disposeTrackPair(this.arGuidePair);
      this.arGuidePair = null;
    }
    if (this.templateScene) {
      disposeOwnedGroup(this.templateScene);
      this.templateScene = null;
    }

    // Load exact normalized millimeter GLB into Three.js for AR overlay & Digital Twin
    const url = `/api/assets/${encodeURIComponent(asset.id)}/mesh?t=${encodeURIComponent(asset.updated_at || Date.now())}`;
    try {
      const gltf = await new Promise((resolve, reject) => this.loader.load(url, resolve, undefined, reject));
      this.templateScene = gltf.scene;
      // Ensure smooth vertex normals exist for clean Screen-Space Sobel crease extraction
      this.templateScene.traverse((obj) => {
        if (obj.isMesh && obj.geometry && !obj.geometry.attributes.normal) {
          obj.geometry.computeVertexNormals();
        }
      });
      this.arGuidePair = buildTrackPair(this.templateScene, 7);
      this.arGuidePair.solid.visible = false;
      this.arGuidePair.gbuf.visible = false;
      this.arScene.add(this.arGuidePair.solid);
      this.arGbufScene.add(this.arGuidePair.gbuf);
      this.twinFramedOnce = false;
      if (this.twinTurntable) {
        this.twinBgScene.remove(this.twinTurntable);
        disposeOwnedGroup(this.twinTurntable);
        this.twinTurntable = buildTurntableGrid(Math.max(180, this.assetDiamMm * 1.15));
        this.twinTurntable.position.set(0, -Math.max(85, this.assetDiamMm * 0.56), -450);
        this.twinBgScene.add(this.twinTurntable);
      }
    } catch (err) {
      this.showToast(`加载 3D 资产网格失败: ${err?.message || err}`, 3500);
      return;
    }

    await this._ensureWs();
    this._sendWs({
      cmd: 'select_asset',
      asset_id: asset.id,
      ...this._serverConfigPayload(),
    });
  }

  _serverConfigPayload() {
    return {
      mode: this.config.mode,
      fov_deg: this.config.fov_deg,
      fast_motion: this.config.fast_motion,
      symmetry_lock: this.config.symmetry_lock,
      max_instances: this.config.max_instances,
      guide_yaw_deg: this.config.guide_yaw_deg,
      guide_pitch_deg: this.config.guide_pitch_deg,
    };
  }

  _sendConfig() {
    this._sendWs({ cmd: 'set_config', ...this._serverConfigPayload() });
  }

  // -------------------------------------------------------------------------
  // WebSocket lifecycle
  // -------------------------------------------------------------------------
  async _ensureWs() {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) return;
    if (this.ws && this.ws.readyState === WebSocket.CONNECTING) {
      await new Promise((r) => setTimeout(r, 250));
      return;
    }
    const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
    const url = `${proto}//${location.host}/ws/track`;
    this.ws = new WebSocket(url);
    this.ws.binaryType = 'arraybuffer';

    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('WebSocket 连接超时')), 6000);
      this.ws.onopen = () => {
        clearTimeout(timer);
        this.wsConnected = true;
        resolve();
      };
      this.ws.onerror = () => {
        clearTimeout(timer);
        reject(new Error('WebSocket 连接失败'));
      };
    });

    this.ws.onclose = () => {
      this.wsConnected = false;
      this.serverBusy = false;
      this._clearPendingFrames();
      this._setStatusPill('IDLE', 'WebSocket 已断开');
    };
    this.ws.onmessage = (ev) => this._onWsMessage(ev);
  }

  _sendWs(obj) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(obj));
    }
  }

  _clearPendingFrames() {
    for (const entry of this.pendingFrames.values()) {
      entry.closed = true;
      entry.bitmap?.close?.();
    }
    this.pendingFrames.clear();
  }

  _updateSyncCanvasVisibility() {
    const fc = $('liveFrameCanvas');
    if (!fc) return;
    const show = Boolean(this.config.sync_frames && this.isStreaming && this.hasSyncedFrame);
    fc.style.opacity = show ? '1' : '0';
  }

  _onWsMessage(ev) {
    if (typeof ev.data !== 'string') return;
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch {
      return;
    }
    if (msg.type === 'pose') {
      this.serverBusy = false;
      this.serverState = msg.state || 'IDLE';
      this.lastPoseMsg = msg;
      this._consumeAckAndDrawFrame(msg.seq);
      this._applyPoseUpdate(msg);
      // Paint AR & HUD in the exact same frame as the synced RGB bitmap (0-frame tearing)
      this._renderArOverlay();
      this._drawHud2D();

      // Zero-queue immediate next-frame pump for live camera tracking (eliminates rAF idle wait)
      if (this.isStreaming && this.sourceMode === 'camera' && this.serverState === 'TRACKING') {
        this._captureAndSend(true);
      }

      // Resume recorded demo video cleanly once initial frame-0 lock finishes or backpressure clears
      if (this.sourceMode === 'video' && this.isStreaming) {
        const video = $('liveVideo');
        if (this.awaitingInitialLock) {
          // Resume immediately if locked, OR if initial SAM3 search finished without finding target on frame 0
          const searchTried = msg.state === 'SEARCHING' && (msg.infer_ms || 0) > 60;
          if (msg.state === 'TRACKING' || this.config.mode === 'click' || searchTried || performance.now() > this.initialLockDeadline) {
            this.awaitingInitialLock = false;
            if (video.paused) video.play().catch(() => {});
          }
        } else if (this.videoBackpressured && this.pendingFrames.size < 3) {
          this.videoBackpressured = false;
          if (video.paused) video.play().catch(() => {});
        }
      }
    } else if (msg.type === 'busy') {
      this.serverBusy = true;
      this._setStatusPill('LOADING', msg.message || '处理中...');
      if (this.sourceMode === 'video' && this.isStreaming) {
        $('liveVideo').pause();
      }
    } else if (msg.type === 'status') {
      this.serverBusy = false;
      this.serverState = msg.state || 'IDLE';
      if (msg.vram_profile) {
        $('liveServerInfo').textContent = `${msg.backbone?.toUpperCase() || 'VITL'} · ${msg.device} · VRAM:${msg.vram_profile}`;
      }
      this._setStatusPill(msg.state || 'IDLE', msg.state === 'SEARCHING' ? '资产已就绪，等待开启摄像头或锁姿' : '');
      if (this.sourceMode === 'video' && this.isStreaming && msg.state === 'SEARCHING') {
        if (this.config.mode !== 'click') {
          this.awaitingInitialLock = true;
          this.initialLockDeadline = performance.now() + 2200;
        }
      }
    } else if (msg.type === 'click_result') {
      this.serverBusy = false;
      if (msg.contour_norm) {
        this.clickContour = msg.contour_norm;
        this.clickContourUntil = performance.now() + 900;
      }
      if (msg.ok && this.sourceMode === 'video' && this.isStreaming) {
        this.awaitingInitialLock = false;
        $('liveVideo').play().catch(() => {});
      }
      if (msg.message) this.showToast(msg.message, 2200);
    } else if (msg.type === 'error') {
      this.serverBusy = false;
      this._clearPendingFrames();
      this.showToast(`服务端错误：${msg.message}`, 4000);
      this._setStatusPill('ERROR', msg.message);
    }
  }

  _consumeAckAndDrawFrame(seq) {
    const now = performance.now();
    // Drop all frames strictly older than seq (superseded by server Drop-Oldest)
    for (const [k, entry] of Array.from(this.pendingFrames.entries())) {
      if (k < seq) {
        entry.closed = true;
        entry.bitmap?.close?.();
        this.pendingFrames.delete(k);
      }
    }
    const matched = this.pendingFrames.get(seq);
    if (matched) {
      this.pendingFrames.delete(seq);
      const rtt = Math.max(0, now - matched.sentTs);
      this.rttEmaMs = this.rttEmaMs > 0 ? this.rttEmaMs * 0.78 + rtt * 0.22 : rtt;
      const rttEl = $('telRtt');
      if (rttEl) rttEl.textContent = `${Math.round(this.rttEmaMs)} ms`;

      if (this.config.sync_frames && matched.bitmap) {
        const fc = $('liveFrameCanvas');
        if (fc && fc.width > 0 && fc.height > 0) {
          const fctx = fc.getContext('2d');
          fctx.drawImage(matched.bitmap, 0, 0, fc.width, fc.height);
          this.hasSyncedFrame = true;
          this._updateSyncCanvasVisibility();
        }
      }
      matched.closed = true;
      matched.bitmap?.close?.();
    }

    // Rolling real end-to-end stream FPS over last 24 pose deliveries
    this.streamPoseTimes.push(now);
    while (this.streamPoseTimes.length > 24) this.streamPoseTimes.shift();
  }

  // -------------------------------------------------------------------------
  // Camera & Demo Video Streaming
  // -------------------------------------------------------------------------
  async startCamera() {
    if (!this.selectedAsset) {
      this.showToast('请先选择一个要追踪的 3D 资产');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      this.showToast('当前浏览器不允许访问摄像头，请使用 http://localhost 或 HTTPS 访问', 4500);
      return;
    }
    this.stopStream();
    const [reqW, reqH] = this.config.resolution.split('x').map(Number);
    const devId = $('liveCamSelect').value;
    const constraints = {
      audio: false,
      video: {
        width: { ideal: reqW || 640 },
        height: { ideal: reqH || 480 },
        frameRate: { ideal: 30 },
        ...(devId ? { deviceId: { exact: devId } } : {}),
      },
    };
    try {
      this.mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
      const activeId = this.mediaStream.getVideoTracks()[0]?.getSettings?.().deviceId || devId || null;
      await this._enumerateCameras(activeId);
      const video = $('liveVideo');
      video.src = '';
      video.srcObject = this.mediaStream;
      video.loop = false;
      await video.play();
      this.sourceMode = 'camera';
      await this._beginStreamingLoop();
    } catch (err) {
      this.showToast(`无法打开摄像头：${err.message}`, 4500);
    }
  }

  async startDemoVideo() {
    const vidId = $('liveDemoVideoSelect').value;
    const item = (this._demoVideos || []).find((v) => v.id === vidId);
    if (!item) return this.showToast('请选择一个测试视频');
    // Auto-select suggested asset if none selected yet
    if (!this.selectedAsset && item.suggested_asset_id) {
      const r = await fetch(`/api/assets/${encodeURIComponent(item.suggested_asset_id)}`);
      if (r.ok) {
        const { asset } = await r.json();
        await this.selectAsset(asset);
      }
    }
    if (item.suggested_fov_deg) {
      this.config.fov_deg = item.suggested_fov_deg;
      $('liveFovSlider').value = String(item.suggested_fov_deg);
      $('liveFovVal').textContent = `${item.suggested_fov_deg}°`;
      this._sendConfig();
    }
    this.stopStream();
    const video = $('liveVideo');
    video.srcObject = null;
    video.src = item.url;
    video.loop = true;
    video.muted = true;
    await video.play();
    this.sourceMode = 'video';
    await this._beginStreamingLoop();
  }

  async startLocalVideoFile(file) {
    if (!this.selectedAsset) {
      this.showToast('请先选择一个要追踪的 3D 资产');
      return;
    }
    this.stopStream();
    const video = $('liveVideo');
    video.srcObject = null;
    video.src = URL.createObjectURL(file);
    video.loop = true;
    video.muted = true;
    await video.play();
    this.sourceMode = 'video';
    await this._beginStreamingLoop();
  }

  async _beginStreamingLoop() {
    await this._ensureWs();
    this._clearPendingFrames();
    this.streamPoseTimes = [];
    this.rttEmaMs = 0;
    this.hasSyncedFrame = false;
    this.encoding = false;
    this.videoBackpressured = false;
    this.lastVideoTime = 0;
    this.awaitingInitialLock = this.sourceMode === 'video' && this.config.mode !== 'click';
    this.initialLockDeadline = performance.now() + 2500;
    if (this.awaitingInitialLock) {
      const video = $('liveVideo');
      video.pause();
      try { video.currentTime = 0; } catch {}
    }
    this._updateSyncCanvasVisibility();

    if (this.selectedAsset) {
      this._sendWs({ cmd: 'select_asset', asset_id: this.selectedAsset.id, ...this._serverConfigPayload() });
    }
    this.isStreaming = true;
    $('liveEmptyHint').classList.add('hidden');
    $('btnStopStream').disabled = false;
    this.resize();
    this._scheduleNextCapture();
  }

  stopStream() {
    this.isStreaming = false;
    this.encoding = false;
    this.serverBusy = false;
    this.awaitingInitialLock = false;
    this.videoBackpressured = false;
    this.hasSyncedFrame = false;
    this._clearPendingFrames();
    this._updateSyncCanvasVisibility();
    if (this.captureTimer) {
      cancelAnimationFrame(this.captureTimer);
      this.captureTimer = null;
    }
    const video = $('liveVideo');
    video.pause();
    video.srcObject = null;
    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach((t) => t.stop());
      this.mediaStream = null;
    }
    $('btnStopStream').disabled = true;
    $('liveEmptyHint').classList.remove('hidden');
    this._clearAllTrackMeshes();
    if (this.arGuidePair) {
      this.arGuidePair.solid.visible = false;
      this.arGuidePair.gbuf.visible = false;
    }
    this._setStatusPill('IDLE', '视频流已停止');
  }

  _scheduleNextCapture() {
    if (!this.isStreaming) return;
    this.captureTimer = requestAnimationFrame(() => this._captureAndSend());
  }

  _captureAndSend(fromAck = false) {
    if (!this.isStreaming) return;
    const video = $('liveVideo');
    const now = performance.now();

    // Evict stale pending entries if connection hiccupped (> 2.5s tracking, > 8s during cold SAM3 search)
    const staleTimeoutMs = this.serverState === 'TRACKING' ? 2500 : 8000;
    for (const [k, entry] of Array.from(this.pendingFrames.entries())) {
      if (now - entry.sentTs > staleTimeoutMs) {
        entry.closed = true;
        entry.bitmap?.close?.();
        this.pendingFrames.delete(k);
      }
    }

    // Detect recorded video loop-back to frame 0 so tracker re-locks cleanly instead of jumping
    if (this.sourceMode === 'video' && video.readyState >= 2) {
      const vt = video.currentTime || 0;
      if (this.lastVideoTime > 0.8 && vt < this.lastVideoTime - 0.6) {
        this._clearPendingFrames();
        this._clearAllTrackMeshes();
        if (this.config.mode !== 'click') {
          this.awaitingInitialLock = true;
          this.initialLockDeadline = performance.now() + 2200;
          video.pause();
        }
        this._sendWs({ cmd: 'reset' });
      }
      this.lastVideoTime = vt;
    }

    const isTracking = this.serverState === 'TRACKING';
    const isCamera = this.sourceMode === 'camera';
    const maxInFlight = isCamera ? 1 : (isTracking ? 2 : 1);
    const targetIntervalMs = (isCamera && isTracking) ? 0 : (isTracking ? 31 : 85);

    // Gentle backpressure on recorded test videos: never race ahead and skip 3+ frames
    if (this.sourceMode === 'video') {
      if (this.awaitingInitialLock || this.serverBusy) {
        if (!video.paused) video.pause();
      } else if (this.pendingFrames.size >= maxInFlight) {
        if (!video.paused) {
          video.pause();
          this.videoBackpressured = true;
        }
      } else if (this.videoBackpressured && this.pendingFrames.size <= 2) {
        this.videoBackpressured = false;
        video.play().catch(() => {});
      }
    }

    const canSend =
      !this.serverBusy &&
      !this.encoding &&
      video.readyState >= 2 &&
      video.videoWidth > 0 &&
      this.ws &&
      this.ws.readyState === WebSocket.OPEN &&
      this.pendingFrames.size < maxInFlight &&
      (now - this.lastSendTs >= targetIntervalMs);

    if (canSend) {
      // Aspect-aware resolution budget (portrait 540x960 -> 360x640, landscape 960x540 -> 640x360)
      const [cfgW, cfgH] = this.config.resolution.split('x').map(Number);
      const longSide = Math.max(cfgW || 640, cfgH || 480);
      const shortSide = Math.min(cfgW || 640, cfgH || 480);
      const isPortrait = video.videoHeight > video.videoWidth;
      const maxW = isPortrait ? shortSide : longSide;
      const maxH = isPortrait ? longSide : shortSide;
      const scale = Math.min(1.0, maxW / video.videoWidth, maxH / video.videoHeight);
      const cw = Math.max(160, Math.round(video.videoWidth * scale));
      const ch = Math.max(120, Math.round(video.videoHeight * scale));
      if (this.captureCanvas.width !== cw || this.captureCanvas.height !== ch) {
        this.captureCanvas.width = cw;
        this.captureCanvas.height = ch;
        this.resize();
      }

      this.captureCtx.drawImage(video, 0, 0, cw, ch);
      this.encoding = true;
      this.lastSendTs = now;
      const seq = ++this.frameSeq;

      const entry = { sentTs: now, bitmap: null, closed: false };
      this.pendingFrames.set(seq, entry);

      // Zero-copy GPU bitmap snapshot for exact 0-frame AR-to-RGB synchronization
      if (this.config.sync_frames && typeof createImageBitmap === 'function') {
        createImageBitmap(this.captureCanvas)
          .then((bmp) => {
            if (entry.closed) {
              bmp.close?.();
            } else {
              entry.bitmap = bmp;
            }
          })
          .catch(() => {});
      }

      this.captureCanvas.toBlob(
        async (blob) => {
          this.encoding = false;
          if (!blob || !this.isStreaming || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
            entry.closed = true;
            entry.bitmap?.close?.();
            this.pendingFrames.delete(seq);
            return;
          }
          const jpgBuf = await blob.arrayBuffer();
          if (!this.isStreaming || !this.ws || this.ws.readyState !== WebSocket.OPEN) {
            entry.closed = true;
            entry.bitmap?.close?.();
            this.pendingFrames.delete(seq);
            return;
          }
          const pkt = new Uint8Array(4 + jpgBuf.byteLength);
          new DataView(pkt.buffer).setUint32(0, seq >>> 0, false);
          pkt.set(new Uint8Array(jpgBuf), 4);
          this.ws.send(pkt.buffer);
        },
        'image/jpeg',
        0.65
      );
    }

    if (!fromAck) {
      this._scheduleNextCapture();
    }
  }

  // -------------------------------------------------------------------------
  // Pose Rendering (Cinema AR Overlay + Digital Twin Studio + 3D Axes HUD)
  // -------------------------------------------------------------------------
  _clearAllTrackMeshes() {
    for (const pair of this.arTrackObjs.values()) {
      this.arScene.remove(pair.solid);
      this.arGbufScene.remove(pair.gbuf);
      disposeTrackPair(pair);
    }
    this.arTrackObjs.clear();
    for (const item of this.twinTrackObjs.values()) {
      this.twinScene.remove(item.solid);
      this.twinGbufScene.remove(item.gbuf);
      if (item.axes) {
        this.twinAxesScene.remove(item.axes);
        disposeOwnedGroup(item.axes);
      }
      disposeTrackPair(item);
    }
    this.twinTrackObjs.clear();
  }

  _syncOverlayVisibility() {
    for (const item of this.twinTrackObjs.values()) {
      if (item.axes) item.axes.visible = this.config.show_axes;
    }
    this._renderArOverlay();
    this._drawHud2D();
  }

  _renderArOverlay() {
    if (!this.arRenderer || !this.arComposer) return;
    const activeCount = Array.from(this.arTrackObjs.values()).filter((p) => p.solid.visible).length;
    const guideVisible = Boolean(this.arGuidePair?.solid.visible);
    if (activeCount === 0 && !guideVisible) {
      this.arRenderer.setRenderTarget(null);
      this.arRenderer.setClearColor(0x000000, 0);
      this.arRenderer.clear();
      return;
    }
    const useSingleMint = activeCount === 1 && !guideVisible;
    this.arComposer.render(this.arRenderer, this.arScene, this.arGbufScene, this.arCamera, {
      useUniformColor: useSingleMint,
      uniformColor: SINGLE_MINT_COLOR,
      showFill: this.config.show_fill || guideVisible,
      showEdges: this.config.show_edges || guideVisible,
      clearScreen: true,
    });
  }

  _renderDigitalTwin() {
    if (!this.twinRenderer || !this.twinComposer) return;
    this.twinControls.update();
    this.twinRenderer.setRenderTarget(null);
    this.twinRenderer.setClearColor(0x000000, 0);
    this.twinRenderer.clear();
    // 1. Circular studio turntable floor grid
    this.twinRenderer.render(this.twinBgScene, this.twinCamera);
    // 2. Studio-lit CAD mesh + crisp glowing rim & geometric crease lines
    const hasTwin = Array.from(this.twinTrackObjs.values()).some((p) => p.solid.visible);
    if (hasTwin) {
      this.twinComposer.render(this.twinRenderer, this.twinScene, this.twinGbufScene, this.twinCamera, {
        useUniformColor: true,
        uniformColor: STUDIO_EDGE_TINT,
        showFill: true,
        showEdges: true,
        clearScreen: false,
      });
      // 3. Bold 3D RGB coordinate axes cleanly over the object center
      if (this.config.show_axes) {
        const prevAuto = this.twinRenderer.autoClear;
        this.twinRenderer.autoClear = false;
        this.twinRenderer.clearDepth();
        this.twinRenderer.render(this.twinAxesScene, this.twinCamera);
        this.twinRenderer.autoClear = prevAuto;
      }
    }
  }

  _setStatusPill(stateStr, msg) {
    const pill = $('liveStatePill');
    pill.textContent = stateStr;
    pill.className = `live-state-pill state-${String(stateStr).toLowerCase()}`;
    if (msg !== undefined && msg !== null) {
      $('liveStatusMsg').textContent = msg;
    }
  }

  _applyPoseUpdate(msg) {
    this._setStatusPill(msg.state, msg.message || '');
    let streamFps = msg.fps || 0;
    if (this.streamPoseTimes.length >= 2) {
      const span = (this.streamPoseTimes[this.streamPoseTimes.length - 1] - this.streamPoseTimes[0]) / 1000.0;
      if (span > 0.05) streamFps = (this.streamPoseTimes.length - 1) / span;
    }
    $('telFps').textContent = `${streamFps.toFixed(1)} FPS`;
    $('telLatency').textContent = `${(msg.infer_ms || 0).toFixed(1)} ms`;
    $('telCount').textContent = String(msg.tracks?.length || 0);

    if (msg.click_contour) {
      this.clickContour = msg.click_contour;
      this.clickContourUntil = performance.now() + 900;
    }

    const w = msg.frame_w || 640;
    const h = msg.frame_h || 480;
    const K = msg.K || estimateKFromFov(w, h, this.config.fov_deg);
    this.arCamera.projectionMatrix.copy(cvIntrinsicsToThreeProjection(K, w, h, 10.0, 20000.0));
    this.arCamera.projectionMatrixInverse.copy(this.arCamera.projectionMatrix).invert();

    // Guide-box silhouette overlay
    if (this.arGuidePair) {
      if (msg.guide_pose && msg.state !== 'TRACKING') {
        const gm = cvPoseToThreeMatrix(msg.guide_pose.R, msg.guide_pose.t);
        this.arGuidePair.solid.visible = true;
        this.arGuidePair.gbuf.visible = true;
        this.arGuidePair.solid.matrix.copy(gm);
        this.arGuidePair.gbuf.matrix.copy(gm);
      } else {
        this.arGuidePair.solid.visible = false;
        this.arGuidePair.gbuf.visible = false;
      }
    }

    // Active tracked instances
    const tracks = msg.tracks || [];
    const seenIds = new Set();
    tracks.forEach((tr, idx) => {
      const tid = tr.track_id;
      seenIds.add(tid);
      const slot = (idx % 6) + 1;
      const mat4 = cvPoseToThreeMatrix(tr.R, tr.t);
      const isVisible = tr.lost_frames === 0;

      if (this.templateScene) {
        let arPair = this.arTrackObjs.get(tid);
        if (!arPair) {
          arPair = buildTrackPair(this.templateScene, slot);
          this.arScene.add(arPair.solid);
          this.arGbufScene.add(arPair.gbuf);
          this.arTrackObjs.set(tid, arPair);
        }
        arPair.gbufMat.uniforms.uSlot.value = slot / 255.0;
        arPair.solid.visible = isVisible;
        arPair.gbuf.visible = isVisible;
        arPair.solid.matrix.copy(mat4);
        arPair.gbuf.matrix.copy(mat4);

        let twItem = this.twinTrackObjs.get(tid);
        if (!twItem) {
          twItem = buildTrackPair(this.templateScene, slot);
          const axisLen = Math.max(24, Math.min(72, this.assetDiamMm * 0.30));
          twItem.axes = buildBoldAxes3D(axisLen);
          twItem.axes.visible = this.config.show_axes;
          this.twinScene.add(twItem.solid);
          this.twinGbufScene.add(twItem.gbuf);
          this.twinAxesScene.add(twItem.axes);
          this.twinTrackObjs.set(tid, twItem);
        }
        twItem.solid.visible = isVisible;
        twItem.gbuf.visible = isVisible;
        twItem.axes.visible = isVisible && this.config.show_axes;
        twItem.solid.matrix.copy(mat4);
        twItem.gbuf.matrix.copy(mat4);
        twItem.axes.matrix.copy(mat4);
      }
    });

    // Remove dropped tracks
    for (const [tid, pair] of Array.from(this.arTrackObjs.entries())) {
      if (!seenIds.has(tid)) {
        this.arScene.remove(pair.solid);
        this.arGbufScene.remove(pair.gbuf);
        disposeTrackPair(pair);
        this.arTrackObjs.delete(tid);
      }
    }
    for (const [tid, item] of Array.from(this.twinTrackObjs.entries())) {
      if (!seenIds.has(tid)) {
        this.twinScene.remove(item.solid);
        this.twinGbufScene.remove(item.gbuf);
        if (item.axes) {
          this.twinAxesScene.remove(item.axes);
          disposeOwnedGroup(item.axes);
        }
        disposeTrackPair(item);
        this.twinTrackObjs.delete(tid);
      }
    }

    // Auto-frame Digital Twin camera to cinema hero angle (-22 deg yaw, +15 deg pitch) on first lock
    if (tracks.length > 0) {
      const t0 = tracks[0];
      if (!this.twinFramedOnce) {
        this._frameTwinOnTrack(t0);
      }
      $('telPos').textContent = `${t0.t[0].toFixed(1)}, ${t0.t[1].toFixed(1)}, ${t0.t[2].toFixed(1)}`;
      $('telRot').textContent = `${t0.euler_deg[0].toFixed(1)}°, ${t0.euler_deg[1].toFixed(1)}°, ${t0.euler_deg[2].toFixed(1)}°`;
      const pct = Math.round(Math.max(0, Math.min(1, t0.score)) * 100);
      $('telConfText').textContent = `${pct}% (logit ${t0.logit.toFixed(2)})`;
      $('telConfBar').style.width = `${pct}%`;
    } else {
      $('telPos').textContent = '-';
      $('telRot').textContent = '-';
      $('telConfText').textContent = '-';
      $('telConfBar').style.width = '0%';
    }
  }

  _frameTwinOnTrack(t0) {
    const tx = t0.t[0], ty = -t0.t[1], tz = -t0.t[2];
    this.twinFramedOnce = true;
    this.twinControls.target.set(tx, ty, tz);
    const dist = Math.max(230, this.assetDiamMm * 1.95);
    const yaw = (-22 * Math.PI) / 180;
    const pitch = (15 * Math.PI) / 180;
    this.twinCamera.position.set(
      tx + dist * Math.cos(pitch) * Math.sin(yaw),
      ty + dist * Math.sin(pitch),
      tz + dist * Math.cos(pitch) * Math.cos(yaw)
    );
    this.twinControls.update();
    if (this.twinTurntable) {
      this.twinTurntable.position.set(tx, ty - Math.max(85, this.assetDiamMm * 0.56), tz);
    }
  }

  _draw3dAxes2D(ctx, w, h) {
    if (!this.config.show_axes || !this.lastPoseMsg) return;
    const tracks = (this.lastPoseMsg.tracks || []).filter((tr) => tr.lost_frames === 0);
    if (!tracks.length) return;
    const fw = this.lastPoseMsg.frame_w || w;
    const fh = this.lastPoseMsg.frame_h || h;
    const sx = w / fw;
    const sy = h / fh;
    const K = this.lastPoseMsg.K || estimateKFromFov(fw, fh, this.config.fov_deg);
    const fx = K[0][0], fy = K[1][1], cx = K[0][2], cy = K[1][2];

    // Exact match to src/metric6d/demo/renderer.py::_draw_3d_axes
    const axisColors = ['#ff4c62', '#40f594', '#30d2ff'];
    const L = Math.max(22, Math.min(72, this.assetDiamMm * 0.24));
    const thickness = 3;

    const ordered = [...tracks].sort((a, b) => b.t[2] - a.t[2]);
    for (const tr of ordered) {
      const R = tr.R;
      const t = tr.t;
      if (t[2] <= 10.0) continue;
      const ptsCam = [
        [t[0], t[1], t[2]],
        [R[0][0] * L + t[0], R[1][0] * L + t[1], R[2][0] * L + t[2]],
        [R[0][1] * L + t[0], R[1][1] * L + t[1], R[2][1] * L + t[2]],
        [R[0][2] * L + t[0], R[1][2] * L + t[1], R[2][2] * L + t[2]],
      ];
      if (ptsCam.some((p) => p[2] <= 1.0)) continue;
      const uv = ptsCam.map(([x, y, z]) => [((fx * x) / z + cx) * sx, ((fy * y) / z + cy) * sy]);
      const [x0, y0] = uv[0];
      if (x0 < -200 || x0 > w + 200 || y0 < -200 || y0 > h + 200) continue;

      ctx.save();
      ctx.lineCap = 'round';
      for (let a = 0; a < 3; a++) {
        const [x1, y1] = uv[a + 1];
        ctx.strokeStyle = '#0a0e16';
        ctx.lineWidth = thickness + 3;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();

        ctx.strokeStyle = axisColors[a];
        ctx.lineWidth = thickness;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();

        ctx.fillStyle = axisColors[a];
        ctx.beginPath(); ctx.arc(x1, y1, thickness + 1, 0, Math.PI * 2); ctx.fill();
      }
      ctx.fillStyle = '#0c101a';
      ctx.beginPath(); ctx.arc(x0, y0, thickness + 2, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#f5faff';
      ctx.beginPath(); ctx.arc(x0, y0, thickness, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
    }
  }

  _drawHud2D() {
    const canvas = $('liveHudCanvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // 1. Bold dark-haloed 3D RGB coordinate axes (always matches video_demo.py)
    this._draw3dAxes2D(ctx, w, h);

    const now = performance.now();

    // 2. Draw SAM 3 click mask polygon flash
    if (this.clickContour && now < this.clickContourUntil) {
      const alpha = Math.max(0, (this.clickContourUntil - now) / 900);
      ctx.save();
      ctx.beginPath();
      this.clickContour.forEach(([xn, yn], i) => {
        const px = xn * w;
        const py = yn * h;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle = `rgba(0, 229, 255, ${(0.22 * alpha).toFixed(3)})`;
      ctx.strokeStyle = `rgba(0, 229, 255, ${(0.95 * alpha).toFixed(3)})`;
      ctx.lineWidth = 2;
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // 3. Draw click ripple
    if (this.clickRipple) {
      const age = (now - this.clickRipple.ts) / 600;
      if (age < 1.0) {
        const px = this.clickRipple.x * w;
        const py = this.clickRipple.y * h;
        ctx.save();
        ctx.beginPath();
        ctx.arc(px, py, 8 + age * 28, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(56, 255, 148, ${(1 - age).toFixed(3)})`;
        ctx.lineWidth = 2.5;
        ctx.stroke();
        ctx.restore();
      } else {
        this.clickRipple = null;
      }
    }

    if (!this.config.show_hud || !this.lastPoseMsg) return;
    const fw = this.lastPoseMsg.frame_w || w;
    const fh = this.lastPoseMsg.frame_h || h;
    const sx = w / fw;
    const sy = h / fh;
    const tracks = this.lastPoseMsg.tracks || [];
    const singleMint = tracks.length === 1;

    tracks.forEach((tr, idx) => {
      if (tr.lost_frames > 0 || !tr.bbox_xyxy) return;
      const [x1, y1, x2, y2] = tr.bbox_xyxy;
      const bx1 = x1 * sx, by1 = y1 * sy, bx2 = x2 * sx, by2 = y2 * sy;
      const col = singleMint ? '#40ff9e' : ('#' + TRACK_PALETTE[idx % TRACK_PALETTE.length].toString(16).padStart(6, '0'));
      const corner = Math.min(18, (bx2 - bx1) * 0.2, (by2 - by1) * 0.2);

      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(bx1, by1 + corner); ctx.lineTo(bx1, by1); ctx.lineTo(bx1 + corner, by1);
      ctx.moveTo(bx2 - corner, by1); ctx.lineTo(bx2, by1); ctx.lineTo(bx2, by1 + corner);
      ctx.moveTo(bx1, by2 - corner); ctx.lineTo(bx1, by2); ctx.lineTo(bx1 + corner, by2);
      ctx.moveTo(bx2 - corner, by2); ctx.lineTo(bx2, by2); ctx.lineTo(bx2, by2 - corner);
      ctx.stroke();

      const text = `#${tr.track_id} ${tr.label} · ${(tr.score * 100).toFixed(0)}% · Z=${(tr.t[2] / 10).toFixed(1)}cm`;
      ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, sans-serif';
      const tw = ctx.measureText(text).width + 14;
      const tx = Math.max(4, Math.min(w - tw - 4, bx1));
      const ty = Math.max(24, by1 - 8);
      ctx.fillStyle = 'rgba(8, 13, 22, 0.82)';
      ctx.fillRect(tx, ty - 18, tw, 20);
      ctx.fillStyle = col;
      ctx.fillRect(tx, ty - 18, 3, 20);
      ctx.fillStyle = '#e6f0ff';
      ctx.fillText(text, tx + 8, ty - 4);
      ctx.restore();
    });
  }

  _downloadSnapshot() {
    const video = $('liveVideo');
    const frameCanvas = $('liveFrameCanvas');
    const arCanvas = $('liveArCanvas');
    const hudCanvas = $('liveHudCanvas');
    if (!video.videoWidth) return this.showToast('请先开启摄像头或测试视频');
    this._renderArOverlay();
    this._drawHud2D();
    const out = document.createElement('canvas');
    out.width = arCanvas.width;
    out.height = arCanvas.height;
    const ctx = out.getContext('2d');
    const src = this.config.sync_frames && this.hasSyncedFrame && frameCanvas ? frameCanvas : video;
    ctx.drawImage(src, 0, 0, out.width, out.height);
    ctx.drawImage(arCanvas, 0, 0, out.width, out.height);
    ctx.drawImage(hudCanvas, 0, 0, out.width, out.height);
    const a = document.createElement('a');
    a.href = out.toDataURL('image/png');
    a.download = `metric6d_live_${Date.now()}.png`;
    a.click();
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    if ($('trackingView').classList.contains('hidden')) return;
    this._renderArOverlay();
    this._drawHud2D();
    this._renderDigitalTwin();
  }
}
