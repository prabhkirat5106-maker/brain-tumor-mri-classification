// NeuroLens 3D brain viewer.
// Template cortex (fsaverage5 pial) + stylised cerebellum and brainstem, the tumor placed
// from the model's Grad-CAM hotspot, and the uploaded slice floating in its own plane.
// Python sends a payload through window.NeuroBrain.update(payload).
//
// Look: a holographic HUD. Solid mode is a dark brain with a cyan rim, crease lines and a point
// cloud; X-ray mode is iridescent glass with a scan plane you can sweep along the slice's axis.
// Glow comes from a small built-in bloom pass (no three.js addons, so this file stays a single
// module the Gradio app can inline).
import * as THREE from "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js";

// RAS mm (x+ right, y+ anterior, z+ up) -> three (x right, y up, z toward the back)
const C = { x: 0, y: -18, z: 15 };
const toThree = ([x, y, z]) => new THREE.Vector3(x - C.x, z - C.z, -(y - C.y));
const toRAS = (v) => [v.x + C.x, -v.z + C.y, v.y + C.z];

const BG = "#020a10";
const CYAN = "#19e3ff";
const CLEAR_GREEN = "#2bf5b0";
const TUMOR_RED = "#ff2244";
const DEFAULT_ROT = { x: 0.22, y: 1.05 };
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)");

const ICON = {
  xray: '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 3a14 9 0 0 1 0 18M12 3a14 9 0 0 0 0 18M3 12h18"/></svg>',
  slice: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 8l8-4 8 4-8 4-8-4Z"/><path d="M4 16l8 4 8-4"/></svg>',
  spin: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 12a8 8 0 1 1-3-6.2M20 4v5h-5"/></svg>',
  reset: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12a9 9 0 1 0 3-6.7L3 8M3 3v5h5"/></svg>',
};

// Shared uniforms: every brain material reads these.
const U = {
  uTime: { value: 0 },
  uSolid: { value: 1 },            // 1 = solid HUD brain, fades to 0 in X-ray
  uGlass: { value: 0 },            // 0 -> 1 in X-ray
  uRimColor: { value: new THREE.Color(CYAN) },
  uGlowColor: { value: new THREE.Color("#ff1a3a") },
  uPulse: { value: 1 },
  uPlaneN: { value: new THREE.Vector3(0, 1, 0) },
  uPlaneD: { value: 0 },
};

const VERT = /* glsl */ `
  attribute float sulc;
  attribute float glow;
  varying vec3 vN; varying vec3 vL; varying vec3 vV; varying float vS; varying float vGlow;
  void main() {
    vec4 w = modelMatrix * vec4(position, 1.0);
    vL = position; vS = sulc; vGlow = glow;
    vN = normalize(mat3(modelMatrix) * normal);
    vV = normalize(cameraPosition - w.xyz);
    gl_Position = projectionMatrix * viewMatrix * w;
  }`;

const FRAG_HEAD = /* glsl */ `
  uniform float uTime; uniform float uSolid; uniform float uGlass; uniform float uPulse;
  uniform vec3 uRimColor; uniform vec3 uGlowColor; uniform vec3 uPlaneN; uniform float uPlaneD;
  varying vec3 vN; varying vec3 vL; varying vec3 vV; varying float vS; varying float vGlow;
  vec3 pal(float t) { return 0.5 + 0.5 * cos(6.2831 * (t + vec3(0.0, 0.33, 0.67))); }
  float fres(vec3 n, vec3 v) { return pow(1.0 - abs(dot(n, v)), 2.2); }`;

// Solid HUD brain: dark tissue shaded by sulcal depth, cyan Fresnel rim, red glow at the tumor.
const SOLID_FRAG = FRAG_HEAD + /* glsl */ `
  void main() {
    vec3 N = normalize(vN), V = normalize(vV);
    float fr = fres(N, V);
    float diff = max(dot(N, normalize(vec3(-0.5, 0.7, 0.6))), 0.0);
    vec3 base = mix(vec3(0.03, 0.15, 0.22), vec3(0.003, 0.018, 0.035), vS);
    vec3 col = base * (0.35 + 0.65 * diff) + uRimColor * fr * 0.6;
    float pulse = 0.6 + 0.4 * sin(uTime * 3.0) * uPulse;
    float g = clamp(vGlow * 1.25, 0.0, 1.0);
    col = mix(col, uGlowColor * 0.8, g * 0.7) + uGlowColor * vGlow * 0.45 * pulse;
    gl_FragColor = vec4(col, uSolid);
  }`;

// Glass brain: iridescent edges, a bright band where the scan plane cuts it, faint neural pulses.
const GLASS_FRAG = FRAG_HEAD + /* glsl */ `
  void main() {
    vec3 N = normalize(vN); if (!gl_FrontFacing) N = -N;
    vec3 V = normalize(vV);
    float fr = fres(N, V);
    float t = fr * 1.4 + vS * 0.55 + vL.y * 0.004 + uTime * 0.04 * uPulse;
    vec3 iri = mix(pal(t), pal(t * 0.6 + 0.45) * vec3(0.7, 1.0, 1.1), 0.45);
    float pulse = smoothstep(0.965, 1.0, sin(distance(vL, vec3(-40.0, 40.0, -30.0)) * 0.11 - uTime * 2.5 * uPulse))
                + smoothstep(0.965, 1.0, sin(distance(vL, vec3(30.0, 60.0, 30.0)) * 0.09 - uTime * 2.0 * uPulse));
    pulse *= 1.0 - vS;
    float d = dot(vL, uPlaneN) - uPlaneD;
    float band = exp(-d * d / 1.1);
    vec3 col = iri * (fr * 0.3 + 0.004) + vec3(0.85, 0.8, 1.0) * pulse * 0.06;
    col += vec3(0.45, 1.0, 1.0) * band * 0.28;
    col += uGlowColor * vGlow * 0.12;
    gl_FragColor = vec4(col * uGlass, 1.0);
  }`;

function solidMaterial() {
  return new THREE.ShaderMaterial({ uniforms: U, vertexShader: VERT, fragmentShader: SOLID_FRAG, transparent: true });
}
function glassMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: U, vertexShader: VERT, fragmentShader: GLASS_FRAG, transparent: true,
    depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
  });
}

// sulcal shade (0 = gyrus crown, 1 = deep sulcus) and the per-vertex tumor glow
function withAttributes(geo, shade) {
  const n = geo.attributes.position.count;
  geo.setAttribute("sulc", new THREE.BufferAttribute(Float32Array.from({ length: n }, (_, i) => shade(i)), 1));
  geo.setAttribute("glow", new THREE.BufferAttribute(new Float32Array(n), 1));
  return geo;
}

// Transforms are baked into the geometry, so every part shares one coordinate frame
// (the scan plane and the shaders work in it).
function cerebellum() {
  const g = new THREE.SphereGeometry(1, 128, 96);
  const p = g.attributes.position;
  const shade = new Float32Array(p.count);
  for (let i = 0; i < p.count; i++) {
    const v = new THREE.Vector3().fromBufferAttribute(p, i);
    const lat = Math.atan2(v.y, Math.hypot(v.x, v.z));
    const folia = Math.sin(lat * 44 + Math.sin(v.x * 3) * 0.6);
    const notch = 1 - 0.13 * Math.exp(-((v.x / 0.16) ** 2)) * (v.z > -0.2 ? 1 : 0.3);
    v.multiplyScalar((1 + 0.03 * folia) * notch);
    v.set(v.x * 50, v.y * 19, v.z * 30);
    p.setXYZ(i, v.x, v.y, v.z);
    shade[i] = 0.35 + 0.45 * (0.5 - 0.5 * folia);
  }
  g.rotateX(-0.25);
  g.translate(...toThree([0, -66, -36]).toArray());
  g.computeVertexNormals();
  return { geo: withAttributes(g, (i) => shade[i]), part: "Cerebellum" };
}

function brainstem() {
  const stem = new THREE.CylinderGeometry(12, 8.5, 64, 48, 12);
  stem.rotateX(-0.17);
  stem.translate(...toThree([0, -27, -42]).toArray());
  const pons = new THREE.SphereGeometry(1, 48, 32);
  pons.scale(15, 13, 13);
  pons.translate(...toThree([0, -22, -30]).toArray());
  return [
    { geo: withAttributes(stem, () => 0.35), part: "Brainstem" },
    { geo: withAttributes(pons, () => 0.3), part: "Brainstem (pons)" },
  ];
}

function tumorGeometry(seed) {
  const g = new THREE.IcosahedronGeometry(1, 5);
  const p = g.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const v = new THREE.Vector3().fromBufferAttribute(p, i);
    const n = Math.sin(v.x * 4.1 + seed) * Math.sin(v.y * 3.7 + seed * 1.7) * Math.sin(v.z * 4.6 + seed * 0.6);
    v.multiplyScalar(1 + 0.16 * n + 0.05 * Math.sin(v.x * 11 + v.y * 9));
    p.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeVertexNormals();
  return g;
}

function glowSprite(rgb) {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  const x = c.getContext("2d");
  const gr = x.createRadialGradient(64, 64, 0, 64, 64, 64);
  gr.addColorStop(0, `rgba(${rgb},0.9)`);
  gr.addColorStop(0.35, `rgba(${rgb},0.3)`);
  gr.addColorStop(1, `rgba(${rgb},0)`);
  x.fillStyle = gr;
  x.fillRect(0, 0, 128, 128);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({
    map: new THREE.CanvasTexture(c), blending: THREE.AdditiveBlending, depthTest: false, transparent: true,
  }));
  s.renderOrder = 10;
  return s;
}

function ring(r, opacity, dash) {
  const pts = new THREE.EllipseCurve(0, 0, r, r).getPoints(256).map((p) => new THREE.Vector3(p.x, 0, p.y));
  const g = new THREE.BufferGeometry().setFromPoints(pts);
  const m = dash
    ? new THREE.LineDashedMaterial({ color: CYAN, transparent: true, opacity, dashSize: dash, gapSize: dash * 0.8, depthWrite: false })
    : new THREE.LineBasicMaterial({ color: CYAN, transparent: true, opacity, depthWrite: false });
  const l = new THREE.Line(g, m);
  if (dash) l.computeLineDistances();
  l.userData.opacity = opacity;
  return l;
}

// A translucent grid plane: the X-ray scan plane.
function scanPlane() {
  const m = new THREE.ShaderMaterial({
    uniforms: { uA: { value: 0 } },
    transparent: true, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
    vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
    fragmentShader: /* glsl */ `
      uniform float uA; varying vec2 vUv;
      void main() {
        vec2 g = abs(fract(vUv * 16.0 - 0.5) - 0.5) / fwidth(vUv * 16.0);
        float grid = 1.0 - min(min(g.x, g.y), 1.0);
        vec2 e = min(vUv, 1.0 - vUv);
        float edge = 1.0 - smoothstep(0.0, 0.012, min(e.x, e.y));
        float fade = smoothstep(0.0, 0.25, min(e.x, e.y)) * 0.6 + 0.4;
        vec3 c = vec3(0.3, 0.9, 1.0) * (0.035 + grid * 0.09 * fade + edge * 0.6);
        gl_FragColor = vec4(c * uA, 1.0);
      }`,
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(230, 230), m);
  mesh.renderOrder = 6;
  return mesh;
}

// ------------------------------------------------------------------ bloom
// Scene -> HDR target, bright pass, blur at 1/2, 1/4 and 1/8 size, then add it back and
// convert to sRGB on the way to the screen.
const QUAD_VERT = "varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }";
class Bloom {
  constructor(renderer, { strength = 0.85, threshold = 0.2 } = {}) {
    const r = (this.r = renderer);
    const gl2Float = r.extensions.has("EXT_color_buffer_float") || r.extensions.has("EXT_color_buffer_half_float");
    const type = gl2Float ? THREE.HalfFloatType : THREE.UnsignedByteType;
    this.scene = new THREE.WebGLRenderTarget(1, 1, { type, samples: 4 });
    this.levels = [0, 1, 2].map(() => [0, 1].map(() => new THREE.WebGLRenderTarget(1, 1, { type, depthBuffer: false })));
    this.cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
    this.quad.frustumCulled = false;
    const tex = { value: null };
    this.bright = new THREE.ShaderMaterial({
      uniforms: { t: tex, th: { value: threshold } }, vertexShader: QUAD_VERT, depthTest: false,
      fragmentShader: `uniform sampler2D t; uniform float th; varying vec2 vUv;
        void main(){ vec3 c = texture2D(t, vUv).rgb; float l = max(c.r, max(c.g, c.b));
        gl_FragColor = vec4(c * smoothstep(th, th + 0.3, l), 1.0); }`,
    });
    this.copy = new THREE.ShaderMaterial({
      uniforms: { t: { value: null } }, vertexShader: QUAD_VERT, depthTest: false,
      fragmentShader: "uniform sampler2D t; varying vec2 vUv; void main(){ gl_FragColor = texture2D(t, vUv); }",
    });
    this.blur = new THREE.ShaderMaterial({
      uniforms: { t: { value: null }, dir: { value: new THREE.Vector2() } }, vertexShader: QUAD_VERT, depthTest: false,
      fragmentShader: `uniform sampler2D t; uniform vec2 dir; varying vec2 vUv;
        void main(){
          vec3 c = texture2D(t, vUv).rgb * 0.227;
          c += (texture2D(t, vUv + dir * 1.385).rgb + texture2D(t, vUv - dir * 1.385).rgb) * 0.316;
          c += (texture2D(t, vUv + dir * 3.231).rgb + texture2D(t, vUv - dir * 3.231).rgb) * 0.070;
          gl_FragColor = vec4(c, 1.0); }`,
    });
    this.out = new THREE.ShaderMaterial({
      uniforms: { s: { value: null }, b0: { value: null }, b1: { value: null }, b2: { value: null }, k: { value: strength } },
      vertexShader: QUAD_VERT, depthTest: false,
      fragmentShader: `uniform sampler2D s, b0, b1, b2; uniform float k; varying vec2 vUv;
        void main(){
          vec3 c = texture2D(s, vUv).rgb + k * (texture2D(b0, vUv).rgb + 0.8 * texture2D(b1, vUv).rgb + 0.7 * texture2D(b2, vUv).rgb);
          c = c / (1.0 + max(max(c.r, max(c.g, c.b)) - 1.0, 0.0) * 0.5);
          c = clamp(c, 0.0, 1.0);
          c = mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
          gl_FragColor = vec4(c, 1.0); }`,
    });
  }

  setSize(w, h) {
    const pr = this.r.getPixelRatio();
    this.scene.setSize(Math.round(w * pr), Math.round(h * pr));
    this.levels.forEach((lv, i) => lv.forEach((t) => t.setSize(Math.max(1, Math.round((w * pr) / 2 ** (i + 1))), Math.max(1, Math.round((h * pr) / 2 ** (i + 1))))));
  }

  pass(material, target) {
    this.quad.material = material;
    this.r.setRenderTarget(target);
    this.r.render(this.quad, this.cam);
  }

  render(scene, camera) {
    const r = this.r;
    r.setRenderTarget(this.scene);
    r.render(scene, camera);
    let src = this.scene.texture;
    for (let i = 0; i < 3; i++) {
      const [a, b] = this.levels[i];
      if (i === 0) { this.bright.uniforms.t.value = src; this.pass(this.bright, a); }
      else { this.copy.uniforms.t.value = src; this.pass(this.copy, a); }
      this.blur.uniforms.t.value = a.texture;
      this.blur.uniforms.dir.value.set(1 / a.width, 0);
      this.pass(this.blur, b);
      this.blur.uniforms.t.value = b.texture;
      this.blur.uniforms.dir.value.set(0, 1 / a.height);
      this.pass(this.blur, a);
      src = a.texture;
    }
    const o = this.out.uniforms;
    o.s.value = this.scene.texture;
    [o.b0.value, o.b1.value, o.b2.value] = this.levels.map((lv) => lv[0].texture);
    this.pass(this.out, null);
  }
}

function regionOf([x, y, z]) {
  const side = x > 0 ? "Right" : "Left";
  if (Math.hypot(x, y - 2, z + 34) < 14) return "Pituitary region";
  if (Math.abs(x) < 22 && y > -45 && y < 10 && z > -15 && z < 30) return `${side} deep brain`;
  if (y < -68) return `${side} occipital lobe`;
  if (z < -8 && Math.abs(x) > 28 && y > -50) return `${side} temporal lobe`;
  if (y > -12) return `${side} frontal lobe`;
  return `${side} parietal lobe`;
}

// scan-plane axis for each slice orientation, and how to label its position in RAS mm
const PLANE_AXES = {
  axial: { n: new THREE.Vector3(0, 1, 0), name: "z", ras: (d) => d + C.z },
  coronal: { n: new THREE.Vector3(0, 0, -1), name: "y", ras: (d) => d + C.y },
  sagittal: { n: new THREE.Vector3(1, 0, 0), name: "x", ras: (d) => d + C.x },
};

class Viewer {
  constructor(root) {
    this.root = root;
    this.payload = null;
    this.rot = { ...DEFAULT_ROT };
    this.target = { ...DEFAULT_ROT };
    this.dist = 480;
    this.targetDist = 480;
    this.spin = !reduceMotion.matches;
    this.xray = false;
    this.mix = 0;                       // 0 solid -> 1 X-ray, eased
    this.showSlice = true;
    this.hoverTumor = false;
    this.axis = "axial";
    this.planeRange = [-70, 70];
    this.sweep = null;
    this.clock = new THREE.Clock();
    this.buildDom();
    this.buildScene();
    this.loadBrain(root.dataset.mesh);
    this.bindEvents();
    this.renderer.setAnimationLoop(() => this.frame());
  }

  buildDom() {
    const btn = (act, label, title, on) =>
      `<button type="button" data-act="${act}" class="${on ? "on" : ""}" aria-pressed="${on}" title="${title}">${ICON[act]}<span>${label}</span></button>`;
    this.root.innerHTML = `
      <div class="nb-canvas"></div>
      <div class="nb-frame" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
      <div class="nb-hud nb-tl"><span class="nb-chip" data-role="status"><span class="nb-led"></span><span data-role="statustext">Loading template brain…</span></span></div>
      <div class="nb-hud nb-tr">
        ${btn("xray", "X-ray", "See through the brain", false)}
        ${btn("slice", "Slice", "Show your scan inside the brain", true)}
        ${btn("spin", "Spin", "Auto-rotate", this.spin)}
        ${btn("reset", "Reset", "Reset the view", false)}
      </div>
      <div class="nb-tag" data-role="tag" aria-hidden="true">
        <svg class="nb-ret" viewBox="0 0 96 96"><circle cx="48" cy="48" r="30" class="nb-ret-spin"/><circle cx="48" cy="48" r="40" class="nb-ret-outer"/>
          <path d="M48 2v16M48 78v16M2 48h16M78 48h16"/><path class="nb-ret-corner" d="M20 20h10M20 20v10M76 20H66M76 20v10M20 76h10M20 76V66M76 76H66M76 76V66"/></svg>
        <span class="nb-lead"></span>
        <div class="nb-callout" data-role="callout"><b data-role="tagtext"></b><span data-role="tagsub"></span></div>
      </div>
      <div class="nb-tip" data-role="tip"></div>
      <div class="nb-tele" data-role="tele"></div>
      <label class="nb-plane" data-role="planebar">
        <span>Scan plane</span>
        <input type="range" min="0" max="1000" step="1" value="500" data-role="plane" aria-label="Scan plane position">
        <output data-role="planeval"></output>
      </label>
      <div class="nb-hint">${matchMedia("(pointer: coarse)").matches
        ? "Swipe to rotate · pinch to zoom · tap the red area"
        : "Drag to rotate · scroll to zoom · hover the red area"}</div>
      <div class="nb-empty" data-role="empty">Upload a scan to map it onto the brain</div>`;
    this.el = (r) => this.root.querySelector(`[data-role="${r}"]`);
    this.canvasHost = this.root.querySelector(".nb-canvas");
  }

  buildScene() {
    const r = (this.renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" }));
    r.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.canvasHost.appendChild(r.domElement);
    try { this.bloom = new Bloom(r); } catch (e) { console.warn("bloom disabled", e); this.bloom = null; }

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(BG);
    this.camera = new THREE.PerspectiveCamera(30, 1, 1, 4000);
    this.group = new THREE.Group();
    this.scene.add(this.group);

    // solid parts are what the pointer hits; glass twins share their geometry
    this.parts = [];
    this.glass = [];
    for (const p of [cerebellum(), ...brainstem()]) this.addPart(p.geo, p.part);

    // HUD decoration: orbit rings and a polar grid under the brain
    this.deco = new THREE.Group();
    this.rings = [[140, 0.05, 0.45, 0], [156, 0.38, 0.28, 5], [172, -0.28, 0.18, 2]].map(([rad, tilt, op, dash]) => {
      const l = ring(rad, op, dash);
      l.rotation.x = tilt;
      l.rotation.z = tilt * 0.6;
      this.deco.add(l);
      return l;
    });
    this.grid = new THREE.PolarGridHelper(230, 24, 8, 96, "#0f4a5c", "#0a2a36");
    this.grid.position.y = -118;
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.8;
    this.deco.add(this.grid);
    const dust = [];
    for (let i = 0; i < 260; i++) {
      const rad = 150 + Math.random() * 190, a = Math.random() * Math.PI * 2;
      dust.push(new THREE.Vector3(Math.cos(a) * rad, (Math.random() - 0.4) * 280, Math.sin(a) * rad));
    }
    this.deco.add(new THREE.Points(new THREE.BufferGeometry().setFromPoints(dust),
      new THREE.PointsMaterial({ color: "#7ff4ff", size: 1.5, transparent: true, opacity: 0.45, depthWrite: false })));
    this.deco.rotation.x = 0.2;   // seen from slightly above, so no ring is edge-on
    this.scene.add(this.deco);

    this.tumor = new THREE.Mesh(tumorGeometry(1.3), new THREE.MeshBasicMaterial({ color: TUMOR_RED }));
    this.ghost = new THREE.Mesh(this.tumor.geometry, new THREE.MeshBasicMaterial({
      color: "#ff1f45", transparent: true, opacity: 0.3, depthTest: false, depthWrite: false,
    }));
    this.ghost.renderOrder = 9;
    this.shells = [1.6, 2.3].map((s, i) => {
      const m = new THREE.Mesh(this.tumor.geometry, new THREE.MeshBasicMaterial({
        color: "#ff3355", wireframe: true, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      m.userData.scale = s;
      m.userData.max = i ? 0.12 : 0.25;
      return m;
    });
    this.halo = glowSprite("255,40,80");
    this.tumorGroup = new THREE.Group();
    this.tumorGroup.add(this.tumor, this.ghost, this.halo, ...this.shells);
    this.tumorGroup.visible = false;
    this.group.add(this.tumorGroup);

    this.slice = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({
      transparent: true, opacity: 0.6, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    this.slice.visible = false;
    this.slice.renderOrder = 5;
    this.group.add(this.slice);

    this.plane = scanPlane();
    this.plane.visible = false;
    this.group.add(this.plane);

    this.raycaster = new THREE.Raycaster();
    this.pointer = new THREE.Vector2(-9, -9);
    new ResizeObserver(() => this.resize()).observe(this.root);
    this.resize();
  }

  addPart(geo, part) {
    const s = new THREE.Mesh(geo, solidMaterial());
    s.userData.part = part;
    const g = new THREE.Mesh(geo, glassMaterial());
    g.visible = false;
    this.group.add(s, g);
    this.parts.push(s);
    this.glass.push(g);
    return s;
  }

  async loadBrain(url) {
    try {
      const buf = await (await fetch(url)).arrayBuffer();
      const dv = new DataView(buf);
      const nv = dv.getUint32(0, true), nf = dv.getUint32(4, true);
      let o = 8;
      const ras = new Float32Array(buf, o, nv * 3); o += nv * 12;
      const sulc = new Float32Array(buf, o, nv); o += nv * 4;
      o += 4; // hemisphere split, unused here
      const faces = new Uint32Array(buf, o, nf * 3);
      const pos = new Float32Array(nv * 3);
      for (let i = 0; i < nv; i++) {
        const v = toThree([ras[i * 3], ras[i * 3 + 1], ras[i * 3 + 2]]);
        pos.set([v.x, v.y, v.z], i * 3);
      }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setIndex(new THREE.BufferAttribute(faces, 1));
      g.computeVertexNormals();
      withAttributes(g, (i) => THREE.MathUtils.clamp((sulc[i] + 0.9) / 1.9, 0, 1));
      this.cortex = this.addPart(g, "Cortex");
      this.parts.unshift(this.parts.pop());   // cortex first, as before
      this.glass.unshift(this.glass.pop());

      // HUD overlays on the cortex: crease lines and a vertex point cloud
      this.edges = new THREE.LineSegments(new THREE.EdgesGeometry(g, 22), new THREE.LineBasicMaterial({
        color: CYAN, transparent: true, opacity: 0.3, blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      const pg = new THREE.BufferGeometry();
      pg.setAttribute("position", g.attributes.position);
      this.points = new THREE.Points(pg, new THREE.PointsMaterial({
        color: "#7ff4ff", size: 0.9, transparent: true, opacity: 0.32, blending: THREE.AdditiveBlending, depthWrite: false,
      }));
      this.group.add(this.edges, this.points);

      this.setAxis(this.axis);
      if (this.payload) this.apply(this.payload);
      else this.setStatus("Template brain · waiting for a scan");
    } catch (e) {
      this.setStatus("Couldn't load the 3D brain", "warn");
      console.error(e);
    }
  }

  setStatus(text, tone = "") {
    this.el("statustext").textContent = text;
    this.el("status").className = "nb-chip " + tone;
  }

  bindEvents() {
    const c = this.renderer.domElement;
    const active = new Map();  // pointerId -> last position; two touches = pinch zoom
    let pinch = 0;
    const aim = (e) => {
      const b = c.getBoundingClientRect();
      this.pointer.set(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1);
      this.mouse = { x: e.clientX - b.left, y: e.clientY - b.top };
    };
    const spread = () => {
      const [a, b] = [...active.values()];
      return Math.hypot(a.x - b.x, a.y - b.y);
    };
    c.addEventListener("pointerdown", (e) => {
      aim(e);  // on a phone, a tap works like hovering there
      active.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (active.size === 2) pinch = spread();
      try { c.setPointerCapture(e.pointerId); } catch { /* pointer already gone */ }
    });
    const end = (e) => { active.delete(e.pointerId); pinch = 0; };
    c.addEventListener("pointerup", end);
    c.addEventListener("pointercancel", end);
    c.addEventListener("pointerleave", (e) => {
      if (e.pointerType === "touch") return;  // keep the tooltip from a tap on screen
      this.pointer.set(-9, -9);
      this.hideTip();
    });
    c.addEventListener("pointermove", (e) => {
      const prev = active.get(e.pointerId);
      if (active.size === 2 && prev) {
        active.set(e.pointerId, { x: e.clientX, y: e.clientY });
        const d = spread();
        if (pinch && d) this.targetDist = THREE.MathUtils.clamp(this.targetDist * (pinch / d), 220, 850);
        pinch = d;
        return;
      }
      aim(e);
      if (prev) {
        this.target.y += (e.clientX - prev.x) * 0.008;
        this.target.x = THREE.MathUtils.clamp(this.target.x + (e.clientY - prev.y) * 0.006, -1.3, 1.3);
        active.set(e.pointerId, { x: e.clientX, y: e.clientY });
      }
    });
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      this.targetDist = THREE.MathUtils.clamp(this.targetDist * (1 + e.deltaY * 0.001), 220, 850);
    }, { passive: false });
    this.root.querySelectorAll("button[data-act]").forEach((b) => b.addEventListener("click", () => {
      const act = b.dataset.act;
      if (act === "reset") { this.target = { ...DEFAULT_ROT }; this.targetDist = 480; return; }
      this[{ xray: "xray", slice: "showSlice", spin: "spin" }[act]] ^= true;
      const on = b.classList.toggle("on");
      b.setAttribute("aria-pressed", String(on));
      if (act === "xray") this.applyXray();
      if (act === "slice") this.slice.visible = this.showSlice && !!this.payload?.slice && !!this.slice.material.map;
    }));
    const range = this.el("plane");
    range.addEventListener("input", () => {
      this.sweep = null;
      const [lo, hi] = this.planeRange;
      this.setPlane(lo + (hi - lo) * (+range.value / 1000), false);
    });
    reduceMotion.addEventListener?.("change", () => { if (reduceMotion.matches) this.sweep = null; });
  }

  applyXray() {
    this.root.classList.toggle("nb-xray", !!this.xray);
    if (!this.xray) return;
    const target = this.planeTarget();
    if (reduceMotion.matches) { this.setPlane(target); return; }
    // sweep the plane in from one end, then settle on the tumor (or the slice)
    this.sweep = { from: this.planeRange[0], to: target, t0: this.clock.getElapsedTime(), dur: 1.4 };
  }

  // ---- scan plane
  setAxis(view) {
    this.axis = PLANE_AXES[view] ? view : "axial";
    const n = PLANE_AXES[this.axis].n;
    U.uPlaneN.value.copy(n);
    this.plane.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), n);
    if (this.cortex) {
      const p = this.cortex.geometry.attributes.position, v = new THREE.Vector3();
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < p.count; i++) {
        const d = v.fromBufferAttribute(p, i).dot(n);
        if (d < lo) lo = d;
        if (d > hi) hi = d;
      }
      this.planeRange = [lo - 4, hi + 4];
    }
  }

  planeTarget() {
    const n = U.uPlaneN.value, p = this.payload;
    if (p?.state === "tumor") return toThree(p.pos).dot(n);
    if (p?.plane) return p.plane.map(toThree).reduce((s, v) => s + v.dot(n), 0) / 4;
    return (this.planeRange[0] + this.planeRange[1]) / 2;
  }

  setPlane(d, syncSlider = true) {
    const [lo, hi] = this.planeRange;
    d = THREE.MathUtils.clamp(d, lo, hi);
    U.uPlaneD.value = d;
    this.plane.position.copy(U.uPlaneN.value).multiplyScalar(d);
    if (syncSlider) this.el("plane").value = String(Math.round(((d - lo) / (hi - lo)) * 1000));
    const ax = PLANE_AXES[this.axis];
    const mm = Math.round(ax.ras(d));
    this.el("planeval").textContent = `${ax.name} ${mm >= 0 ? "+" : "−"}${Math.abs(mm)} mm`;
  }

  resize() {
    const w = this.root.clientWidth, h = this.root.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.bloom?.setSize(w, h);
    this.camera.aspect = w / h;
    this.fit = w / h < 1.15 ? 1.15 / (w / h) : 1;  // back off on narrow screens
    this.camera.updateProjectionMatrix();
  }

  update(p) {
    this.payload = p;
    if (this.cortex) this.apply(p);
  }

  setTint(hex) {
    U.uRimColor.value.set(hex);
    this.edges?.material.color.set(hex);
    this.points?.material.color.set(hex).lerp(new THREE.Color("#ffffff"), 0.35);
    for (const l of this.rings) l.material.color.set(hex);
  }

  apply(p) {
    const empty = !p || p.state === "empty";
    this.el("empty").style.display = empty ? "" : "none";
    this.tumorGroup.visible = false;
    this.el("tag").style.display = "none";
    this.root.classList.toggle("nb-has-tumor", p?.state === "tumor");
    this.setTint(p?.state === "clear" ? CLEAR_GREEN : CYAN);

    // glow on the cortex around the tumor
    const center = p?.state === "tumor" ? toThree(p.pos) : null;
    const reach = center ? p.radius * 2.6 : 0;
    for (const m of this.parts) {
      const pos = m.geometry.attributes.position, glow = m.geometry.attributes.glow;
      const wp = new THREE.Vector3();
      for (let i = 0; i < pos.count; i++) {
        let gv = 0;
        if (center) {
          const d = wp.fromBufferAttribute(pos, i).distanceTo(center);
          gv = d < reach ? Math.pow(1 - d / reach, 1.6) : 0;
        }
        glow.array[i] = gv;
      }
      glow.needsUpdate = true;
    }

    if (center) {
      this.tumorGroup.position.copy(center);
      this.tumor.scale.setScalar(p.radius);
      this.ghost.scale.setScalar(p.radius);
      for (const s of this.shells) s.scale.setScalar(p.radius * s.userData.scale);
      this.halo.scale.setScalar(p.radius * 5);
      this.tumorGroup.visible = true;
      this.el("tagtext").textContent = `${p.label} · ${(p.conf * 100).toFixed(0)}%`;
      this.el("tagsub").textContent = `${p.region} · ~${(p.radius * 0.2).toFixed(1)} cm`;
      this.el("tag").style.display = "block";
      this.setStatus(`${p.view_text}`, p.view_conf < 0.7 ? "warn" : "");
    } else if (!empty) {
      this.setStatus(p.clear_text || "No tumor detected", "ok");
    } else {
      this.setStatus("Template brain · waiting for a scan");
    }
    this.renderTele(p);

    // the scan plane follows the slice's own axis
    this.setAxis(p?.view || "axial");
    this.setPlane(this.planeTarget());

    // the uploaded slice, floating in its own plane
    if (p?.slice && p.plane) {
      const [tl, tr, bl, br] = p.plane.map(toThree);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array([
        ...tl.toArray(), ...tr.toArray(), ...bl.toArray(), ...br.toArray()]), 3));
      g.setAttribute("uv", new THREE.BufferAttribute(new Float32Array([0, 1, 1, 1, 0, 0, 1, 0]), 2));
      g.setIndex([0, 2, 1, 2, 3, 1]);
      this.slice.geometry.dispose();
      this.slice.geometry = g;
      new THREE.TextureLoader().load(p.slice, (t) => {
        t.colorSpace = THREE.SRGBColorSpace;
        this.slice.material.map?.dispose();
        this.slice.material.map = t;
        this.slice.material.needsUpdate = true;
        this.slice.visible = this.showSlice;
      });
    } else {
      this.slice.visible = false;
    }
  }

  // bottom-left readout: only numbers the pipeline actually produced
  renderTele(p) {
    const rows = [];
    const esc = (s) => String(s).replace(/[<>&]/g, (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;" })[c]);
    if (!p || p.state === "empty") {
      rows.push(["Template", "fsaverage5"], ["Status", "awaiting scan"]);
    } else {
      if (p.view) rows.push(["View", `${p.view}${p.view_conf != null ? ` · ${Math.round(p.view_conf * 100)}%` : ""}`]);
      if (p.state === "tumor") {
        rows.push(["Evidence", `${p.label} · ${(p.conf * 100).toFixed(1)}%`]);
        rows.push(["Placement", p.region]);
      } else {
        rows.push(["Result", "no tumor marked"]);
      }
      if (p.ms != null) rows.push(["Inference", `${Math.round(p.ms)} ms · on device`]);
    }
    this.el("tele").innerHTML = rows.map(([k, v]) => `<div><span>${esc(k)}</span><b>${esc(v)}</b></div>`).join("");
  }

  hover() {
    if (!this.cortex || this.pointer.x < -1.5) return this.hideTip();
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const p = this.payload;
    const tumorHit = this.tumorGroup.visible && this.raycaster.intersectObject(this.tumor, false)[0];
    const hit = this.raycaster.intersectObjects(this.parts, false)[0];
    let onTumor = !!tumorHit;
    if (!onTumor && hit && this.tumorGroup.visible) {
      const gl = hit.object.geometry.attributes.glow.array;
      onTumor = (gl[hit.face.a] + gl[hit.face.b] + gl[hit.face.c]) / 3 > 0.22;
    }
    this.hoverTumor = onTumor;
    this.renderer.domElement.style.cursor = onTumor ? "pointer" : "grab";
    if (onTumor) {
      const other = p.is_top ? "" : `<div class="nb-tip-warn">Showing evidence for ${p.label}, not the top prediction (${p.top_label}).</div>`;
      this.showTip(`
        <div class="nb-tip-title" style="--c:${p.color}">${p.label}</div>
        <div class="nb-tip-row"><span>Model confidence</span><b>${(p.conf * 100).toFixed(1)}%</b></div>
        <div class="nb-tip-row"><span>Approx. location</span><b>${p.region}</b></div>
        <div class="nb-tip-row"><span>Rough size</span><b>~${(p.radius * 0.2).toFixed(1)} cm</b></div>
        <div class="nb-tip-blurb">${p.blurb}</div>${other}
        <div class="nb-tip-foot">Position estimated from one 2D slice on a template brain.</div>`, true);
    } else if (hit) {
      const name = hit.object.userData.part === "Cortex"
        ? regionOf(toRAS(this.group.worldToLocal(hit.point.clone())))
        : hit.object.userData.part;
      this.showTip(`<div class="nb-tip-small">${name}</div>`, false);
    } else {
      this.hideTip();
    }
  }

  // keep the callout inside the view: right of the reticle, else left, else clamped above/below it
  placeCallout(tag, tx, ty, w) {
    const box = this.el("callout");
    const cw = box.offsetWidth, ch = box.offsetHeight, gap = 92, pad = 10;
    const top = this.el("status").getBoundingClientRect().bottom - this.root.getBoundingClientRect().top + 8;
    let side = tx + gap + cw < w - pad ? "right" : tx - gap - cw > pad ? "left" : "stack";
    let x = side === "right" ? gap : side === "left" ? -gap - cw : THREE.MathUtils.clamp(-cw / 2, pad - tx, w - pad - cw - tx);
    let y = side === "stack" ? -56 - ch : -gap;
    if (ty + y < top) { y = side === "stack" ? 56 : 30; if (side !== "stack") side += " low"; else side = "stack low"; }
    box.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
    if (tag.dataset.side !== side) tag.dataset.side = side;
  }

  showTip(html, big) {
    const t = this.el("tip");
    if (t.dataset.html !== html) { t.innerHTML = html; t.dataset.html = html; }
    t.classList.toggle("big", big);
    t.style.display = "block";
    const w = this.root.clientWidth;
    const x = Math.min(this.mouse.x + 16, w - t.offsetWidth - 8);
    t.style.transform = `translate(${x}px, ${this.mouse.y + 14}px)`;
  }

  hideTip() {
    this.el("tip").style.display = "none";
    this.hoverTumor = false;
  }

  frame() {
    if (!this.root.isConnected || !this.root.offsetParent) return;
    const t = this.clock.getElapsedTime();
    const still = reduceMotion.matches;
    U.uTime.value = t;
    U.uPulse.value = still ? 0 : 1;
    if (this.spin && !this.hoverTumor) this.target.y += 0.0022;
    this.rot.x += (this.target.x - this.rot.x) * 0.1;
    this.rot.y += (this.target.y - this.rot.y) * 0.1;
    this.dist += (this.targetDist - this.dist) * 0.1;
    this.group.rotation.set(this.rot.x, this.rot.y, 0);
    this.rings.forEach((l, i) => { l.rotation.y = still ? 0 : t * (0.12 + i * 0.05) * (i % 2 ? -1 : 1); });
    this.camera.position.set(0, 0, this.dist * (this.fit || 1));
    this.camera.lookAt(0, 0, 0);

    // solid <-> glass crossfade
    const goal = this.xray ? 1 : 0;
    this.mix += (goal - this.mix) * (still ? 1 : 0.12);
    if (Math.abs(goal - this.mix) < 0.002) this.mix = goal;
    U.uSolid.value = 1 - this.mix;
    U.uGlass.value = this.mix;
    for (const m of this.parts) {
      m.visible = this.mix < 0.995;
      m.material.depthWrite = this.mix < 0.5;
    }
    for (const g of this.glass) g.visible = this.mix > 0.005;
    if (this.edges) {
      this.edges.material.opacity = 0.3 * (1 - this.mix);
      this.points.material.opacity = 0.32 * (1 - this.mix) + 0.05 * this.mix;
    }
    this.plane.visible = this.mix > 0.005;
    this.plane.material.uniforms.uA.value = this.mix;
    if (this.sweep) {
      const k = Math.min(1, (t - this.sweep.t0) / this.sweep.dur);
      const e = 1 - (1 - k) ** 3;
      this.setPlane(this.sweep.from + (this.sweep.to - this.sweep.from) * e);
      if (k >= 1) this.sweep = null;
    }

    if (this.tumorGroup.visible) {
      const pulse = still ? 0.6 : 0.5 + 0.5 * Math.sin(t * 3.0);
      this.ghost.material.opacity = 0.14 + 0.45 * this.mix + 0.1 * pulse;
      this.halo.material.opacity = 0.3 + 0.25 * pulse + 0.2 * this.mix;
      for (const s of this.shells) {
        s.material.opacity = s.userData.max * this.mix;
        if (!still) s.rotation.y = t * 0.4 * (s.userData.scale > 2 ? -1 : 1);
      }
      // pin the reticle and callout to the tumor
      const v = this.tumorGroup.getWorldPosition(new THREE.Vector3()).project(this.camera);
      const tag = this.el("tag");
      const w = this.root.clientWidth;
      const tx = (v.x * 0.5 + 0.5) * w, ty = (-v.y * 0.5 + 0.5) * this.root.clientHeight;
      tag.style.transform = `translate(${tx}px, ${ty}px)`;
      this.placeCallout(tag, tx, ty, w);
    }
    this.hover();
    if (this.bloom) this.bloom.render(this.scene, this.camera);
    else this.renderer.render(this.scene, this.camera);
  }
}

let viewer = null;
let pending = null;
function ensure() {
  const root = document.getElementById("nb-root");
  if (!root) return null;
  if (!viewer || viewer.root !== root) {
    try { viewer = new Viewer(root); } catch (e) {
      root.innerHTML = '<div class="nb-empty">3D view needs WebGL.</div>';
      console.error(e);
      return null;
    }
  }
  return viewer;
}

window.NeuroBrain = {
  update(p) {
    pending = p;
    const v = ensure();
    if (v) v.update(p);
  },
};

const boot = setInterval(() => {
  const v = ensure();
  if (v) { clearInterval(boot); if (pending) v.update(pending); }
}, 250);
