import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import type { Geometry, StudioDrive, StudioRoute, StudioStep } from '../types'

/* Animated replay of one recorded MuJoCo drive (rover_sim.fidelity.trajectory).
 *
 * Everything inside `world` is in the simulator's frame (x forward along the route, y left,
 * z up, metres, section-local); `world` is rotated -90 deg about x so three.js sees y up.
 * The rover is rebuilt from the recorded rig: chassis on the free joint, rockers and bogies
 * on hinges about their local y axis, wheels spinning on theirs, struts sliding on z. */

interface Props {
  drive: StudioDrive
  geometry: Geometry
  route: StudioRoute
  step: StudioStep
  autoplay: boolean
  speed: number
  onSpeed: (s: number) => void
  onEnd?: () => void
  /** no HUD or controls (the Home page's looping example) */
  compact?: boolean
  /** external playback clock (drive seconds): the mission player drives the replay, no own controls */
  clockRef?: { current: number }
  /** where the fast simulator stopped inside this window (section-local m): a marker post */
  failX?: number | null
}

type Pal = Record<'paper' | 'sheet' | 'ink' | 'ink2' | 'contour' | 'rule' | 'body' | 'cell' | 'rtg' | 'rust' | 'sage' | 'ochre' | 'basalt', THREE.Color>

const readPal = (): Pal => {
  const cs = getComputedStyle(document.documentElement)
  const c = (v: string, fb: string) => {
    const raw = cs.getPropertyValue(v).trim()
    try {
      return new THREE.Color(raw.startsWith('#') ? raw : fb)
    } catch {
      return new THREE.Color(fb)
    }
  }
  return {
    paper: c('--paper', '#f2ede1'), sheet: c('--sheet', '#faf7ef'), ink: c('--ink', '#1f2328'), ink2: c('--ink-2', '#4a4f55'),
    contour: c('--contour', '#9c7a55'), rule: c('--rule', '#d8cdb4'), body: c('--body', '#e9e1cc'), cell: c('--cell', '#4c5a68'),
    rtg: c('--rtg', '#c08326'), rust: c('--rust', '#a3412a'), sage: c('--sage', '#5e7450'), ochre: c('--ochre', '#c08326'),
    basalt: c('--basalt', '#4c5a68'),
  }
}

const isDark = (P: Pal) => P.paper.r + P.paper.g + P.paper.b < 0.9
const reducedMotion = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches
const SPEEDS = [0.5, 1, 2, 4, 8]

/** Mesh with flat shading plus ink edges: the engineering-drawing look. */
function part(geo: THREE.BufferGeometry, fill: THREE.Color, P: Pal, edge = 25): THREE.Group {
  const g = new THREE.Group()
  g.add(new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ color: fill })))
  g.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo, edge), new THREE.LineBasicMaterial({ color: P.ink })))
  return g
}

/** Rod between two points in the parent's frame (z-up). */
function rod(a: THREE.Vector3, b: THREE.Vector3, r: number, fill: THREE.Color, P: Pal): THREE.Group {
  const g = part(new THREE.CylinderGeometry(r, r, Math.max(a.distanceTo(b), 1e-3), 10, 1), fill, P, 40)
  g.position.copy(a).add(b).multiplyScalar(0.5)
  g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize())
  return g
}

function dispose(o: THREE.Object3D) {
  o.traverse((c) => {
    const m = c as THREE.Mesh
    m.geometry?.dispose?.()
    const mat = m.material as THREE.Material | THREE.Material[] | undefined
    if (Array.isArray(mat)) mat.forEach((x) => x.dispose())
    else if (mat) {
      ;(mat as THREE.MeshBasicMaterial).map?.dispose()
      mat.dispose()
    }
  })
}

/** Canvas-texture text label (always faces the camera). */
function label(text: string, P: Pal, size = 0.9): THREE.Sprite {
  const cv = document.createElement('canvas')
  cv.width = 256
  cv.height = 64
  const g = cv.getContext('2d')!
  g.font = '500 34px ui-monospace, Consolas, monospace'
  g.fillStyle = `#${P.ink2.getHexString()}`
  g.textAlign = 'center'
  g.textBaseline = 'middle'
  g.fillText(text, 128, 32)
  const tex = new THREE.CanvasTexture(cv)
  tex.colorSpace = THREE.SRGBColorSpace
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, depthWrite: false }))
  s.scale.set(size * 4, size, 1)
  return s
}

interface Rig {
  root: THREE.Group
  joints: { obj: THREE.Object3D; kind: 'hinge' | 'slide'; base: THREE.Vector3 }[]
}

/** Articulated procedural rover from the recorded rig plus the layout geometry. */
function buildRig(drive: StudioDrive, G: Geometry, P: Pal): Rig {
  const groups = new Map<string, THREE.Group>()
  const root = new THREE.Group()
  groups.set('chassis', root)
  const r = drive.wheel_radius_m
  const w = drive.wheel_width_m
  const L = G.body_length_m, W = G.body_width_m, H = G.body_height_m, clr = G.clearance_m
  const linkR = Math.max(0.012, Math.min(0.045, r * 0.1))
  // chassis body, mast, power
  const box = part(new THREE.BoxGeometry(L, W, H), P.body, P)
  box.position.set(0, 0, clr + H / 2)
  root.add(box)
  const top = clr + H
  if (!G.camera_on_body && G.mast_height_m > 0) {
    root.add(rod(new THREE.Vector3(G.mast_x, 0, top), new THREE.Vector3(G.mast_x, 0, top + G.mast_height_m), 0.03, P.contour, P))
    const head = part(new THREE.BoxGeometry(0.12, 0.3, 0.12), P.sheet, P)
    head.position.set(G.mast_x, 0, top + G.mast_height_m)
    root.add(head)
  }
  if (G.power_kind === 'solar' && G.array_length_m > 0) {
    const slab = part(new THREE.BoxGeometry(G.array_length_m, G.array_width_m, 0.03), P.cell, P)
    slab.position.set(0, 0, G.deck_z + 0.06)
    slab.rotation.y = -(G.array_tilt_deg * Math.PI) / 180
    root.add(slab)
  } else if (G.power_kind === 'rtg') {
    const [d, len] = G.rtg_dims_m
    const rtg = part(new THREE.CylinderGeometry(d / 2, d / 2, len, 18, 1), P.rtg, P, 30)
    rtg.position.set(G.rtg_center[0], 0, G.rtg_center[1])
    rtg.rotation.y = -0.62
    rtg.rotation.x = Math.PI / 2
    root.add(rtg)
  }
  // articulated bodies, created in rig order (parents come first)
  const joints: Rig['joints'] = []
  const jointIdx = new Map(drive.joints.map((n, i) => [n, i]))
  const children = new Map<string, StudioDrive['rig']>()
  for (const b of drive.rig) {
    if (!b.parent) continue
    const arr = children.get(b.parent) ?? []
    arr.push(b)
    children.set(b.parent, arr)
  }
  const jointsByIdx: Rig['joints'] = new Array(drive.joints.length)
  for (const b of drive.rig) {
    if (b.name === 'chassis' || !b.parent) continue
    const parent = groups.get(b.parent)
    if (!parent) continue
    const g = new THREE.Group()
    g.position.set(...b.pos)
    parent.add(g)
    groups.set(b.name, g)
    if (b.name.startsWith('wheel')) {
      const wheel = part(new THREE.CylinderGeometry(r, r, w, 24, 1), P.sheet, P, 10)
      g.add(wheel)
      // spokes make the spin readable
      const spokes: THREE.Vector3[] = []
      for (let k = 0; k < 4; k++) {
        const a = (k * Math.PI) / 4
        for (const s of [-1, 1]) {
          const y = (s * w) / 2 + s * 0.002
          spokes.push(new THREE.Vector3(Math.cos(a) * r * 0.92, y, Math.sin(a) * r * 0.92), new THREE.Vector3(-Math.cos(a) * r * 0.92, y, -Math.sin(a) * r * 0.92))
        }
      }
      g.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(spokes), new THREE.LineBasicMaterial({ color: P.ink })))
      const hub = part(new THREE.CylinderGeometry(r * 0.28, r * 0.28, w * 1.1, 12, 1), P.contour, P, 40)
      g.add(hub)
    } else if (b.name.startsWith('rocker') || b.name.startsWith('bogie')) {
      for (const c of children.get(b.name) ?? []) {
        g.add(rod(new THREE.Vector3(0, 0, 0), new THREE.Vector3(...c.pos), linkR, P.contour, P))
      }
      if (b.name.startsWith('rocker')) {
        const y = -Math.sign(b.pos[1]) * Math.max(Math.abs(b.pos[1]) - W / 2, 0.05)
        g.add(rod(new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, y, 0), linkR * 0.8, P.contour, P))
      }
    } else if (b.name.startsWith('strut')) {
      const reach = Math.max(clr + 0.2 * H - b.pos[2], 0.1)
      g.add(rod(new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, -Math.sign(b.pos[1]) * 0.05, reach), linkR, P.contour, P))
    }
    const j = jointIdx.get(b.name)
    if (j !== undefined && (b.joint === 'hinge' || b.joint === 'slide')) {
      jointsByIdx[j] = { obj: g, kind: b.joint, base: g.position.clone() }
    }
  }
  for (const j of jointsByIdx) joints.push(j)
  return { root, joints }
}

/** Heightfield with contour lines drawn in the fragment shader, darker outside the simulated corridor. */
function buildTerrain(drive: StudioDrive, P: Pal): THREE.Group {
  const T = drive.terrain
  const g = new THREE.Group()
  const pos = new Float32Array(T.nx * T.ny * 3)
  const col = new Float32Array(T.nx * T.ny * 3)
  let zmin = Infinity, zmax = -Infinity
  for (const v of T.z_mm) { zmin = Math.min(zmin, v); zmax = Math.max(zmax, v) }
  // dark theme (colours lerp in linear space, so ochre stays a trace): a lifted slate ground with a hint of ochre, so the relief reads instead of muddy brown
  const dark = isDark(P)
  const low = dark ? P.sheet.clone().lerp(P.ink, 0.05).lerp(P.ochre, 0.01) : P.paper.clone().lerp(P.contour, 0.35)
  const high = dark ? low.clone().lerp(P.ochre, 0.035).lerp(P.ink, 0.05) : P.paper.clone().lerp(P.ochre, 0.15)
  const outside = dark ? P.paper.clone().lerp(P.sheet, 0.6) : P.paper.clone().lerp(P.ink2, 0.08)
  const half = T.corridor_half_m ?? Infinity
  for (let i = 0; i < T.nx; i++) {
    for (let j = 0; j < T.ny; j++) {
      const k = i * T.ny + j
      const x = T.x0 + i * T.dx, y = T.y0 + j * T.dy, z = T.z_mm[k] / 1000
      pos.set([x, y, z], 3 * k)
      const f = zmax > zmin ? (T.z_mm[k] - zmin) / (zmax - zmin) : 0.5
      const c = low.clone().lerp(high, f)
      if (Math.abs(y) > half) c.lerp(outside, 0.6)
      col.set([c.r, c.g, c.b], 3 * k)
    }
  }
  const idx: number[] = []
  for (let i = 0; i < T.nx - 1; i++) {
    for (let j = 0; j < T.ny - 1; j++) {
      const a = i * T.ny + j, b = a + T.ny
      idx.push(a, b, a + 1, b, b + 1, a + 1)
    }
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3))
  geo.setIndex(idx)
  geo.computeVertexNormals()
  const mat = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide })
  const ink = P.contour.clone()
  // 10 cm contours, every fifth one heavier: drawn per pixel so they stay crisp at any zoom.
  mat.onBeforeCompile = (sh) => {
    sh.uniforms.uInk = { value: ink }
    sh.uniforms.uK = { value: dark ? 0.6 : 1 }
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nvarying float vZ;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvZ = position.z;')
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying float vZ;\nuniform vec3 uInk;\nuniform float uK;')
      .replace(
        '#include <dithering_fragment>',
        `#include <dithering_fragment>
        float s = vZ / 0.1; float fw = fwidth(s);
        float l = 1.0 - smoothstep(0.0, fw * 1.2, abs(fract(s - 0.5) - 0.5));
        float s5 = vZ / 0.5; float fw5 = fwidth(s5);
        float l5 = 1.0 - smoothstep(0.0, fw5 * 1.6, abs(fract(s5 - 0.5) - 0.5));
        gl_FragColor.rgb = mix(gl_FragColor.rgb, uInk, uK * max(l * 0.35, l5 * 0.7));`,
      )
  }
  g.add(new THREE.Mesh(geo, mat))
  // corridor edges (the strip MuJoCo collides with)
  if (Number.isFinite(half)) {
    for (const s of [-1, 1]) {
      const j = Math.round((s * half - T.y0) / T.dy)
      if (j < 0 || j >= T.ny) continue
      const pts: THREE.Vector3[] = []
      for (let i = 0; i < T.nx; i++) pts.push(new THREE.Vector3(T.x0 + i * T.dx, T.y0 + j * T.dy, T.z_mm[i * T.ny + j] / 1000 + 0.01))
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: P.ink2, dashSize: 0.4, gapSize: 0.3 }))
      line.computeLineDistances()
      g.add(line)
    }
  }
  // rocks: ellipsoids exactly as the MuJoCo model places them
  const rockGeo = new THREE.IcosahedronGeometry(1, 1)
  const rockFill = dark ? P.basalt.clone().lerp(P.paper, 0.25) : P.paper.clone().lerp(P.basalt, 0.55)
  for (const [x, y, h] of T.rocks) {
    const rk = part(rockGeo.clone(), rockFill, P, 30)
    rk.scale.set(1.2 * h, h, h)
    rk.position.set(x, y, heightAt(T, x, y))
    g.add(rk)
  }
  rockGeo.dispose()
  return g
}

function heightAt(T: StudioDrive['terrain'], x: number, y: number): number {
  const fi = Math.min(Math.max((x - T.x0) / T.dx, 0), T.nx - 1.001)
  const fj = Math.min(Math.max((y - T.y0) / T.dy, 0), T.ny - 1.001)
  const i = Math.floor(fi), j = Math.floor(fj), u = fi - i, v = fj - j
  const z = (a: number, b: number) => T.z_mm[a * T.ny + b] / 1000
  return (z(i, j) * (1 - u) + z(i + 1, j) * u) * (1 - v) + (z(i, j + 1) * (1 - u) + z(i + 1, j + 1) * u) * v
}

/** Route profile ahead of and behind the window, chainage ticks and labels, finish line. */
function buildRoute(drive: StudioDrive, route: StudioRoute, P: Pal): THREE.Group {
  const g = new THREE.Group()
  const s0 = route.window.start_m
  const zAt = (xr: number) => {
    const xs = route.x_m, es = route.elevation_m
    if (xr <= xs[0]) return es[0]
    if (xr >= xs[xs.length - 1]) return es[es.length - 1]
    let lo = 0, hi = xs.length - 1
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] <= xr) lo = m; else hi = m }
    const f = (xr - xs[lo]) / (xs[hi] - xs[lo] || 1)
    return es[lo] + f * (es[hi] - es[lo])
  }
  const z0 = zAt(s0)
  const T = drive.terrain
  const xEnd = T.x0 + (T.nx - 1) * T.dx
  for (const [a, b] of [[-120, T.x0], [xEnd, drive.result.section_m + 160]] as const) {
    const pts: THREE.Vector3[] = []
    for (let x = a; x <= b; x += 2) {
      if (s0 + x < 0 || s0 + x > route.length_m) continue
      pts.push(new THREE.Vector3(x, 0, zAt(s0 + x) - z0 + 0.02))
    }
    if (pts.length > 1) {
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineDashedMaterial({ color: P.contour, dashSize: 1, gapSize: 0.6 }))
      line.computeLineDistances()
      g.add(line)
    }
  }
  // centre line through the window
  const centre: THREE.Vector3[] = []
  for (let x = T.x0; x <= xEnd; x += T.dx) centre.push(new THREE.Vector3(x, 0, heightAt(T, x, 0) + 0.015))
  g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(centre), new THREE.LineBasicMaterial({ color: P.ink2, transparent: true, opacity: 0.5 })))
  // chainage ticks every 5 m with route-chainage labels every 10 m
  const ticks: THREE.Vector3[] = []
  const halfC = Math.min(T.corridor_half_m ?? 3, 4)
  for (let x = 0; x <= drive.result.section_m + 0.01; x += 5) {
    const z = heightAt(T, x, halfC) + 0.02
    ticks.push(new THREE.Vector3(x, halfC, z), new THREE.Vector3(x, halfC - (x % 10 === 0 ? 0.6 : 0.3), z))
    if (x % 10 === 0) {
      const lb = label(`${Math.round(s0 + x)} m`, P, 0.55)
      lb.position.set(x, halfC + 0.9, z + 0.35)
      g.add(lb)
    }
  }
  g.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(ticks), new THREE.LineBasicMaterial({ color: P.ink2 })))
  // finish line across the corridor
  const L = drive.result.section_m
  const fin: THREE.Vector3[] = []
  for (let y = -halfC; y <= halfC + 1e-6; y += 0.25) fin.push(new THREE.Vector3(L, y, heightAt(T, L, y) + 0.02))
  g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(fin), new THREE.LineBasicMaterial({ color: P.sage })))
  return g
}

/** Flag where the drive ended: green at the finish, rust cross where it stalled or tipped. */
/** The fast simulator's stop point inside the window: a rust post with a cross bar. */
function buildFail(drive: StudioDrive, x: number, P: Pal): THREE.Group {
  const g = new THREE.Group()
  const z = heightAt(drive.terrain, x, 0)
  g.add(rod(new THREE.Vector3(x, 0, z), new THREE.Vector3(x, 0, z + 1.6), 0.03, P.rust, P))
  g.add(rod(new THREE.Vector3(x, -0.6, z + 1.6), new THREE.Vector3(x, 0.6, z + 1.6), 0.03, P.rust, P))
  const lb = label('fast sim stop', P, 0.55)
  lb.position.set(x, 0, z + 2.1)
  g.add(lb)
  return g
}

function buildOutcome(drive: StudioDrive, P: Pal): THREE.Group {
  const g = new THREE.Group()
  const last = drive.pose[drive.pose.length - 1]
  const T = drive.terrain
  const ok = drive.result.outcome === 'pass'
  const x = ok ? drive.result.section_m : last[0]
  const y = ok ? 0 : last[1]
  const z = heightAt(T, x, y)
  const pole = rod(new THREE.Vector3(x, y, z), new THREE.Vector3(x, y, z + 2.2), 0.025, ok ? P.sage : P.rust, P)
  g.add(pole)
  const flag = new THREE.Mesh(new THREE.PlaneGeometry(0.7, 0.42), new THREE.MeshBasicMaterial({ color: ok ? P.sage : P.rust, side: THREE.DoubleSide }))
  flag.rotation.x = Math.PI / 2
  flag.position.set(x - 0.36, y, z + 1.98)
  g.add(flag)
  const words: Record<string, string> = { pass: 'finish', stall: 'stalled', tip: 'tipped', high_centre: 'high-centred' }
  const lb = label(words[drive.result.outcome] ?? drive.result.outcome, P, 0.6)
  lb.position.set(x, y, z + 2.7)
  g.add(lb)
  g.visible = false
  return g
}

interface Hud { t: number; x: number; v: number; roll: number; pitch: number; soc: number | null; e: number }

const quatToRollPitch = (q: THREE.Quaternion) => {
  const m = new THREE.Matrix4().makeRotationFromQuaternion(q).elements // column-major
  const R20 = m[2], R21 = m[6], R22 = m[10]
  return { roll: (Math.atan2(R21, R22) * 180) / Math.PI, pitch: (Math.asin(Math.max(-1, Math.min(1, -R20))) * 180) / Math.PI }
}

export default function StudioDrive3D({ drive, geometry, route, step, autoplay, speed, onSpeed, onEnd, compact, clockRef, failX = null }: Props) {
  const controlled = !!clockRef
  const host = useRef<HTMLDivElement>(null)
  const timeRef = useRef(0)
  const playRef = useRef(false)
  const speedRef = useRef(speed)
  const followRef = useRef(true)
  const endRef = useRef(onEnd)
  const seekRef = useRef<(t: number) => void>(() => {})
  const [playing, setPlaying] = useState(false)
  const [follow, setFollow] = useState(true)
  const [hud, setHud] = useState<Hud>({ t: 0, x: 0, v: 0, roll: 0, pitch: 0, soc: null, e: 0 })
  const [ended, setEnded] = useState(false)
  const duration = drive.t[drive.t.length - 1] || 1

  useEffect(() => { speedRef.current = speed }, [speed])
  useEffect(() => { followRef.current = follow }, [follow])
  useEffect(() => { endRef.current = onEnd }, [onEnd])

  useEffect(() => {
    const el = host.current
    if (!el) return
    let P = readPal()
    const renderer = new THREE.WebGLRenderer({ antialias: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    el.appendChild(renderer.domElement)
    renderer.domElement.setAttribute('aria-label', 'Animated 3D replay of the MuJoCo drive')
    renderer.domElement.setAttribute('role', 'img')
    const scene = new THREE.Scene()
    scene.background = P.paper.clone()
    scene.fog = new THREE.Fog(P.paper.clone(), 40, 140)
    const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 500)
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = !reducedMotion()
    controls.maxPolarAngle = Math.PI * 0.49
    controls.minDistance = 1.5
    controls.maxDistance = 60
    // the Home page's example slowly circles the rover so more of the terrain shows
    controls.autoRotate = !!compact && !reducedMotion()
    controls.autoRotateSpeed = 0.5
    // dark theme: a neutral slate bounce light; the warm contour-brown one turns the ground to mud
    const hemi = new THREE.HemisphereLight(0xffffff, (isDark(P) ? P.basalt : P.contour).getHex(), 1.6)
    scene.add(hemi)
    const sun = new THREE.DirectionalLight(0xffffff, 1.4)
    sun.position.set(-8, 14, 6)
    scene.add(sun)
    const world = new THREE.Group()
    world.rotation.x = -Math.PI / 2
    scene.add(world)

    let terrain = buildTerrain(drive, P)
    let routeG = buildRoute(drive, route, P)
    let outcome = buildOutcome(drive, P)
    let rig = buildRig(drive, geometry, P)
    let failG = failX === null ? new THREE.Group() : buildFail(drive, failX, P)
    world.add(terrain, routeG, outcome, rig.root, failG)
    let cad: THREE.Object3D | null = null

    // CAD mesh (rigid, follows the chassis) when one was exported for this design
    let alive = true
    Promise.resolve(step.cad_glb ? import('three/addons/loaders/GLTFLoader.js') : null)
      .then((mod) => (mod ? new mod.GLTFLoader().loadAsync(`./data/cad/${step.hash}.glb`) : null))
      .then((gltf) => {
        if (!gltf || !alive) return
        cad = gltf.scene
        cad.rotation.x = Math.PI / 2 // glTF is y-up; the world group is z-up
        rig.root.add(cad)
        // the GLB is one rigid assembly: it replaces the procedural parts (linkage angles are not shown)
        rig.root.children.forEach((c) => { if (c !== cad) c.visible = false })
      })
      .catch(() => {})

    const qa = new THREE.Quaternion(), qb = new THREE.Quaternion()
    const tmp = new THREE.Vector3(), prevTarget = new THREE.Vector3()
    const toThree = (v: THREE.Vector3) => v.clone().applyMatrix4(world.matrixWorld)
    const frameAt = (t: number) => {
      const ts = drive.t
      let lo = 0, hi = ts.length - 1
      if (t <= ts[0]) return { i: 0, f: 0 }
      if (t >= ts[hi]) return { i: hi - 1 < 0 ? 0 : hi - 1, f: hi === 0 ? 0 : 1 }
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (ts[m] <= t) lo = m; else hi = m }
      return { i: lo, f: (t - ts[lo]) / (ts[hi] - ts[lo] || 1) }
    }
    const pose = (t: number) => {
      const { i, f } = frameAt(t)
      const a = drive.pose[i], b = drive.pose[Math.min(i + 1, drive.pose.length - 1)]
      rig.root.position.set(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f)
      qa.set(a[4], a[5], a[6], a[3])
      qb.set(b[4], b[5], b[6], b[3])
      rig.root.quaternion.copy(qa.slerp(qb, f))
      const qa_ = drive.q[i], qb_ = drive.q[Math.min(i + 1, drive.q.length - 1)]
      rig.joints.forEach((j, k) => {
        if (!j) return
        const v = qa_[k] + (qb_[k] - qa_[k]) * f
        if (j.kind === 'hinge') j.obj.rotation.set(0, v, 0)
        else j.obj.position.set(j.base.x, j.base.y, j.base.z + v)
      })
      return { i, f }
    }

    const fit = () => {
      const w = el.clientWidth, h = el.clientHeight
      renderer.setSize(w, h, false)
      camera.aspect = w / Math.max(h, 1)
      camera.updateProjectionMatrix()
    }
    fit()
    const ro = new ResizeObserver(fit)
    ro.observe(el)

    // start behind and above the rover, looking down the route
    pose(0)
    world.updateMatrixWorld(true)
    const start = toThree(rig.root.position)
    // narrow (portrait) views need the camera further back to keep the rover in frame
    const span = Math.max(geometry.wheelbase_m, geometry.track_width_m, 1) * (camera.aspect < 1 ? 1.7 : 1)
    camera.position.copy(start).add(new THREE.Vector3(-3.2 * span - 3, 2.2 * span + 2, 2.4 * span + 2))
    controls.target.copy(start).add(new THREE.Vector3(1.5, 0, 0))
    prevTarget.copy(start)
    controls.update()

    let last = performance.now()
    let raf = 0
    let hudAt = 0
    const traceSoc = (xr: number): number | null => {
      const tr = step.trace
      // past where the fast simulator stopped there is no battery state to show
      if (!tr.length || xr > tr[tr.length - 1][0] + route.segment_m) return null
      if (xr <= tr[0][0]) return tr[0][2]
      for (let k = 1; k < tr.length; k++) {
        if (tr[k][0] >= xr) return tr[k - 1][2]
      }
      return tr[tr.length - 1][2]
    }
    const render = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.1)
      last = now
      if (clockRef) {
        const t = Math.max(0, Math.min(duration, clockRef.current))
        const end = t >= duration - 1e-6
        if (end !== outcome.visible) { outcome.visible = end; setEnded(end) }
        timeRef.current = t
      } else if (playRef.current) {
        timeRef.current += dt * speedRef.current
        if (timeRef.current >= duration) {
          timeRef.current = duration
          playRef.current = false
          setPlaying(false)
          setEnded(true)
          outcome.visible = true
          endRef.current?.()
        }
      }
      const { i } = pose(timeRef.current)
      world.updateMatrixWorld(true)
      if (followRef.current) {
        const target = toThree(rig.root.position)
        tmp.copy(target).sub(prevTarget)
        camera.position.add(tmp)
        controls.target.add(tmp)
        prevTarget.copy(target)
      } else {
        prevTarget.copy(toThree(rig.root.position))
      }
      controls.update()
      renderer.render(scene, camera)
      if (now - hudAt > 120) {
        hudAt = now
        const j = Math.min(i + 1, drive.pose.length - 1)
        const dtf = drive.t[j] - drive.t[i] || 1
        const { roll, pitch } = quatToRollPitch(rig.root.quaternion)
        const x = rig.root.position.x
        setHud({
          t: timeRef.current,
          x,
          v: (drive.pose[j][0] - drive.pose[i][0]) / dtf,
          roll, pitch,
          soc: traceSoc(route.window.start_m + Math.max(x, 0)),
          e: drive.result.energy_wh * Math.max(0, Math.min(1, x / Math.max(drive.result.distance_m, 1e-3))),
        })
      }
      raf = requestAnimationFrame(render)
    }
    raf = requestAnimationFrame(render)

    seekRef.current = (t: number) => {
      timeRef.current = Math.max(0, Math.min(duration, t))
      outcome.visible = timeRef.current >= duration - 1e-6
    }

    // theme changes (explicit or following the system): rebuild with the new palette
    const rebuild = () => {
      P = readPal()
      hemi.groundColor.copy(isDark(P) ? P.basalt : P.contour)
      scene.background = P.paper.clone()
      ;(scene.fog as THREE.Fog).color = P.paper.clone()
      const vis = outcome.visible
      for (const o of [terrain, routeG, outcome, rig.root, failG]) { world.remove(o); dispose(o) }
      failG = failX === null ? new THREE.Group() : buildFail(drive, failX, P)
      world.add(failG)
      terrain = buildTerrain(drive, P)
      routeG = buildRoute(drive, route, P)
      outcome = buildOutcome(drive, P)
      outcome.visible = vis
      rig = buildRig(drive, geometry, P)
      world.add(terrain, routeG, outcome, rig.root)
    }
    const mo = new MutationObserver(rebuild)
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    const mq = matchMedia('(prefers-color-scheme: dark)')
    mq.addEventListener('change', rebuild)

    // reset playback for this drive
    timeRef.current = 0
    setEnded(false)
    const go = !controlled && autoplay && !reducedMotion()
    playRef.current = go
    setPlaying(go)

    return () => {
      alive = false
      cancelAnimationFrame(raf)
      ro.disconnect()
      mo.disconnect()
      mq.removeEventListener('change', rebuild)
      controls.dispose()
      dispose(scene)
      renderer.dispose()
      renderer.domElement.remove()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [drive, geometry, route, step.hash, step.cad_glb, failX])

  const toggle = () => {
    if (!playing && timeRef.current >= duration) seekRef.current(0)
    if (!playing) setEnded(false)
    playRef.current = !playing
    setPlaying(!playing)
  }

  const res = drive.result
  const words: Record<string, string> = { pass: 'Finished the window', stall: 'Stalled', tip: 'Tipped over', high_centre: 'High-centred' }
  return (
    <div className={compact ? 'sd3 sd3-compact' : 'sd3'}>
      <div className="sd3-view" ref={host}>
        {!compact && <dl className="sd3-hud" aria-live="off">
          <div><dt>Distance</dt><dd>{hud.x.toFixed(1)}<small> / {res.section_m} m</small></dd></div>
          <div><dt>Speed</dt><dd>{(hud.v * 100).toFixed(0)}<small> cm/s</small></dd></div>
          <div><dt>Roll · pitch</dt><dd>{hud.roll.toFixed(0)}° · {hud.pitch.toFixed(0)}°</dd></div>
          <div><dt>Battery</dt><dd>{hud.soc === null ? '–' : `${Math.round(hud.soc * 100)}%`}<small> fast sim</small></dd></div>
          <div><dt>Drive energy</dt><dd>{hud.e.toFixed(1)}<small> Wh</small></dd></div>
        </dl>}
        {ended && (
          <p className={`sd3-outcome ${res.outcome === 'pass' ? 'ok' : 'bad'}`} role="status">
            {words[res.outcome] ?? res.outcome} at {res.distance_m.toFixed(1)} m
          </p>
        )}
      </div>
      {!compact && !controlled && <div className="sd3-controls">
        <button type="button" className="btn sd3-play" onClick={toggle} aria-label={playing ? 'Pause' : 'Play'}>
          <svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true">
            {playing ? <path d="M4 3h3v10H4zM9 3h3v10H9z" fill="currentColor" /> : <path d="M4 2.5v11l9-5.5z" fill="currentColor" />}
          </svg>
          {playing ? 'Pause' : 'Play'}
        </button>
        <input
          type="range"
          min={0}
          max={duration}
          step={0.05}
          value={hud.t}
          aria-label="Scrub drive time"
          onChange={(e) => seekRef.current(Number(e.target.value))}
        />
        <span className="code sd3-time">{hud.t.toFixed(0)} / {duration.toFixed(0)} s</span>
        <label className="sd3-speed">
          <span className="visually-hidden">Playback speed</span>
          <select value={speed} onChange={(e) => onSpeed(Number(e.target.value))}>
            {SPEEDS.map((s) => <option key={s} value={s}>{s}×</option>)}
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} /> Follow
        </label>
      </div>}
    </div>
  )
}
