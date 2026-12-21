import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import type { Geometry, Mode, Terrain } from '../types'
import { MODE_CODE } from '../format'

/* Procedural rover from rover_sim.geometry.layout, drawn like an engineering
 * model: flat light shading, ink edge lines, map-paper background.
 * Geometry frame: x forward, y left, z up (m). three.js: x forward, y up, z = -y_geo. */

interface Props {
  hash: string
  geometry: Geometry
  terrain: Terrain
  distance: number
  failX: number | null
  progress: number
  mode: Mode
}

type Palette = Record<'paper' | 'sheet' | 'ink' | 'ink3' | 'contour' | 'rule' | 'body' | 'cell' | 'rtg' | 'rust' | 'sage' | 'ochre' | 'basalt', THREE.Color>

const readPalette = (): Palette => {
  const cs = getComputedStyle(document.documentElement)
  const c = (v: string, fb: string) => {
    const raw = cs.getPropertyValue(v).trim()
    try {
      return new THREE.Color(raw && raw.startsWith('#') ? raw : fb)
    } catch {
      return new THREE.Color(fb)
    }
  }
  return {
    paper: c('--paper', '#f2ede1'), sheet: c('--sheet', '#faf7ef'), ink: c('--ink', '#1f2328'), ink3: c('--ink-3', '#6c7075'),
    contour: c('--contour', '#9c7a55'), rule: c('--rule', '#d8cdb4'), body: c('--body', '#e9e1cc'), cell: c('--cell', '#4c5a68'),
    rtg: c('--rtg', '#c08326'), rust: c('--rust', '#a3412a'), sage: c('--sage', '#5e7450'), ochre: c('--ochre', '#c08326'),
    basalt: c('--basalt', '#4c5a68'),
  }
}

/** Rocks are drawn within this distance of the rover, refreshed every ROCK_STEP_M of travel. */
const ROCK_WINDOW_M = 30
const ROCK_STEP_M = 4

const reducedMotion = () => typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches

/** Mesh with light shading plus ink edges, the drawing look. */
function part(geo: THREE.BufferGeometry, fill: THREE.Color, P: Palette, edgeAngle = 25): THREE.Group {
  const g = new THREE.Group()
  g.add(new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ color: fill })))
  g.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo, edgeAngle), new THREE.LineBasicMaterial({ color: P.ink })))
  return g
}

/** Round rod between two points (links, mast, arm). */
function rod(a: THREE.Vector3, b: THREE.Vector3, r: number, fill: THREE.Color, P: Palette): THREE.Group {
  const len = a.distanceTo(b)
  const g = part(new THREE.CylinderGeometry(r, r, Math.max(len, 1e-3), 10, 1), fill, P, 40)
  g.position.copy(a).add(b).multiplyScalar(0.5)
  g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize())
  return g
}

const V = (x: number, zUp: number, yLeft = 0) => new THREE.Vector3(x, zUp, -yLeft)

export function buildRover(G: Geometry, P: Palette): THREE.Group {
  const root = new THREE.Group()
  const r = G.wheel_diameter_m / 2
  const L = G.body_length_m, W = G.body_width_m, H = G.body_height_m
  const clr = G.clearance_m
  const top = clr + H
  const half = G.track_width_m / 2

  const chassis = part(new THREE.BoxGeometry(L, H, W), P.body, P)
  chassis.position.set(0, clr + H / 2, 0)
  root.add(chassis)

  // wheels
  for (const x of G.wheel_x) {
    for (const s of [1, -1]) {
      const w = part(new THREE.CylinderGeometry(r, r, G.wheel_width_m, 28, 1), P.sheet, P, 30)
      w.rotation.x = Math.PI / 2
      w.position.copy(V(x, r, s * half))
      root.add(w)
      const hub = part(new THREE.CylinderGeometry(r * 0.28, r * 0.28, G.wheel_width_m * 1.08, 12, 1), P.contour, P, 40)
      hub.rotation.x = Math.PI / 2
      hub.position.copy(V(x, r, s * half))
      root.add(hub)
    }
  }

  // suspension links
  const linkR = Math.max(0.012, Math.min(0.045, G.wheel_diameter_m * 0.05))
  const xs = [...G.wheel_x].sort((a, b) => b - a) // front to rear
  for (const s of [1, -1]) {
    const y = s * half
    if (G.suspension_kind === 'rocker_bogie' && xs.length === 3) {
      const pivot = V(0.1 * G.wheelbase_m, Math.max(clr + 0.25 * H, r * 1.9), y)
      const bogie = V((xs[1] + xs[2]) / 2, r + 0.55 * (pivot.y - r), y)
      for (const [a, b] of [
        [pivot, V(xs[0], r, y)], [pivot, bogie], [bogie, V(xs[1], r, y)], [bogie, V(xs[2], r, y)],
      ] as const) root.add(rod(a, b, linkR, P.contour, P))
      root.add(rod(pivot, V(pivot.x, pivot.y, s * W * 0.45), linkR * 0.8, P.contour, P))
    } else {
      for (const x of xs) {
        const hub = V(x, r, y)
        const mount = V(Math.max(-L / 2, Math.min(L / 2, x * 0.7)), clr + 0.2 * H, s * W * 0.45)
        root.add(rod(mount, V(x, Math.max(r, clr * 0.9), y), linkR, P.contour, P))
        root.add(rod(V(x, Math.max(r, clr * 0.9), y), hub, linkR, P.contour, P))
      }
    }
  }

  // power
  if (G.power_kind === 'solar' && G.array_length_m > 0) {
    const plate = new THREE.Group()
    const slab = part(new THREE.BoxGeometry(G.array_length_m, 0.03, G.array_width_m), P.cell, P)
    plate.add(slab)
    // cell rows as thin rule lines on the face
    const rows = Math.max(2, Math.round(G.array_length_m / 0.25))
    const pts: number[] = []
    for (let i = 1; i < rows; i++) {
      const x = -G.array_length_m / 2 + (i * G.array_length_m) / rows
      pts.push(x, 0.017, -G.array_width_m / 2, x, 0.017, G.array_width_m / 2)
    }
    const lines = new THREE.BufferGeometry()
    lines.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3))
    plate.add(new THREE.LineSegments(lines, new THREE.LineBasicMaterial({ color: P.rule })))
    plate.position.set(0, G.deck_z + 0.06, 0)
    plate.rotation.z = (G.array_tilt_deg * Math.PI) / 180
    root.add(plate)
    root.add(rod(V(0, top, 0), V(0, G.deck_z + 0.05, 0), 0.02, P.contour, P))
  } else if (G.power_kind === 'rtg') {
    const [d, len] = G.rtg_dims_m
    const rtg = part(new THREE.CylinderGeometry(d / 2, d / 2, len, 20, 1), P.rtg, P, 30)
    rtg.position.set(G.rtg_center[0], G.rtg_center[1], 0)
    rtg.rotation.z = 0.95 // leans back off the rear deck, like MSL / M2020
    root.add(rtg)
    // cooling fins
    for (let k = 0; k < 4; k++) {
      const fin = part(new THREE.BoxGeometry(0.01, len * 0.9, d * 1.5), P.rtg, P)
      fin.rotation.y = (k * Math.PI) / 4
      rtg.add(fin)
    }
  }

  // mast + head
  if (!G.camera_on_body) {
    const base = V(G.mast_x, top, W * 0.3)
    const tip = V(G.mast_x, G.mast_height_m - 0.08, W * 0.3)
    root.add(rod(base, tip, 0.035, P.sheet, P))
    const head = part(new THREE.BoxGeometry(0.16, 0.14, 0.34), P.sheet, P)
    head.position.set(tip.x, G.mast_height_m - 0.03, tip.z)
    root.add(head)
  } else {
    const head = part(new THREE.BoxGeometry(0.08, 0.08, 0.2), P.sheet, P)
    head.position.set(L / 2 - 0.05, Math.min(G.mast_height_m, top) + 0.04, 0)
    root.add(head)
  }

  // arm, half-stowed: shoulder -> elbow forward -> turret near the ground
  if (G.arm_reach_m > 0.05) {
    const sh = V(G.shoulder_x, G.shoulder_z, -W * 0.15)
    const el = V(G.shoulder_x + G.arm_reach_m * 0.45, G.shoulder_z + 0.08, -W * 0.15)
    const wr = V(G.shoulder_x + G.arm_reach_m * 0.7, Math.max(0.12, G.shoulder_z - G.arm_reach_m * 0.3), -W * 0.15)
    const ar = Math.max(0.015, Math.min(0.04, G.arm_reach_m * 0.02))
    root.add(rod(sh, el, ar, P.sheet, P))
    root.add(rod(el, wr, ar, P.sheet, P))
    const t = Math.max(0.05, G.arm_reach_m * 0.08)
    const turret = part(new THREE.BoxGeometry(t, t, t), P.contour, P)
    turret.position.copy(wr)
    root.add(turret)
  }

  // comms dish
  const dish = part(new THREE.CylinderGeometry(0.12, 0.04, 0.05, 18, 1), P.sheet, P, 30)
  dish.position.copy(V(G.comms_xy[0], top + 0.08, G.comms_xy[1]))
  root.add(dish)
  root.add(rod(V(G.comms_xy[0], top, G.comms_xy[1]), V(G.comms_xy[0], top + 0.06, G.comms_xy[1]), 0.015, P.contour, P))
  return root
}

function disposeTree(o: THREE.Object3D) {
  o.traverse((c) => {
    const m = c as THREE.Mesh
    m.geometry?.dispose?.()
    const mat = m.material as THREE.Material | THREE.Material[] | undefined
    if (Array.isArray(mat)) mat.forEach((x) => x.dispose())
    else mat?.dispose?.()
  })
}

/** Terrain ribbon along the traverse: true-scale elevation, soft sand and rock fields tinted. */
function buildTerrain(T: Terrain, halfW: number, P: Palette) {
  const n = T.x_m.length
  const pos: number[] = []
  const col: number[] = []
  const idx: number[] = []
  const ground = P.paper.clone().lerp(P.contour, 0.22)
  const sand = P.paper.clone().lerp(P.ochre, 0.5)
  const rock = P.paper.clone().lerp(P.basalt, 0.35)
  for (let i = 0; i < n; i++) {
    const s = Math.min(i, n - 2)
    const c = T.soft?.[s] ? sand : T.rock_field[s] ? rock : ground
    pos.push(T.x_m[i], T.elevation_m[i], -halfW, T.x_m[i], T.elevation_m[i], halfW)
    col.push(c.r, c.g, c.b, c.r, c.g, c.b)
    if (i < n - 1) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2)
  }
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  geo.setAttribute('color', new THREE.Float32BufferAttribute(col, 3))
  geo.setIndex(idx)
  geo.computeVertexNormals()
  const g = new THREE.Group()
  g.add(new THREE.Mesh(geo, new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide })))
  // chainage ticks across the ribbon every 10 m (100 m ticks run longer)
  const ticks: THREE.Vector3[] = []
  const last = T.x_m[n - 1]
  for (let x = 10; x < last; x += 10) {
    const y = elevAt(T, x) + 0.01
    const w = x % 100 === 0 ? halfW : halfW * 0.35
    ticks.push(new THREE.Vector3(x, y, -halfW), new THREE.Vector3(x, y, -halfW + w), new THREE.Vector3(x, y, halfW - w), new THREE.Vector3(x, y, halfW))
  }
  g.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(ticks), new THREE.LineBasicMaterial({ color: P.contour })))
  for (const z of [-halfW, halfW]) {
    const e = new THREE.BufferGeometry().setFromPoints(T.x_m.map((x, i) => new THREE.Vector3(x, T.elevation_m[i], z)))
    g.add(new THREE.Line(e, new THREE.LineBasicMaterial({ color: P.contour })))
  }
  return g
}

const elevAt = (T: Terrain, x: number) => {
  const n = T.x_m.length
  if (x <= T.x_m[0]) return T.elevation_m[0]
  if (x >= T.x_m[n - 1]) return T.elevation_m[n - 1]
  const i = Math.min(Math.max(Math.floor(x / T.segment_m), 0), n - 2)
  const f = (x - T.x_m[i]) / (T.x_m[i + 1] - T.x_m[i] || 1)
  return T.elevation_m[i] + f * (T.elevation_m[i + 1] - T.elevation_m[i])
}

const rockNote = (T: Terrain) => {
  const r = T.rocks3d
  if (!r || !r.shown) return 'No rocks on this route.'
  const part = r.shown < r.total ? `the ${r.shown.toLocaleString()} largest of ${r.total.toLocaleString()} rocks (${Math.round(r.min_height_m * 100)} cm tall and up)` : `all ${r.total.toLocaleString()} rocks`
  return `Rocks: ${part}, drawn within ${ROCK_WINDOW_M} m of the rover at their simulated size and lateral offset; the spot inside each ${T.segment_m} m segment is for display.`
}

interface SceneApi {
  setDrive: (on: boolean) => void
  setPos: (m: number) => void
  setModel: (obj: THREE.Object3D | null) => void
  palette: Palette
}

export default function Rover3D({ hash, geometry, terrain, distance, failX, progress, mode }: Props) {
  const host = useRef<HTMLDivElement>(null)
  const api = useRef<SceneApi | null>(null)
  const slider = useRef<HTMLInputElement>(null)
  const [drive, setDrive] = useState(false)
  const [playing, setPlaying] = useState(false)
  const [cad, setCad] = useState<'none' | 'checking' | 'available'>('checking')
  const [useCad, setUseCad] = useState(false)
  const [cadMsg, setCadMsg] = useState<string | null>(null)
  const [glError, setGlError] = useState(false)
  const endM = Math.min(failX ?? progress * distance, distance)
  const ok = mode === 'SUCCESS'

  // scene lifetime
  useEffect(() => {
    const el = host.current
    if (!el) return
    const P = readPalette()
    let renderer: THREE.WebGLRenderer
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true })
    } catch {
      setGlError(true)
      return
    }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
    el.appendChild(renderer.domElement)
    renderer.domElement.setAttribute('aria-hidden', 'true')
    const scene = new THREE.Scene()
    scene.background = P.paper
    scene.add(new THREE.HemisphereLight(0xffffff, P.contour, 2.1))
    const sun = new THREE.DirectionalLight(0xffffff, 1.4)
    sun.position.set(4, 8, 6)
    scene.add(sun)

    const span = Math.max(geometry.wheelbase_m + geometry.wheel_diameter_m, geometry.body_length_m, geometry.mast_height_m, 1)
    const camera = new THREE.PerspectiveCamera(32, 1, 0.05, 20000)
    const home = new THREE.Vector3(span * 1.5, span * 0.95, span * 1.75)
    camera.position.copy(home)
    const controls = new OrbitControls(camera, renderer.domElement)
    controls.target.set(0, geometry.mast_height_m * 0.4, 0)
    controls.enableDamping = false
    controls.maxPolarAngle = Math.PI * 0.495
    controls.update()

    // drafting grid, 0.5 m cells
    const gsize = Math.ceil(span * 3)
    const grid = new THREE.GridHelper(gsize, gsize * 2, P.contour, P.rule)
    scene.add(grid)

    const rover = new THREE.Group()
    let model: THREE.Object3D = buildRover(geometry, P)
    rover.add(model)
    scene.add(rover)

    // drive scene (built lazily)
    let driveGroup: THREE.Group | null = null
    let trail: THREE.Line | null = null
    let curX = 0
    const pitchAt = (x: number) => {
      const h = geometry.wheelbase_m / 2 || 0.5
      return Math.atan2(elevAt(terrain, x + h) - elevAt(terrain, x - h), 2 * h)
    }
    // rocks: one instanced low-poly mesh, refilled with the rocks in a window around the rover
    const rocks = terrain.rocks3d?.rocks ?? []
    const halfW = Math.max(geometry.track_width_m / 2 + 1.2, rocks.length ? (terrain.rocks3d?.band_m ?? 0) + 0.3 : 0)
    let rockMesh: THREE.InstancedMesh | null = null
    let rockAt = Number.NaN
    const updateRocks = (x: number) => {
      if (!rockMesh || Math.abs(x - rockAt) < ROCK_STEP_M) return
      rockAt = x
      const m = new THREE.Matrix4()
      const q = new THREE.Quaternion()
      const e = new THREE.Euler()
      const p = new THREE.Vector3()
      const sc = new THREE.Vector3()
      let k = 0
      for (let i = 0; i < rocks.length; i++) {
        const [rx, ry, d, h] = rocks[i]
        if (rx < x - ROCK_WINDOW_M || rx > x + ROCK_WINDOW_M) continue
        const j = (i * 0.618034) % 1 // golden-ratio hash: stable per-rock shape and yaw
        e.set((j - 0.5) * 0.4, j * Math.PI * 2, (0.5 - j) * 0.3)
        q.setFromEuler(e)
        p.set(rx, elevAt(terrain, rx), -ry) // half buried: centre at ground level, top at +h
        sc.set(d * (0.85 + 0.3 * j), 2 * h, d * (1.15 - 0.3 * j))
        rockMesh.setMatrixAt(k++, m.compose(p, q, sc))
      }
      rockMesh.count = k
      rockMesh.instanceMatrix.needsUpdate = true
      rockMesh.computeBoundingSphere()
    }
    const buildDrive = () => {
      const g = new THREE.Group()
      g.add(buildTerrain(terrain, halfW, P))
      if (rocks.length) {
        const mat = new THREE.MeshLambertMaterial({ color: P.basalt.clone().lerp(P.paper, 0.2), flatShading: true })
        rockMesh = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(0.5, 0), mat, rocks.length)
        rockMesh.count = 0
        rockMesh.frustumCulled = false
        g.add(rockMesh)
      }
      const pts = terrain.x_m.map((x, i) => new THREE.Vector3(x, terrain.elevation_m[i] + 0.03, 0))
      trail = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: P.ink }))
      g.add(trail)
      // station mark: stop-bar post (fail) or finish post
      const z0 = elevAt(terrain, endM)
      const postH = Math.max(geometry.mast_height_m * 1.4, 2)
      const color = ok ? P.sage : P.rust
      const post = new THREE.Mesh(new THREE.BoxGeometry(0.08, postH, 0.08), new THREE.MeshLambertMaterial({ color }))
      post.position.set(endM, z0 + postH / 2, -halfW)
      g.add(post)
      const bar = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.08, 2 * halfW), new THREE.MeshLambertMaterial({ color }))
      bar.position.set(endM, z0 + postH, 0)
      g.add(bar)
      for (const s of terrain.stops_m) {
        const zs = elevAt(terrain, s)
        const tick = new THREE.Mesh(new THREE.BoxGeometry(0.04, 1, 0.04), new THREE.MeshLambertMaterial({ color: P.ink3 }))
        tick.position.set(s, zs + 0.5, halfW)
        g.add(tick)
      }
      return g
    }
    const place = (x: number) => {
      const dx = x - curX
      curX = x
      rover.position.set(x, elevAt(terrain, x), 0)
      rover.rotation.z = pitchAt(x)
      camera.position.x += dx
      controls.target.x += dx
      const dy = rover.position.y + geometry.mast_height_m * 0.4 - controls.target.y
      controls.target.y += dy
      camera.position.y += dy
      updateRocks(x)
      if (trail) {
        const i = Math.max(1, Math.min(terrain.x_m.length, Math.floor(x / terrain.segment_m) + 1))
        trail.geometry.setDrawRange(0, i)
      }
      controls.update()
    }

    const resize = () => {
      const w = el.clientWidth || 1
      const h = el.clientHeight || 1
      renderer.setSize(w, h, false)
      renderer.domElement.style.width = '100%'
      renderer.domElement.style.height = '100%'
      camera.aspect = w / h
      camera.updateProjectionMatrix()
      render()
    }
    const render = () => renderer.render(scene, camera)
    controls.addEventListener('change', render)
    const ro = new ResizeObserver(resize)
    ro.observe(el)
    resize()

    api.current = {
      palette: P,
      setDrive: (on) => {
        if (on && !driveGroup) {
          driveGroup = buildDrive()
          scene.add(driveGroup)
        }
        if (driveGroup) driveGroup.visible = on
        grid.visible = !on
        if (!on) {
          rover.position.set(0, 0, 0)
          rover.rotation.z = 0
          curX = 0
          camera.position.copy(home)
          controls.target.set(0, geometry.mast_height_m * 0.4, 0)
          controls.update()
        } else {
          // chase view from the side and behind, wide enough to read the slope
          const D = Math.max(span * 5, 9)
          const y0 = elevAt(terrain, 0)
          camera.position.set(-D * 0.55, y0 + D * 0.32, D * 0.95)
          controls.target.set(D * 0.25, y0 + geometry.mast_height_m * 0.4, 0)
          curX = 0
          place(0)
        }
        render()
      },
      setPos: (m) => {
        place(m)
        render()
      },
      setModel: (obj) => {
        rover.remove(model)
        disposeTree(model)
        model = obj ?? buildRover(geometry, P)
        rover.add(model)
        render()
      },
    }

    return () => {
      api.current = null
      ro.disconnect()
      controls.removeEventListener('change', render)
      controls.dispose()
      disposeTree(scene)
      renderer.dispose()
      renderer.domElement.remove()
    }
  }, [geometry, terrain, endM, ok])

  // CAD availability (vite preview / static hosts may answer a missing file with index.html)
  useEffect(() => {
    let live = true
    setCad('checking')
    setUseCad(false)
    fetch(`./data/cad/${hash}.glb`, { method: 'HEAD' })
      .then((r) => {
        const type = r.headers.get('content-type') ?? ''
        if (live) setCad(r.ok && !type.includes('text/html') ? 'available' : 'none')
      })
      .catch(() => live && setCad('none'))
    return () => {
      live = false
    }
  }, [hash])

  useEffect(() => {
    const a = api.current
    if (!a) return
    if (!useCad) {
      a.setModel(null)
      setCadMsg(null)
      return
    }
    let live = true
    setCadMsg('Loading CAD model…')
    import('three/addons/loaders/GLTFLoader.js')
      .then(({ GLTFLoader }) => new GLTFLoader().loadAsync(`./data/cad/${hash}.glb`))
      .then((gltf) => {
        if (!live || !api.current) return
        const P = api.current.palette
        const obj = gltf.scene
        // engineering look: replace materials, add edges
        const meshes: THREE.Mesh[] = []
        obj.traverse((c) => {
          if ((c as THREE.Mesh).isMesh) meshes.push(c as THREE.Mesh)
        })
        for (const m of meshes) {
          m.material = new THREE.MeshLambertMaterial({ color: P.body, flatShading: true }) // compact GLBs carry no normals
          m.add(new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry, 30), new THREE.LineBasicMaterial({ color: P.ink })))
        }
        // sit it on the ground, centred
        const box = new THREE.Box3().setFromObject(obj)
        const c = box.getCenter(new THREE.Vector3())
        const wrap = new THREE.Group()
        obj.position.set(-c.x, -box.min.y, -c.z)
        wrap.add(obj)
        api.current.setModel(wrap)
        setCadMsg(null)
      })
      .catch(() => {
        if (!live) return
        setCadMsg('CAD model could not be loaded; showing the procedural model.')
        setUseCad(false)
      })
    return () => {
      live = false
    }
  }, [useCad, hash])

  useEffect(() => {
    api.current?.setDrive(drive)
    setPlaying(false)
    if (slider.current) slider.current.value = '0'
    if (drive && reducedMotion()) {
      api.current?.setPos(endM)
      if (slider.current) slider.current.value = String(endM)
    }
  }, [drive, endM])

  useEffect(() => {
    if (!playing) return
    let raf = 0
    const start = performance.now()
    const from = Number(slider.current?.value ?? 0) >= endM - 0.01 ? 0 : Number(slider.current?.value ?? 0)
    const dur = Math.max(3000, Math.min(14000, ((endM - from) / Math.max(distance, 1)) * 14000))
    const step = (t: number) => {
      const k = Math.min(1, (t - start) / dur)
      const x = from + (endM - from) * k
      api.current?.setPos(x)
      if (slider.current) slider.current.value = String(x)
      if (k < 1) raf = requestAnimationFrame(step)
      else setPlaying(false)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [playing, endM, distance])

  if (glError) return <p className="empty">This browser could not start WebGL, so the 3D view is unavailable. The drawings tab shows the same design.</p>

  return (
    <div className="v3d">
      <div className="v3d-tools" role="group" aria-label="3D view options">
        <label className="check">
          <input type="checkbox" checked={drive} onChange={(e) => setDrive(e.target.checked)} />
          Drive the traverse
        </label>
        {cad === 'available' && (
          <label className="check">
            <input type="checkbox" checked={useCad} onChange={(e) => setUseCad(e.target.checked)} />
            CAD model
          </label>
        )}
        {cad === 'none' && <span className="fine v3d-note">No CAD export for this design</span>}
      </div>
      <div className="v3d-stage" ref={host} />
      {cadMsg && <p className="fine" role="status">{cadMsg}</p>}
      {drive && (
        <div className="v3d-drive">
          {!reducedMotion() && (
            <button className="btn" onClick={() => setPlaying((p) => !p)}>
              {playing ? 'Pause' : 'Play'}
            </button>
          )}
          <input
            ref={slider}
            type="range"
            min={0}
            max={endM}
            step={Math.max(endM / 500, 0.1)}
            defaultValue={0}
            aria-label="Position along the traverse, metres"
            onInput={(e) => {
              setPlaying(false)
              api.current?.setPos(Number((e.target as HTMLInputElement).value))
            }}
          />
          <span className={`code ${ok ? '' : 'v3d-fail'}`}>
            {ok ? `finish ${distance.toFixed(0)} m` : `${MODE_CODE[mode]} ${endM.toFixed(0)} m`}
          </span>
        </div>
      )}
      <p className="fine">
        {drive
          ? `Route at true scale, ticks every 10 m; sand-tinted ground is soft sand, slate is rock field. ${rockNote(terrain)}`
          : 'Built from the layout: drag to orbit, scroll to zoom. Grid cells 0.5 m.'}
      </p>
    </div>
  )
}
