import { useMemo, useState } from 'react'
import type { AppData, CatalogPart } from '../types'
import { SLOT_LABEL, kg } from '../format'

type Key = 'name' | 'source_rover' | 'mass_kg'

const UNIT: Record<string, string> = { m: 'm', kg: 'kg', w: 'W', wh: 'Wh', nm: 'N·m', mps: 'm/s', m2: 'm²', kbps: 'kbit/s', deg: '°' }
const specLabel = (k: string) => {
  const t = k.replace(/_/g, ' ').replace(/ (m|kg|w|wh|nm|mps|m2|kbps|deg)$/i, (u) => ` (${UNIT[u.trim().toLowerCase()] ?? u.trim()})`)
  return t.charAt(0).toUpperCase() + t.slice(1)
}

export function CatalogView({ data }: { data: AppData }) {
  const slots = Object.keys(data.catalog.slots)
  const [slot, setSlot] = useState(slots[0])
  const [showSyn, setShowSyn] = useState(false)
  const [key, setKey] = useState<Key>('mass_kg')
  const [asc, setAsc] = useState(false)
  const parts = data.catalog.slots[slot]
  const specKeys = useMemo(() => Object.keys(parts[0]?.specs ?? {}), [parts])
  const rows = useMemo(() => {
    const r = parts.filter((p) => showSyn || !p.synthetic)
    const v = (p: CatalogPart) => p[key]
    return [...r].sort((a, b) => {
      const x = v(a)
      const y = v(b)
      const c = typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y))
      return asc ? c : -c
    })
  }, [parts, showSyn, key, asc])
  const sortBy = (k: Key) => {
    if (k === key) setAsc(!asc)
    else {
      setKey(k)
      setAsc(k !== 'mass_kg')
    }
  }
  const aria = (k: Key) => (k === key ? (asc ? 'ascending' : 'descending') : 'none')
  const nReal = parts.filter((p) => !p.synthetic).length
  return (
    <section className="work" aria-labelledby="cat-h">
      <header className="work-head">
        <div>
          <h1 id="cat-h">Parts catalog</h1>
          <p className="lede">
            Seeded from seven flown rovers; synthetic variants interpolate between them. Rows marked est. carry engineering
            estimates where no figure is published. Version <span className="code">{data.catalog.version}</span>.
          </p>
        </div>
      </header>
      <div className="filters">
        <div className="tabs" role="tablist" aria-label="Slot">
          {slots.map((s) => (
            <button key={s} role="tab" aria-selected={s === slot} className={s === slot ? 'on' : ''} onClick={() => setSlot(s)}>
              {SLOT_LABEL[s] ?? s}
            </button>
          ))}
        </div>
        <label className="check">
          <input type="checkbox" checked={showSyn} onChange={(e) => setShowSyn(e.target.checked)} />
          Show synthetic variants ({parts.length - nReal})
        </label>
      </div>
      <div className="table-wrap" role="tabpanel">
        <table className="catalog">
          <thead>
            <tr>
              <th scope="col" aria-sort={aria('name')}><button onClick={() => sortBy('name')}>Part</button></th>
              <th scope="col" aria-sort={aria('source_rover')}><button onClick={() => sortBy('source_rover')}>From</button></th>
              <th scope="col" className="num" aria-sort={aria('mass_kg')}><button onClick={() => sortBy('mass_kg')}>Mass (kg)</button></th>
              {specKeys.map((k) => <th key={k} scope="col" className="num">{specLabel(k)}</th>)}
            </tr>
          </thead>
          <tbody>
            {rows.map((p) => (
              <tr key={p.id} className={p.synthetic ? 'syn' : ''}>
                <th scope="row" title={p.notes || p.source}>
                  {p.name}
                  {p.estimated && !p.synthetic && <abbr className="est" title={p.notes}>est.</abbr>}
                </th>
                <td>{p.source_rover}</td>
                <td className="num">{kg(p.mass_kg)}</td>
                {specKeys.map((k) => {
                  const v = p.specs[k]
                  return <td key={k} className="num">{typeof v === 'number' ? (Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(v < 1 ? 3 : 2)) : String(v)}</td>
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
