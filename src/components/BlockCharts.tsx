import { useId, useMemo } from 'react'
import { CHART_SIDE, type ExpertGrid, type MaskChart } from '../model/blockCharts'
import type { LayerRoute } from '../model/routing'
import { KdaDecayGradient } from './KdaDecay'

/** Room left of the mask for the attention-sink bar: 3 wide, 3 clear. */
const SINK = 6

/** The attention mask (sink bar on the left) in its CHART_SIDE square, and the keys one query sees of the tokens shown. */
export function MaskFigure({ m }: { m: MaskChart }) {
  const gradient = `kda-${useId().replace(/[^\w-]/g, '')}`
  const S = CHART_SIDE
  return (
    <figure className="chart-figure">
      <svg className={`chart-svg net-mask ${m.kind}`} viewBox={`${-SINK} 0 ${S + SINK} ${S}`} width={S + SINK} height={S} role="img" aria-label={m.title}>
        <title>{m.title}</title>
        {m.kind === 'linear' && <defs><KdaDecayGradient id={gradient} /></defs>}
        <rect className="net-mask-bg" width={S} height={S} />
        {m.path
          ? <path className="net-mask-on" d={m.path} />
          : <polygon className="net-mask-on" points={m.points} fill={m.kind === 'linear' ? `url(#${gradient})` : undefined} />}
        {(m.kind === 'sliding' || m.kind === 'full') && <rect className="net-mask-sink" x={-SINK} width={3} height={S} />}
      </svg>
      <figcaption>{m.keys}/{m.shown} keys</figcaption>
    </figure>
  )
}

/** Cell `e` of an expert grid, row-major, square and centred in its pitch with half a gap on every side. */
function cellAt(gr: ExpertGrid, e: number) {
  const s = gr.pitch - gr.gap
  return { x: gr.gap / 2 + (e % gr.cols) * gr.pitch, y: gr.gap / 2 + Math.floor(e / gr.cols) * gr.pitch, rx: s * 0.2, width: s, height: s }
}

/** Every expert as a cell in a frame that hugs them; the token's routed ones lit, heavier ones stronger. */
export function ExpertFigure({ grid, route, title }: { grid: ExpertGrid; route?: LayerRoute; title: string }) {
  const cells = useMemo(() => Array.from({ length: grid.cols * grid.rows }, (_, e) => (
    <rect key={e} className={e < grid.experts ? 'net-expert' : 'net-expert pad'} {...cellAt(grid, e)} />
  )), [grid])
  const label = `${title}${route ? `: ${route.experts.join(' · ')}` : ''}`
  return (
    <figure className="chart-figure">
      <svg className="chart-svg" viewBox={`0 0 ${grid.width} ${grid.height}`} width={grid.width} height={grid.height} role="img" aria-label={label}>
        <title>{label}</title>
        <rect className="net-mask-bg" width={grid.width} height={grid.height} />
        {cells}
        {route?.experts.map((e, j) => (
          <rect key={e} className="net-expert on" {...cellAt(grid, e)} style={{ opacity: 0.35 + (0.65 * route.weights[j]) / route.weights[0] }}>
            <title>{`expert ${e} · w=${route.weights[j].toFixed(3)}`}</title>
          </rect>
        ))}
      </svg>
      <figcaption>{route?.experts.length ?? 0}/{grid.experts} experts</figcaption>
    </figure>
  )
}
