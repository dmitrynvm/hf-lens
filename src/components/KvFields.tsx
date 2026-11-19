import { useId, useMemo } from 'react'
import { contextStops, KV_DTYPE_BYTES, KV_DTYPES, SEQ_STOPS, type KvDtype, type KvSetup } from '../model/kvcache'
import { formatTokens } from '../model/params'

/** A labelled range over `stops`, the current stop written beside the label; arrow keys step it natively. */
function StopSlider({ label, stops, value, format, valueText, title, onChange }: {
  label: string
  stops: readonly number[]
  value: number
  format: (v: number) => string
  valueText: (v: number) => string
  title: string
  onChange: (v: number) => void
}) {
  const id = useId()
  const i = Math.max(0, stops.indexOf(value))
  return (
    <div className="field">
      <div className="stop-slider-head">
        <label className="field-label" htmlFor={id}>{label}</label>
        <output className="stop-slider-value" htmlFor={id}>{format(stops[i])}</output>
      </div>
      <input
        id={id} type="range" className="stop-slider"
        min={0} max={stops.length - 1} step={1} value={i}
        disabled={stops.length < 2}
        aria-valuetext={valueText(stops[i])}
        title={title}
        onChange={(e) => onChange(stops[Number(e.target.value)])}
      />
    </div>
  )
}

/** How a deployment sizes the KV cache (vLLM `--max-model-len`, `--max-num-seqs`, `--kv-cache-dtype`): context and sequences as sliders over powers of two, the element format as a select. */
export function KvFields({ kv, max, onCtx, onSeqs, onDtype }: {
  kv: KvSetup
  max: number
  onCtx: (ctx: number | null) => void
  onSeqs: (seqs: number) => void
  onDtype: (dtype: KvDtype) => void
}) {
  const dtypeId = useId()
  const stops = useMemo(() => contextStops(max), [max])
  return (
    <>
      <StopSlider
        label="Context" stops={stops} value={kv.ctx} format={formatTokens}
        valueText={(t) => `${t.toLocaleString('en-US')} tokens`}
        title={`Tokens the KV cache is sized for (vLLM --max-model-len); at most ${max.toLocaleString('en-US')} (max_position_embeddings)`}
        onChange={(t) => onCtx(t === max ? null : t)}
      />
      <StopSlider
        label="Sequences" stops={SEQ_STOPS} value={kv.seqs} format={String}
        valueText={(s) => `${s} ${s === 1 ? 'sequence' : 'sequences'}`}
        title={`Sequences whose KV cache is held at once (vLLM --max-num-seqs); at most ${SEQ_STOPS[SEQ_STOPS.length - 1]}`}
        onChange={onSeqs}
      />
      <div className="field">
        <label className="field-label" htmlFor={dtypeId}>KV cache dtype</label>
        <div className="field-input">
          <select
            id={dtypeId}
            value={kv.dtype}
            title="Element format of cached K, V, MLA latents and index keys (vLLM --kv-cache-dtype); the KDA state keeps bf16 conv and fp32 recurrent state"
            onChange={(e) => {
              onDtype(e.target.value as KvDtype)
              e.currentTarget.blur()
            }}
            onKeyDown={(e) => {
              if (e.code === 'Space' || e.key === 'Enter') e.currentTarget.blur()
            }}
          >
            {KV_DTYPES.map((d) => <option key={d} value={d}>{d} ({KV_DTYPE_BYTES[d]} B)</option>)}
          </select>
        </div>
      </div>
    </>
  )
}
