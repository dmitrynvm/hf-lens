import { cached, decodeFloats, fetchRange, fileUrl, loadHeader, loadIndex, SINGLE_FILE } from './checkpoint'

/** The two vocabulary-sized matrices whose rows the inspector reads: the input embedding and the output unembedding (lm_head). */
export type RowMatrix = 'embed' | 'head'

const SUFFIX: Record<RowMatrix, string> = { embed: 'embed_tokens.weight', head: 'lm_head.weight' }

/** Where a checkpoint's embedding or lm_head matrix sits inside its safetensors shard. */
export interface RowTable {
  repo: string
  shard: string
  key: string
  dtype: 'BF16' | 'F32'
  rows: number
  H: number
  /** Length of the shard's JSON header, after its 8-byte length prefix. */
  headerLen: number
  /** The tensor's first byte, from the start of the data section. */
  dataStart: number
}

export function findMatrixKey(names: Iterable<string>, matrix: RowMatrix): string | undefined {
  for (const n of names) if (n.endsWith(SUFFIX[matrix])) return n
  return undefined
}

/** File bytes of one row, both ends inclusive (an HTTP `Range`). */
export function rowByteRange(t: Pick<RowTable, 'dtype' | 'H' | 'headerLen' | 'dataStart'>, row: number): [start: number, end: number] {
  const bytes = t.dtype === 'BF16' ? 2 : 4
  const start = 8 + t.headerLen + t.dataStart + row * t.H * bytes
  return [start, start + t.H * bytes - 1]
}

export function rowStats(v: Float32Array): { rms: number; maxAbs: number } {
  let sum = 0
  let maxAbs = 0
  for (const x of v) {
    sum += x * x
    maxAbs = Math.max(maxAbs, Math.abs(x))
  }
  return { rms: Math.sqrt(sum / v.length), maxAbs }
}

const tables = new Map<string, Promise<RowTable>>()
const rowCache = new Map<string, Promise<Float32Array>>()

/** Locates the matrix: its shard from the index (or the single file), then its entry in that shard's header. */
export function loadRowTable(repo: string, matrix: RowMatrix): Promise<RowTable> {
  return cached(tables, `${repo}:${matrix}`, async () => {
    const suffix = SUFFIX[matrix]
    const index = await loadIndex(repo)
    let shard = SINGLE_FILE
    if (index) {
      const name = findMatrixKey(index.keys(), matrix)
      if (!name) throw new Error(`no ${suffix} tensor in ${repo}'s safetensors index`)
      shard = index.get(name)!
    }
    const { headerLen, tensors } = await loadHeader(repo, shard)
    const key = findMatrixKey(Object.keys(tensors), matrix)
    if (!key) throw new Error(`no ${suffix} tensor in ${shard}`)
    const { dtype, shape, data_offsets } = tensors[key]
    if (dtype !== 'BF16' && dtype !== 'F32') throw new Error(`${key} dtype ${dtype} not supported`)
    return { repo, shard, key, dtype, rows: shape[0], H: shape[1], headerLen, dataStart: data_offsets[0] }
  })
}

/** One row of the matrix, fetched by byte range. */
export function loadRow(t: RowTable, row: number): Promise<Float32Array> {
  return cached(rowCache, `${t.repo}:${t.key}:${row}`, async () => {
    const [start, end] = rowByteRange(t, row)
    return decodeFloats(t.dtype, await fetchRange(fileUrl(t.repo, t.shard), start, end))
  })
}
