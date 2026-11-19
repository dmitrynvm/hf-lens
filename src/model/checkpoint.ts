import { HUB } from './hub'

/** Reading a Hugging Face safetensors checkpoint by HTTP range: its index, each shard's header, then any tensor's bytes. */

export const fileUrl = (repo: string, file: string) => `${HUB}/${repo}/resolve/main/${file}`

export async function fetchRange(url: string, start: number, end: number): Promise<ArrayBuffer> {
  const res = await fetch(url, { headers: { Range: `bytes=${start}-${end}` } })
  if (res.status !== 206) throw new Error(`${url.split('/').pop()}: range request returned HTTP ${res.status}`)
  return res.arrayBuffer()
}

/** A promise cache that forgets rejections, so a retry refetches. */
export function cached<T>(cache: Map<string, Promise<T>>, key: string, load: () => Promise<T>): Promise<T> {
  let p = cache.get(key)
  if (!p) {
    p = load()
    p.catch(() => cache.delete(key))
    cache.set(key, p)
  }
  return p
}

/** Little-endian BF16 (the high half of an f32), F16 or F32 values. */
export function decodeFloats(dtype: string, buf: ArrayBuffer): Float32Array {
  if (dtype === 'F32') return new Float32Array(buf)
  const half = new Uint16Array(buf)
  if (dtype === 'BF16') {
    const out = new Uint32Array(half.length)
    for (let i = 0; i < half.length; i++) out[i] = half[i] << 16
    return new Float32Array(out.buffer)
  }
  if (dtype === 'F16') {
    return Float32Array.from(half, (h) => {
      const exp = (h >> 10) & 31
      const man = h & 1023
      const v = exp === 0 ? (man / 1024) * 2 ** -14 : exp === 31 ? (man ? NaN : Infinity) : (1 + man / 1024) * 2 ** (exp - 15)
      return h & 0x8000 ? -v : v
    })
  }
  throw new Error(`dtype ${dtype} not supported`)
}

export interface TensorEntry {
  dtype: string
  shape: number[]
  data_offsets: [number, number]
}

export interface ShardHeader {
  /** Length of the JSON header, after its 8-byte length prefix. */
  headerLen: number
  tensors: Record<string, TensorEntry>
}

/** The single file of an unsharded checkpoint. */
export const SINGLE_FILE = 'model.safetensors'

const indexes = new Map<string, Promise<Map<string, string> | null>>()
const headers = new Map<string, Promise<ShardHeader>>()

/** Tensor name → shard file, from the repo's index; null when the checkpoint is one file (no index). Fetched once per repo. */
export function loadIndex(repo: string): Promise<Map<string, string> | null> {
  return cached(indexes, repo, async () => {
    const res = await fetch(fileUrl(repo, 'model.safetensors.index.json'))
    if (res.status === 404) return null
    if (!res.ok) throw new Error(`model.safetensors.index.json: HTTP ${res.status} from ${repo}`)
    const { weight_map } = (await res.json()) as { weight_map: Record<string, string> }
    return new Map(Object.entries(weight_map))
  })
}

/** A shard's header: every tensor's dtype, shape and byte span. Fetched once per shard. */
export function loadHeader(repo: string, shard: string): Promise<ShardHeader> {
  return cached(headers, `${repo}:${shard}`, async () => {
    const url = fileUrl(repo, shard)
    const headerLen = Number(new DataView(await fetchRange(url, 0, 7)).getBigUint64(0, true))
    if (headerLen > 100_000_000) throw new Error('safetensors header too large')
    const tensors = JSON.parse(new TextDecoder().decode(await fetchRange(url, 8, 8 + headerLen - 1))) as Record<string, TensorEntry>
    return { headerLen, tensors }
  })
}

/** Membership test over the checkpoint's tensor names. */
export interface TensorNames {
  has(name: string): boolean
}

/** The checkpoint's tensor names: the index itself (no copy: a big one holds ~500K), or the single file's header. */
export async function tensorNames(repo: string): Promise<TensorNames> {
  const index = await loadIndex(repo)
  return index ?? new Set(Object.keys((await loadHeader(repo, SINGLE_FILE)).tensors))
}

/** A tensor in its shard file: its stored dtype and shape, and the file offset of its first byte. */
export interface Located {
  repo: string
  shard: string
  name: string
  dtype: string
  shape: number[]
  start: number
}

/** Where tensor `name` lives; rejects when the checkpoint has no such tensor. */
export async function locate(repo: string, name: string): Promise<Located> {
  const index = await loadIndex(repo)
  const shard = index ? index.get(name) : SINGLE_FILE
  if (!shard) throw new Error(`no ${name} in ${repo}'s safetensors index`)
  const { headerLen, tensors } = await loadHeader(repo, shard)
  const t = tensors[name]
  if (!t) throw new Error(`no ${name} in ${shard}`)
  return { repo, shard, name, dtype: t.dtype, shape: t.shape, start: 8 + headerLen + t.data_offsets[0] }
}

/** `length` bytes of a located tensor from byte `offset` within it. */
export function readBytes(t: Located, offset: number, length: number): Promise<ArrayBuffer> {
  return fetchRange(fileUrl(t.repo, t.shard), t.start + offset, t.start + offset + length - 1)
}
