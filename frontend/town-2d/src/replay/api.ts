// 回放页从管理服务读录像：列表、header、录像时的地图和每段原文。
// 录像怎么读、header 怎么校验只在 scripts/replay/reel.mjs；这里只管取文件和解压。
import type { MapDocument } from 'town-shared/mapDocument'
import type { ReelView } from 'town-shared/protocol'
import { parseHeader } from '../../../../scripts/replay/reel.mjs'

export interface ReelHeader {
  id: string
  format: number
  world_id: string
  map_hash: string
  started_at: number
  ended_at?: number
  from_clock: string
  to_clock: string
  segments: number
  [key: string]: unknown
}

export interface LoadedReel {
  id: string
  header: ReelHeader
  map: MapDocument
  segments: string[]
  reels: ReelView[]
}

async function response(path: string) {
  const res = await fetch(path, { cache: 'no-store' })
  if (res.ok) return res
  let message = `读取录像失败（${res.status}）`
  try {
    const body = (await res.json()) as { error?: unknown }
    if (typeof body.error === 'string') message = body.error
  } catch {
    // 保留状态码说明
  }
  throw Error(message)
}

async function gunzip(res: Response) {
  if (!res.body) throw Error('录像文件是空的')
  return new Response(res.body.pipeThrough(new DecompressionStream('gzip'))).text()
}

export async function listReels(town: string): Promise<ReelView[]> {
  const res = await response(`/api/towns/${encodeURIComponent(town)}/recordings`)
  const data = (await res.json()) as { reels?: ReelView[] }
  return Array.isArray(data.reels) ? data.reels : []
}

/** 读一卷：不给 reel 时读最新的一卷（列表第一项，和 scripts/replay 一致） */
export async function loadReel(town: string, wanted?: string): Promise<LoadedReel> {
  const reels = await listReels(town)
  if (!reels.length) throw Error('这个小镇还没有录像')
  const id = wanted ?? reels[0].id
  if (!reels.some((reel) => reel.id === id)) throw Error('这一卷录像不存在或已删除')
  const base = `/api/towns/${encodeURIComponent(town)}/recordings/${encodeURIComponent(id)}`
  const raw = (await (await response(`${base}/header.json`)).json()) as unknown
  const header = parseHeader(id, raw) as ReelHeader
  const mapResponse = await response(
    `/api/towns/${encodeURIComponent(town)}/recordings/maps/${encodeURIComponent(header.map_hash)}`
  )
  let map: MapDocument
  try {
    map = JSON.parse(await gunzip(mapResponse)) as MapDocument
  } catch (error) {
    throw Error(`录像地图读不出来：${error instanceof Error ? error.message : String(error)}`)
  }
  const segments: string[] = []
  for (let i = 0; i < header.segments; i++) {
    const name = String(i).padStart(3, '0')
    let found = false
    for (const suffix of ['.jsonl.gz', '.jsonl']) {
      const res = await fetch(`${base}/${name}${suffix}`, { cache: 'no-store' })
      if (!res.ok) {
        if (res.status === 404) continue
        throw Error(`读取录像第 ${i + 1} 段失败（${res.status}）`)
      }
      const text = suffix.endsWith('.gz') ? await gunzip(res) : await res.text()
      segments.push(text.trimStart())
      found = true
      break
    }
    if (!found) throw Error(`录像缺少第 ${i + 1} 段`)
  }
  return { id, header, map, segments, reels }
}
