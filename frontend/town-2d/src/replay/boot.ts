// 重演模式的开局：game.html?map=<小镇>&replay=1。不开世界，页面照常建画面，只是连接换成录像。
// 直接打开（或从世界观面板点「回放」）时从管理服务读录像列表和段文件，带自己的播放控制条；
// 拍摄脚本（scripts/replay/shoot.mjs）带 &shoot=1 打开，地图和录像由脚本经 window.__replay.provide 递进来。
import type { GameAudio } from 'town-shared/audio/controller'
import type { MapDocument, MapEntry } from 'town-shared/mapDocument'
import type { ReelView, ServerMsg } from 'town-shared/protocol'
import { $ } from 'town-shared/dom'
import { loadReel } from './api'
import { installClock } from './clock'
import { createDirector, type Director } from './director'
import { createReplaySource } from './source'
import { createReplayViewer } from './viewer'

/** 拍摄脚本递进来的东西 */
export interface ReplayInput {
  /** 小镇名，标签页标题用 */
  name: string
  /** 录像时的地图（recordings/maps/<摘要>.json.gz 解开的） */
  map: MapDocument
  /** 要重演的那几段原文（已解压），按先后排 */
  segments: string[]
  /** 连上以后先跳到哪（录像毫秒） */
  start: number
}

declare global {
  interface Window {
    __replay?: { provide(input: ReplayInput): void }
    director?: Director
  }
}

export interface ReplayOptions {
  /** 直接观看：不给时等拍摄脚本递进来 */
  viewer?: { reel?: string }
}

export async function startReplay(id: string, options: ReplayOptions = {}) {
  // 先留住浏览器自己的 rAF / 时间；装虚拟时钟后回放页的控制条还要靠它们逐帧推录像
  const nativeRaf = window.requestAnimationFrame.bind(window)
  const nativeNow = performance.now.bind(performance)
  // 先接管时钟：之后建的画面、气泡和定时器都认它
  const clock = installClock()
  let input: ReplayInput
  let reels: ReelView[] | undefined
  const viewer = options.viewer
  if (viewer) {
    document.body.classList.add('replay-viewer')
    $('game-loading-message').textContent = '正在读取录像'
    const loaded = await loadReel(id, viewer.reel)
    reels = loaded.reels
    input = {
      name: loaded.map.name || id,
      map: loaded.map,
      segments: loaded.segments,
      start: 0,
    }
  } else {
    input = await new Promise<ReplayInput>((resolve) => {
      window.__replay = { provide: resolve }
    })
  }
  const entry: MapEntry = {
    id,
    name: input.name,
    version: '',
    clientKind: '2d',
    description: '',
    available: true,
    endpoint: '',
    mapHash: input.map.content_hash,
    creation: null,
  }
  let forward: ((msg: ServerMsg) => void) | null = null
  let connected: ((recovered: boolean) => void) | null = null
  let speech: GameAudio['speech'] | undefined
  const source = createReplaySource(input.segments, {
    message: (msg) => forward?.(msg),
    connected: (recovered) => connected?.(recovered),
    local: () => {},
  })
  const { startGame } = await import('../main')
  const map = await startGame(entry, {
    document: input.map,
    connection: (events) => {
      forward = events.message
      connected = events.connected
      return source.connection(input.start)
    },
    voiceUnlocked: !!viewer,
    onAudio: (audio) => {
      speech = audio.speech
    },
  })
  const director = createDirector(map, source, clock, { manualCamera: !!viewer })
  director.seek(input.start)
  await director.ready
  window.director = director
  if (viewer && reels) {
    document.title = `${input.name} · 回放`
    createReplayViewer({
      townId: id,
      reels,
      reel: viewer.reel ?? reels[0].id,
      director,
      speech,
      raf: nativeRaf,
      now: nativeNow,
    })
  }
}
