import type { ServerMsg } from '../protocol'
import { readSwitch, saveSwitch } from './preference'

// 玩法发言的本地语音：狼人杀、执剑人之夜里新出现的发言按先后排队，交给管理服务的
// /api/towns/tts（ai00-engine tts，Qwen3-TTS）合成后播放；没配语音模型时静默跳过，不打扰玩家。
const ENABLED_KEY = 'ai-town:voice-enabled'
const MAX_QUEUE = 8
const COOLDOWN_MS = 60_000

/** 首页设定与游戏内菜单共用同一个开关 */
export const voicePreference = {
  enabled: () => readSwitch(ENABLED_KEY),
  toggle: () => saveSwitch(ENABLED_KEY, !readSwitch(ENABLED_KEY)),
}

type RosterMsg = Extract<ServerMsg, { type: 'roster' }>
interface SpeechLine {
  seat: number
  text: string
  at: number
}
interface Item {
  text: string
  voice: string
}

export function createVoiceController(
  button?: HTMLButtonElement | null,
  /** 回放页自动播放：WebView2 允许自动播放，不等玩家先点一下；浏览器拦下时退回等手势 */
  startUnlocked = false
) {
  let enabled = readSwitch(ENABLED_KEY)
  let unlocked = startUnlocked
  let disposed = false
  let unavailableUntil = 0
  let generation = 0
  let busy = false
  /** 回放页拖动进度条后，下一份名册只记作新的起点，不把跳过去之前已有的发言补播出来 */
  let suppress = false
  const initialized = new Set<string>()
  const seen = new Set<string>()
  const queue: Item[] = []
  let current: HTMLAudioElement | null = null
  let currentUrl: string | null = null
  /** 正在等当前这句放完；清空队列时叫醒等待，免得 busy 永远卡住 */
  let finishCurrent: (() => void) | null = null

  const state = button?.querySelector<HTMLElement>('.toggle-state')
  const updateButton = () => {
    if (!button) return
    if (state) state.textContent = enabled ? '开' : '关'
    else button.textContent = enabled ? '语音：开' : '语音：关'
    button.setAttribute('aria-label', enabled ? '语音：开' : '语音：关')
    button.setAttribute('aria-pressed', String(enabled))
    button.title = enabled ? '玩法发言语音已开启（点击关闭）' : '玩法发言语音已关闭（点击开启）'
  }
  const stopCurrent = () => {
    if (current) {
      current.pause()
      current.removeAttribute('src')
      current.load()
      current = null
    }
    finishCurrent?.()
    finishCurrent = null
    if (currentUrl) {
      URL.revokeObjectURL(currentUrl)
      currentUrl = null
    }
  }
  const clearQueue = () => {
    generation++
    queue.length = 0
    stopCurrent()
  }
  const pump = async () => {
    if (busy || disposed || !enabled || !unlocked || document.hidden) return
    if (performance.now() < unavailableUntil) {
      queue.length = 0
      return
    }
    const item = queue.shift()
    if (!item) return
    busy = true
    const gen = generation
    try {
      const response = await fetch('/api/towns/tts', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-Town-Client': '1' },
        body: JSON.stringify({ text: item.text, voice: item.voice }),
      })
      if (!response.ok) {
        unavailableUntil = performance.now() + COOLDOWN_MS
        return
      }
      const blob = await response.blob()
      if (gen !== generation || disposed || !enabled) return
      const url = URL.createObjectURL(blob)
      currentUrl = url
      const audio = new Audio(url)
      audio.volume = 0.9
      current = audio
      let blocked = false
      await new Promise<void>((resolve) => {
        let done = false
        const finish = () => {
          if (done) return
          done = true
          if (finishCurrent === finish) finishCurrent = null
          resolve()
        }
        finishCurrent = finish
        audio.addEventListener('ended', finish, { once: true })
        audio.addEventListener('error', finish, { once: true })
        void audio.play().catch(() => {
          blocked = true
          finish()
        })
      })
      if (current === audio) current = null
      if (currentUrl === url) {
        URL.revokeObjectURL(url)
        currentUrl = null
      }
      if (blocked && gen === generation && !disposed && enabled) {
        // 浏览器还没允许出声：把这一句放回队首，等玩家点一下或按一下键再放
        queue.unshift(item)
        unlocked = false
        return
      }
    } catch {
      unavailableUntil = performance.now() + COOLDOWN_MS
    } finally {
      busy = false
      if (gen === generation && !disposed) void pump()
    }
  }
  const enqueue = (text: string, voice: string) => {
    if (!enabled || disposed) return
    if (queue.length >= MAX_QUEUE) queue.shift()
    queue.push({ text, voice })
    void pump()
  }
  const roster = (msg: RosterMsg) => {
    const view = msg.game_mode
    if (!view) return
    const kind = view.kind
    const first = suppress || !initialized.has(kind)
    const collect = (
      seats: readonly { seat: number; id: string; name: string }[],
      channel: string,
      lines: readonly SpeechLine[] | undefined
    ) => {
      if (!Array.isArray(lines)) return
      for (const line of lines) {
        const text = (line?.text ?? '').trim()
        if (!text) continue
        const key = `${kind}:${channel}:${line.seat}:${line.at}:${text}`
        if (seen.has(key)) continue
        seen.add(key)
        if (first) continue
        const who = seats.find((s) => s.seat === line.seat) ?? seats[line.seat - 1]
        enqueue(text, who?.id ?? `${kind}-${line.seat}`)
      }
    }
    if (view.kind === 'werewolf') {
      collect(view.seats, 'line', view.lines)
      collect(view.seats, 'wolf', view.night?.wolf_lines)
    } else if (view.kind === 'swordholder') {
      collect(view.seats, 'line', view.lines)
      const decision = view.decision
      const text = decision?.text?.trim()
      if (decision && text) {
        const key = `swordholder:decision:${decision.seat}:${decision.at}:${text}`
        if (!seen.has(key)) {
          seen.add(key)
          if (!first) {
            const who =
              view.seats.find((s) => s.seat === decision.seat) ?? view.seats[decision.seat - 1]
            enqueue(text, who?.id ?? `swordholder-${decision.seat}`)
          }
        }
      }
    }
    initialized.add(kind)
    suppress = false
  }
  /** 回放跳到另一刻：停掉正在放的语音和排队的句子，把目标时刻已有的发言当作新起点 */
  const reset = () => {
    clearQueue()
    initialized.clear()
    seen.clear()
    suppress = true
  }
  const unlock = () => {
    unlocked = true
    void pump()
  }
  const onGesture = () => unlock()
  document.addEventListener('pointerdown', onGesture, { capture: true, once: true })
  document.addEventListener('keydown', onGesture, { capture: true, once: true })
  const onVisibility = () => {
    if (!document.hidden) void pump()
  }
  document.addEventListener('visibilitychange', onVisibility)
  const toggle = () => {
    enabled = !enabled
    saveSwitch(ENABLED_KEY, enabled)
    if (enabled) {
      unlocked = true
      void pump()
    } else {
      clearQueue()
    }
    updateButton()
  }
  if (button) {
    button.onclick = (event) => {
      event.stopPropagation()
      toggle()
    }
  }
  updateButton()

  return {
    enabled: () => enabled,
    /** 正在合成/播放或还有排队的发言；回放页据此暂停推进，等这句念完再继续 */
    active: () => !disposed && (busy || queue.length > 0),
    waitingUnlock: () => !unlocked,
    toggle,
    roster,
    reset,
    dispose() {
      disposed = true
      clearQueue()
      document.removeEventListener('pointerdown', onGesture, true)
      document.removeEventListener('keydown', onGesture, true)
      document.removeEventListener('visibilitychange', onVisibility)
      if (button) button.onclick = null
    },
  }
}
