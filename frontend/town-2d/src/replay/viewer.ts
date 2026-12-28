// 回放页的控制条：播放/暂停、拖动进度、倍速、切换录像卷、返回。
// 时间由导演的 step 推进，画面和游戏里收到广播时一样；镜头交给地图自己的拖动、缩放和跟随。
import { button, el } from 'town-shared/dom'
import { displayClock } from 'town-shared/format'
import type { ReelView } from 'town-shared/protocol'
import type { Director } from './director'
import './replay.css'

const SPEEDS = [1, 2, 4, 8]
const pad = (n: number) => String(n).padStart(2, '0')

export interface ViewerOptions {
  townId: string
  reels: ReelView[]
  reel: string
  director: Director
  /** 语音控制器：跳到另一刻清掉队列；有发言在念时暂停推进，让文字和语音对上 */
  speech?: {
    enabled: () => boolean
    toggle: () => void
    reset: () => void
    active: () => boolean
    waitingUnlock: () => boolean
  }
  /** 装在虚拟时钟之前的浏览器 requestAnimationFrame / performance.now */
  raf: (callback: FrameRequestCallback) => number
  now: () => number
}

export function createReplayViewer(options: ViewerOptions) {
  const { townId, reels, reel, director, speech, raf, now } = options
  const backUrl = new URL('./', location.href)
  backUrl.searchParams.set('map', townId)
  const reelUrl = (id: string) => {
    const url = new URL(location.href)
    url.searchParams.set('map', townId)
    url.searchParams.set('replay', '1')
    url.searchParams.set('reel', id)
    url.searchParams.delete('shoot')
    return url.href
  }

  const [minT, maxT] = director.span()
  const span = Math.max(1, maxT - minT)
  const bar = el('div', '', 'replay-bar')
  bar.setAttribute('role', 'group')
  bar.setAttribute('aria-label', '录像回放控制')
  const back = button('← 返回', () => location.assign(backUrl.href), 'replay-back')
  back.title = '回到选择小镇'
  const play = button('暂停', () => toggle(), 'replay-play')
  play.setAttribute('aria-label', '暂停')
  const clock = el('b', '—', 'replay-clock')
  const elapsed = el('small', '00:00 / 00:00', 'replay-elapsed')
  const meta = el('span', '', 'replay-meta')
  meta.append(clock, elapsed)
  const seek = el('input', '', 'replay-seek')
  seek.type = 'range'
  seek.min = String(minT)
  seek.max = String(maxT)
  seek.step = '100'
  seek.value = String(director.time())
  seek.setAttribute('aria-label', '回放进度')
  const speed = el('select', '', 'replay-speed')
  speed.setAttribute('aria-label', '播放速度')
  for (const value of SPEEDS) speed.append(new Option(`${value}×`, String(value)))
  const voice = button(
    '语音：开',
    () => {
      speech?.toggle()
      if (!speech?.enabled()) setSpeechDone(false)
      syncVoice()
    },
    'replay-voice'
  )
  voice.title = '玩法发言的语音朗读（点击开关）'
  const status = el('span', '', 'replay-status')
  status.hidden = true
  const reelsSelect = el('select', '', 'replay-reel')
  reelsSelect.setAttribute('aria-label', '切换录像')
  for (const item of reels) {
    const date = new Date(item.started_at)
    const when = `${date.getMonth() + 1}/${date.getDate()} ${pad(date.getHours())}:${pad(date.getMinutes())}`
    const from = displayClock(item.from_clock)
    const to = displayClock(item.to_clock)
    const range = !item.ended_at
      ? from
        ? `${from} → 录像中`
        : '录像中'
      : from || to
        ? `${from || '—'} → ${to || '—'}`
        : '空录像'
    const option = new Option(`${when} · ${range}`, item.id)
    option.selected = item.id === reel
    reelsSelect.append(option)
  }
  reelsSelect.onchange = () => location.assign(reelUrl(reelsSelect.value))
  bar.append(back, play, meta, seek, speed, voice, reelsSelect, status)
  document.body.append(bar)

  // 菜单里的「选择小镇」在回放页也回选镇页（重演模式不装原来的离开逻辑）
  const menuBack = document.getElementById('back-to-maps')
  if (menuBack) menuBack.onclick = () => location.assign(backUrl.href)

  let playing = true
  let speedValue = 1
  let last = now()
  let scrubbing = false
  let resumeAfterScrub = false
  let dirty = false
  let timer = 0
  let heldBySpeech = false

  const syncVoice = () => {
    const on = speech?.enabled() ?? false
    voice.textContent = on ? '语音：开' : '语音：关'
    voice.setAttribute('aria-pressed', String(on))
  }
  /** 语音念完这一句后把发言卡收起，等下一句开口再显示；关掉语音时保持原来的常驻显示 */
  const setSpeechDone = (done: boolean) => {
    document.body.classList.toggle('replay-speech-done', done)
  }
  const setStatus = (text: string | null) => {
    status.hidden = !text
    status.textContent = text ?? ''
  }

  const format = (ms: number) => {
    const total = Math.max(0, Math.floor(ms / 1000))
    const hours = Math.floor(total / 3600)
    const minutes = Math.floor((total % 3600) / 60)
    const seconds = total % 60
    return hours > 0
      ? `${hours}:${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`
      : `${String(minutes).padStart(2, '0')}:${String(seconds).padStart(2, '0')}`
  }

  function syncPlay() {
    play.textContent = playing ? '暂停' : '播放'
    play.setAttribute('aria-label', playing ? '暂停' : '播放')
  }

  function render() {
    const t = director.time()
    if (!scrubbing) seek.value = String(Math.round(t))
    const clockText = director.clock()
    clock.textContent = displayClock(clockText) || '—'
    const at = Math.max(0, t - minT)
    elapsed.textContent = `${format(at)} / ${format(span)}`
    seek.setAttribute('aria-valuetext', `${clock.textContent} ${format(at)}`)
  }

  function toggle() {
    // 拖到一半直接点播放/暂停时，先把拖动状态收掉，进度条才会继续跟着走
    scrubbing = false
    resumeAfterScrub = false
    if (playing) {
      playing = false
    } else {
      if (director.time() >= maxT - 1) {
        speech?.reset()
        setSpeechDone(false)
        director.seek(minT)
        director.step(0)
      }
      last = now()
      playing = true
    }
    syncPlay()
  }

  seek.addEventListener('pointerdown', (event) => {
    scrubbing = true
    resumeAfterScrub = playing
    playing = false
    syncPlay()
    try {
      seek.setPointerCapture(event.pointerId)
    } catch {
      // 没有捕获也能靠 window 的 pointerup 收尾
    }
  })
  seek.addEventListener('input', () => {
    const t = Number(seek.value)
    if (!Number.isFinite(t)) return
    speech?.reset()
    setSpeechDone(false)
    director.seek(Math.min(maxT, Math.max(minT, t)))
    director.step(0)
    render()
  })
  const endScrub = () => {
    if (!scrubbing) return
    scrubbing = false
    if (resumeAfterScrub) {
      last = now()
      playing = true
      syncPlay()
    }
    resumeAfterScrub = false
  }
  // 在进度条外松手、拖出窗口或按着的时候切走，都要结束拖动；不然进度条会停在拖动状态不更新
  window.addEventListener('pointerup', endScrub, true)
  window.addEventListener('pointercancel', endScrub, true)
  window.addEventListener('blur', endScrub)
  window.addEventListener(
    'pointermove',
    (event) => {
      if (scrubbing && event.buttons === 0) endScrub()
    },
    { passive: true }
  )
  seek.addEventListener('change', endScrub)
  seek.addEventListener('lostpointercapture', endScrub)
  speed.onchange = () => {
    speedValue = Number(speed.value) || 1
  }

  // 暂停时在地图上拖动、缩放或按键才补画一帧，不空转
  const markDirty = () => {
    if (!playing) dirty = true
  }
  const mapEl = document.getElementById('map')
  for (const type of ['pointerdown', 'pointermove', 'wheel', 'touchmove'] as const)
    mapEl?.addEventListener(type, markDirty, { passive: true })
  window.addEventListener('keydown', markDirty, { passive: true })

  const tick = (stamp: number) => {
    timer = raf(tick)
    const dt = Math.min(100, Math.max(0, stamp - last))
    last = stamp
    if (playing) {
      // 有玩法发言在合成或朗读时先停住录像：面板上停在这一句，等语音念完再继续
      if (speech?.active()) {
        if (!heldBySpeech) {
          heldBySpeech = true
          setSpeechDone(false)
          setStatus(speech.waitingUnlock() ? '点击画面开启语音' : '朗读中…')
        }
        if (dirty) {
          director.step(0)
          dirty = false
          render()
        }
        return
      }
      if (heldBySpeech) {
        heldBySpeech = false
        setStatus(null)
        if (speech?.enabled()) setSpeechDone(true)
      }
      const before = director.time()
      const target = Math.min(maxT, before + dt * speedValue)
      if (target > before) director.step(target - before)
      if (target >= maxT) {
        playing = false
        syncPlay()
      }
      dirty = false
      render()
      syncVoice()
    } else {
      if (heldBySpeech) {
        heldBySpeech = false
        setStatus(null)
      }
      if (dirty) {
        director.step(0)
        dirty = false
        render()
      }
    }
  }

  if (director.time() < minT) {
    speech?.reset()
    setSpeechDone(false)
    director.seek(minT)
    director.step(0)
  }
  syncPlay()
  syncVoice()
  render()
  timer = raf(tick)
  return {
    dispose() {
      if (timer) cancelAnimationFrame(timer)
    },
  }
}
