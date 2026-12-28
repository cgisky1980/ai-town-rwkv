// 单独起一个 Ai00-X Engine 的 OpenAI 兼容服务，只用于开发调试；小镇里的 ai00-x 已由世界进程
// 按需启动应用自带的 ai00-engine（crates/host/src/ai00.rs），不再需要先跑这个脚本。
// 默认：本机 ai00-x-dev 编好的 ai00-engine.exe + %LOCALAPPDATA%\ai00_engine\models 里的 RWKV-7 1.5B Q4_K_M，
// 监听 127.0.0.1:8080。环境变量可换：AI00_ENGINE_EXE、AI00_ENGINE_MODEL、AI00_ENGINE_ALIAS、AI00_ENGINE_ADDR；
// AI00_ENGINE_CPU=1 不用 GPU（引擎在 CPU 上一次只答一个请求）。
// 用法：node scripts/ai00-engine.mjs [--addr 127.0.0.1:8080] [--model <模型.gguf>] [--alias <模型名>]
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../', import.meta.url))
const args = process.argv.slice(2)
const option = (name) => {
  const i = args.indexOf(name)
  return i >= 0 ? args[i + 1] : undefined
}
const suffix = process.platform === 'win32' ? '.exe' : ''
const localAppData = process.env.LOCALAPPDATA ?? path.join(os.homedir(), '.local', 'share')
const exe =
  [
    option('--exe') ?? process.env.AI00_ENGINE_EXE,
    path.join(
      root,
      '..',
      'ai00-x-dev',
      'engines',
      'ai00-engine',
      'target',
      'release',
      `ai00-engine${suffix}`
    ),
    path.join(root, 'target', 'ai00-engine', `ai00-engine${suffix}`),
  ]
    .filter(Boolean)
    .find((p) => fs.existsSync(p)) ?? `ai00-engine${suffix}`
const model = path.resolve(
  option('--model') ??
    process.env.AI00_ENGINE_MODEL ??
    path.join(localAppData, 'ai00_engine', 'models', 'shoumenchougou', 'rwkv7-g1n-1.5b-Q4_K_M.gguf')
)
const alias = option('--alias') ?? process.env.AI00_ENGINE_ALIAS ?? 'rwkv7-g1n-1.5b-Q4_K_M'
const addr = option('--addr') ?? process.env.AI00_ENGINE_ADDR ?? '127.0.0.1:8080'
if (!fs.existsSync(model)) {
  console.error(`[ai00-engine] 找不到模型文件：${model}`)
  console.error('用 --model 或 AI00_ENGINE_MODEL 指定一个 .gguf')
  process.exit(1)
}
const serve = [
  'serve',
  '--model',
  model,
  '--alias',
  alias,
  '--addr',
  addr,
  '--ctx',
  '32768',
  '--kv',
  'q8',
  '--think',
  'false',
  '--no-webui',
]
if (process.env.AI00_ENGINE_CPU !== '1') serve.push('--gpu', '--parallel', '4')
console.log(`[ai00-engine] ${exe} ${serve.join(' ')}`)
const child = spawn(exe, serve, { stdio: 'inherit' })
child.on('error', (error) => {
  console.error(
    error.code === 'ENOENT'
      ? `[ai00-engine] 找不到 ${exe}，用 AI00_ENGINE_EXE 指向 ai00-engine 可执行文件`
      : `[ai00-engine] 启动失败：${error.message}`
  )
  process.exit(1)
})
child.on('exit', (code) => process.exit(code ?? 0))
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => child.kill(signal))
