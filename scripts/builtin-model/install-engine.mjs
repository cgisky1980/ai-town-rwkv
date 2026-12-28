// 把 Ai00-X Engine 的 ai00-engine 放进内置模型的推理程序目录（默认 target/builtin-model），
// 管理服务看到它就提供「内置模型」。模型文件仍由游戏从发布处下载（crates/host/src/builtin_store.rs）。
// 用法：node scripts/builtin-model/install-engine.mjs [--exe <ai00-engine 可执行文件>] [--dir <目录>]
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = fileURLToPath(new URL('../../', import.meta.url))
const args = process.argv.slice(2)
const option = (name) => {
  const i = args.indexOf(name)
  return i >= 0 ? args[i + 1] : undefined
}
const suffix = process.platform === 'win32' ? '.exe' : ''
const SERVER = `ai00-engine${suffix}`
const exe =
  option('--exe') ??
  process.env.AI00_ENGINE_EXE ??
  path.join(root, '..', 'ai00-x-dev', 'engines', 'ai00-engine', 'target', 'release', SERVER)
if (!fs.existsSync(exe)) {
  console.error(`找不到 ai00-engine：${exe}`)
  console.error('用 --exe 或 AI00_ENGINE_EXE 指定，或先在 ai00-x-engine 里 cargo build --release')
  process.exit(1)
}
const out = path.resolve(option('--dir') ?? path.join(root, 'target', 'builtin-model'))
fs.mkdirSync(out, { recursive: true })
const dest = path.join(out, SERVER)
fs.copyFileSync(exe, dest)
if (process.platform !== 'win32') fs.chmodSync(dest, 0o755)
console.log(`推理程序已准备好：${dest}（${(fs.statSync(dest).size / 1e6).toFixed(0)} MB）`)
console.log('管理服务要重启才认得出：重新运行 pnpm dev 或 pnpm preview')
