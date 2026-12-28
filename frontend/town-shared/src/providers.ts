// 服务商预置目录：参照老项目 ModelProviderCatalog（内容权威 ~/dev/my_ai_town）。
// 全部走 OpenAI 兼容传输——base_url 不含 /chat/completions 后缀（host 拼接）。
// 模型清单 = 老目录预置 + 常用官方名；页面上模型可自由输入，清单只是候选。
// 玩家在「模型服务」里给一个服务填的模型名存在配置里（ProviderView.model），选这个服务时先填它。
import type { ActiveModelChoice, ProviderConfig, ProviderView } from './protocol'

export interface ProviderPreset {
  id: string
  name: string
  baseUrl: string
  needsKey: boolean
  models: string[]
  defaultModel: string
  /** 聚合平台要在快捷选择里同时列出的模型；普通服务只列当前或默认模型。 */
  quickModels?: string[]
}

/** 内置 Ai00-X 引擎：随应用带的 ai00-engine，按需启动；模型从模型目录里选 */
export const AI00 = 'ai00-x'

export const PRESETS: ProviderPreset[] = [
  {
    id: 'deepseek',
    name: 'DeepSeek',
    baseUrl: 'https://api.deepseek.com',
    needsKey: true,
    models: ['deepseek-chat', 'deepseek-reasoner', 'deepseek-v4-flash', 'deepseek-v4-pro'],
    defaultModel: 'deepseek-chat',
  },
  {
    id: 'kimi',
    name: 'Kimi',
    baseUrl: 'https://api.moonshot.cn/v1',
    needsKey: true,
    models: ['kimi-k3', 'kimi-k2.7-code-highspeed', 'kimi-k2.6', 'kimi-k2.5'],
    defaultModel: 'kimi-k3',
  },
  {
    id: 'zhipu-glm',
    name: '智谱 GLM',
    baseUrl: 'https://open.bigmodel.cn/api/paas/v4',
    needsKey: true,
    models: ['glm-5.2', 'glm-5.1', 'glm-5', 'glm-4.7', 'glm-5v-turbo'],
    defaultModel: 'glm-5.2',
  },
  {
    id: 'minimax',
    name: 'MiniMax',
    baseUrl: 'https://api.minimaxi.com/v1',
    needsKey: true,
    models: [
      'MiniMax-M3',
      'MiniMax-M2.7',
      'MiniMax-M2.7-highspeed',
      'MiniMax-M2.5',
      'MiniMax-M2.5-highspeed',
      'MiniMax-M2.1',
      'MiniMax-M2.1-highspeed',
      'MiniMax-M2',
    ],
    defaultModel: 'MiniMax-M2.7',
  },
  {
    id: 'volcengine-ark',
    name: '火山方舟',
    baseUrl: 'https://ark.cn-beijing.volces.com/api/v3',
    needsKey: true,
    models: ['doubao-seed-2-1-turbo-260628', 'glm-5-3-flash-260828'],
    defaultModel: 'doubao-seed-2-1-turbo-260628',
    quickModels: ['doubao-seed-2-1-turbo-260628', 'glm-5-3-flash-260828'],
  },
  {
    id: 'alibaba-bailian',
    name: '阿里百炼',
    baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    needsKey: true,
    models: [
      'qwen3.7-plus',
      'qwen3.7-max',
      'qwen3.6-plus',
      'qwen3.6-flash',
      'qwen3.6-max-preview',
      'qwen3.5-plus',
      'qwen3.5-flash',
    ],
    defaultModel: 'qwen3.7-plus',
  },
  {
    id: 'xiaomi-mimo',
    name: '小米 MiMo',
    baseUrl: 'https://api.xiaomimimo.com/v1',
    needsKey: true,
    models: ['mimo-v2.6-pro', 'mimo-v2.6-pro-ultraspeed', 'mimo-v2.6-flash'],
    defaultModel: 'mimo-v2.6-pro',
  },
  {
    id: '302-ai',
    name: '302.AI',
    baseUrl: 'https://api.302.ai/v1',
    needsKey: true,
    models: [],
    defaultModel: '',
  },
  {
    // 老项目走 Ollama 原生 API；本项目统一 OpenAI 兼容端点
    id: 'ollama',
    name: 'Ollama（本地）',
    baseUrl: 'http://127.0.0.1:11434/v1',
    needsKey: false,
    models: [],
    defaultModel: '',
  },
  {
    id: 'ollama-cloud',
    name: 'Ollama Cloud',
    baseUrl: 'https://ollama.com/v1',
    needsKey: true,
    models: [],
    defaultModel: '',
  },
  {
    id: 'lm-studio',
    name: 'LM Studio（本地）',
    baseUrl: 'http://127.0.0.1:1234/v1',
    needsKey: false,
    models: [],
    defaultModel: '',
  },
  {
    // 内置 Ai00-X 引擎：应用自带 ai00-engine，世界进程按需启动，不用外部 8080 服务；
    // 服务端会按模型目录给出实际可选的模型清单（ProviderView.models），这里是没有清单时的兜底
    id: AI00,
    name: '内置 Ai00-X 引擎',
    baseUrl: '',
    needsKey: false,
    models: [
      'rwkv7-g1n-1.5b-Q4_K_M',
      'rwkv7-g1n-7.2b-Q4_K_M',
      'rwkv7-g1n-2.9b-Q4_K_M',
      'rwkv7-g1d-0.4b-Q4_K_M',
      'rwkv7-g1d-0.1b-Q4_K_M',
      'rwkv7-g1n-7.2b-Q8_0',
      'rwkv7-g1n-2.9b-Q8_0',
      'rwkv7-g1n-1.5b-Q8_0',
      'rwkv7-g1d-0.4b-Q8_0',
      'rwkv7-g1d-0.1b-Q8_0',
      'rwkv7-g1n-13.3b-Q4_K_M',
      'rwkv7-g1n-13.3b-Q8_0',
    ],
    defaultModel: 'rwkv7-g1n-1.5b-Q4_K_M',
  },
  {
    id: 'custom',
    name: '自定义（OpenAI 兼容）',
    baseUrl: '',
    needsKey: true,
    models: [],
    defaultModel: '',
  },
  {
    // 随游戏带的小模型，世界进程在本机跑；应用带着它时服务端才把它列进配置
    id: 'builtin',
    name: '内置模型',
    baseUrl: '',
    needsKey: false,
    models: ['小镇村民'],
    defaultModel: '小镇村民',
  },
  {
    // JEV 决策头（RWKV 0.1B）+ RWKV 1.5B 写文字：本机运行，只给村民过日子用；配好模型目录和决策头时服务端才列进配置
    id: 'jev',
    name: 'JEV 决策 + RWKV 1.5B（本地）',
    baseUrl: '',
    needsKey: false,
    models: ['小镇决策'],
    defaultModel: '小镇决策',
  },
]

/** 首页和请村民时共用候选：保留玩家手填的当前模型；服务在「模型服务」里记着模型名的，没有当前模型时列它。
 *  自定义、本机服务没有预置的缺省模型，记着的模型名是它们出现在候选里的唯一来由。 */
export function quickModelNames(provider: string, current?: string, saved?: string): string[] {
  const preset = PRESETS.find((p) => p.id === provider)
  const rest = preset?.quickModels
    ? [saved, ...preset.quickModels]
    : [current ?? (saved || preset?.defaultModel)]
  return [...new Set([current, ...rest])].filter((model): model is string => !!model)
}

/** 选了这个服务时模型名先填什么：「模型服务」里给它填过的；没填过时默认模型用着这个服务就用它的，
 *  再不然用预置的缺省；都没有为空串 */
export function providerModel(
  id: string,
  conf?: Pick<ProviderView, 'model' | 'models'>,
  active?: ActiveModelChoice | null
): string {
  if (conf?.model) return conf.model
  if (active?.provider === id) return active.model
  const preset = PRESETS.find((p) => p.id === id)
  if (!preset) return ''
  if (conf?.models?.length)
    return conf.models.includes(preset.defaultModel) ? preset.defaultModel : conf.models[0]
  return preset.defaultModel || ''
}

/** 模型选择框里一个服务列出的候选：服务端给了动态清单（内置 Ai00-X 引擎的 RWKV 模型）就全列出来，
 *  当前模型排最前；其余服务沿用 quickModelNames（当前或默认/快捷模型） */
export function choiceModels(
  provider: Pick<ProviderView, 'id' | 'model' | 'models'>,
  current?: string
): string[] {
  if (provider.models?.length)
    return [...new Set([current, ...provider.models].filter((m): m is string => !!m))]
  return quickModelNames(provider.id, current, provider.model)
}

/** 模型名输入框的候选：这个服务记着的排最前；本机服务有动态清单时用清单，否则列预置的 */
export function modelCandidates(
  id: string,
  conf?: Pick<ProviderView, 'model' | 'models'>
): string[] {
  const preset = PRESETS.find((p) => p.id === id)
  const listed = conf?.models?.length ? conf.models : (preset?.models ?? [])
  return [...new Set([conf?.model, ...listed])].filter((model): model is string => !!model)
}

/** 服务端按整表保存：没改的服务原样写回去的那一行。记着的模型名要一起带上，不带就清掉了 */
export function providerRow(p: ProviderView): ProviderConfig {
  return { id: p.id, name: p.name, base_url: p.base_url, ...(p.model ? { model: p.model } : {}) }
}

/** 内置模型：不用地址和密钥，只给村民过日子用，不写人设、不建镇 */
export const BUILTIN = 'builtin'

/** JEV 混合模型：本地决策头 + RWKV 1.5B，同样只给村民过日子用，不进「模型服务」表 */
export const JEV = 'jev'

/** 本机或局域网地址上的服务（Ollama、LM Studio 这类）不用密钥；和服务端的判断一致 */
export function localEndpoint(url: string): boolean {
  let host = ''
  try {
    host = new URL(url).hostname.replace(/^\[|\]$/g, '').toLowerCase()
  } catch {
    return false
  }
  return (
    host === 'localhost' ||
    host.endsWith('.localhost') ||
    host.endsWith('.local') ||
    host === '::1' ||
    /^(127\.|10\.|192\.168\.|169\.254\.|0\.0\.0\.0$)/.test(host) ||
    /^172\.(1[6-9]|2\d|3[01])\./.test(host)
  )
}

/** 要不要填密钥：预置里不用的不要，地址填在本机或局域网的（比如自定义地址接本机模型）也不要 */
export function needsKey(preset: ProviderPreset | undefined, baseUrl = ''): boolean {
  return !!preset?.needsKey && !localEndpoint(baseUrl)
}
