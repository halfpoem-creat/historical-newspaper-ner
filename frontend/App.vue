<script setup>
import { ref, computed, onMounted, nextTick, watch, defineComponent, h, onBeforeUnmount } from 'vue'
import {
  Newspaper,
  ScanText,
  FlaskConical,
  ChartNoAxesCombined,
  Layers,
  BookOpen,
  FileUp,
  Download,
  FileText,
  ChevronRight,
  ChevronLeft,
  MapPin,
  Building2,
  Signpost,
  BookMarked,
  Search,
  Trash2,
  HelpCircle,
  Cpu,
  Code2,
  ArrowRight,
  LoaderCircle,
  PenLine,
  X,
  Database,
  ChevronDown,
} from 'lucide-vue-next'
import * as ec from 'echarts'

const pages = ['实体识别', 'OCR 干扰实验', '性能分析', '错例复查', '数据与模型']
const summary = [
  '从英文报刊中提取地名、街道和建筑物',
  '对比字符替换前后的识别结果',
  '112 篇测试文章 · 实体级严格匹配',
  '313 条漏识别　/　281 条多余识别',
  '语料划分、训练配置与核心代码',
]
const icons = [ScanText, FlaskConical, ChartNoAxesCombined, Layers, BookOpen],
  kinds = ['LOC', 'STREET', 'BUILDING'],
  names = { LOC: '地名', STREET: '街道', BUILDING: '建筑物' },
  kis = [MapPin, Signpost, Building2]
const db = ref(),
  page = ref(0),
  busy = ref(false),
  error = ref(''),
  msg = ref(''),
  modal = ref(''),
  query = ref(''),
  selected = ref(null),
  doc = ref(),
  txt = ref(''),
  result = ref(),
  changed = ref(),
  edit = ref(false),
  filter = ref(''),
  noise = ref(0),
  upload = ref(),
  exporting = ref(false),
  code = ref(0),
  idx = ref(1),
  ek = ref(''),
  et = ref(''),
  q = ref(''),
  detail = ref(null),
  context = ref(),
  userfile = ref(''),
  chartMode = ref('全部')
import {
  Sun,
  Moon,
  Link2,
  Unlink,
  LocateFixed,
  Maximize2,
  Minimize2,
} from 'lucide-vue-next'
import { createMountainModel, renderMountainCropSvg } from './terrain-engine.js'
// 等高线只作背景，文章和识别结果来自本地服务。
const terrain = renderMountainCropSvg(createMountainModel(2026), {
  width: 920,
  height: 260,
  cropX: 3.1,
  cropY: 2.2,
  zoom: 2.35,
  levels: 11,
  minorOpacity: 0.095,
  majorOpacity: 0.14,
})
const english = [
  'Entity recognition',
  'OCR perturbation',
  'Model evaluation',
  'Error analysis',
  'Data & model',
]
const compact = ['识别', '对照', '性能', '错例', '模型']
const dark = ref(localStorage.getItem('ner-color') === 'dark'),
  paired = ref(true),
  expanded = ref(false)
const reduce = matchMedia('(prefers-reduced-motion: reduce)')
const motion = () => (reduce.matches ? 'instant' : 'smooth')
const displayNoise = ref(0),
  sampleIdx = ref(1),
  lookup = ref(''),
  activePair = ref(null)
const displayErrors = computed(() =>
  db.value.examples.filter((r) =>
    [r.article, r.original_ocr, r.perturbed_ocr]
      .join(' ')
      .toLowerCase()
      .includes(lookup.value.trim().toLowerCase()),
  ),
)
watch(lookup, () => (sampleIdx.value = 1))
watch(
  dark,
  (v) => {
    document.documentElement.classList.toggle('dark', v)
    localStorage.setItem('ner-color', v ? 'dark' : 'light')
  },
  { immediate: true },
)
// 两栏换行可能不同，按滚动进度定位，并且只响应当前栏以免互相触发。
function syncPanes(e) {
  if (!paired.value || e.target !== activePair.value) return
  const a = e.target,
    b = [...document.querySelectorAll('.pair .scroll')].find((x) => x !== a)
  if (b)
    b.scrollTop =
      ((b.scrollHeight - b.clientHeight) * a.scrollTop) / Math.max(1, a.scrollHeight - a.clientHeight)
}
function keys(e) {
  if (e.key === 'Escape') {
    if (modal.value) modal.value = ''
    else if (exporting.value) exporting.value = false
    else expanded.value = false
  }
  if ((e.ctrlKey || e.metaKey) && db.value && !modal.value && !busy.value) {
    if (e.key.toLowerCase() === 'k') {
      e.preventDefault()
      modal.value = 'library'
    }
    if (e.key === 'Enter' && page.value === 0) {
      e.preventDefault()
      run()
    }
  }
}
watch(modal, async (m) => {
  document.body.style.overflow = m ? 'hidden' : ''
  if (m === 'library') {
    await nextTick()
    document.querySelector('.dialog input')?.focus()
  }
})
onMounted(() => window.addEventListener('keydown', keys))
onBeforeUnmount(() => window.removeEventListener('keydown', keys))
// 页签与各页标题按同一顺序排列。
const frameTitle = computed(() => (page.value === 0 ? '实体识别' : pages[page.value]))
const codeHighlight = [
  [20, 22, 23],
  [25, 30, 32, 34, 35, 36],
  [28, 31, 32],
  [65, 68, 70, 73],
]
const TintNumber = defineComponent({
  props: ['num', 'percent'],
  setup(p) {
    const visible = ref(p.num)
    let frame
    watch(
      () => p.num,
      (v) => {
        cancelAnimationFrame(frame)
        if (reduce.matches) {
          visible.value = v
          return
        }
        const from = visible.value,
          t = performance.now()
        function step(now) {
          const q = Math.min(1, Math.max(0, (now - t) / 380))
          visible.value = from + (v - from) * (1 - Math.pow(1 - q, 4))
          if (q < 1) frame = requestAnimationFrame(step)
        }
        frame = requestAnimationFrame(step)
      },
    )
    onBeforeUnmount(() => cancelAnimationFrame(frame))
    return () =>
      h('strong', p.percent ? pct(visible.value) : String(Math.round(visible.value)).padStart(2, '0'))
  },
})
let timer
function toast(s) {
  msg.value = s
  clearTimeout(timer)
  timer = setTimeout(() => (msg.value = ''), 2700)
}
async function api(path, payload) {
  const res = await fetch(
    '/api/' + path,
    payload
      ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }
      : {},
  )
  if (!res.ok) throw Error('服务响应异常，请检查本地程序是否在运行。')
  return res.json()
}
const count = (t) => result.value?.items.filter((e) => !t || e.type === t).length || 0
const showItems = computed(
  () =>
    result.value?.items
      .map((e, i) => ({ ...e, i }))
      .filter((e) => !filter.value || e.type === filter.value) || [],
)
const library = computed(() =>
  db.value.docs.filter((d) =>
    (d.id + d.paper + d.date + ' ' + d.text).toLowerCase().includes(query.value.trim().toLowerCase()),
  ),
)
const length = computed(() => Array.from(txt.value).length)
const src = computed(() => (doc.value ? doc.value.id : userfile.value || '自定义文本'))
function jump(n) {
  if (busy.value) return
  modal.value = ''
  exporting.value = false
  page.value = n
  expanded.value = false
  window.scrollTo(0, 0)
  if (n === 1 && result.value && !changed.value) runNoise()
}
function clearFocus() {
  filter.value = ''
  selected.value = null
}
function alter() {
  if (txt.value !== result.value?.text) {
    doc.value = null
    result.value = null
    changed.value = null
    clearFocus()
  }
}
function reset() {
  txt.value = ''
  userfile.value = ''
  alter()
  edit.value = true
}
function choose(d) {
  expanded.value = false
  doc.value = d
  txt.value = d.text
  userfile.value = ''
  modal.value = ''
  query.value = ''
  edit.value = false
  if (page.value !== 1) jump(0)
  run()
}
async function run() {
  if (!txt.value.trim() || length.value > 40000) return toast('请输入 1 至 40,000 个字符')
  busy.value = true
  clearFocus()
  changed.value = null
  result.value = null
  try {
    result.value = await api('recognize', { text: txt.value })
    edit.value = false
    if (page.value === 1) await compare()
  } catch (e) {
    edit.value = true
    toast(e.message)
  } finally {
    busy.value = false
  }
}
// 服务端使用相同的混淆表，替换的字符位置用于绘制下划线。
async function compare() {
  const d = await api('recognize', { text: txt.value, noise: noise.value })
  changed.value = d
  displayNoise.value = noise.value
  await nextTick()
  const pane = document.querySelector('.pair .scroll')
  if (pane) {
    activePair.value = pane
    syncPanes({ target: pane })
  }
}
async function runNoise(n = noise.value) {
  noise.value = n
  busy.value = true
  try {
    await compare()
  } catch (e) {
    noise.value = displayNoise.value
    toast(e.message)
  } finally {
    busy.value = false
  }
}
async function openfile(e) {
  const f = e.target.files[0]
  e.target.value = ''
  if (!f) return
  try {
    if (f.size > 160004) throw Error()
    const t = new TextDecoder('utf-8', { fatal: true }).decode(await f.arrayBuffer())
    if (!t.trim() || Array.from(t).length > 40000) throw Error()
    txt.value = t
    userfile.value = f.name
    doc.value = null
    alter()
    edit.value = true
    toast('已导入，请点击开始识别')
  } catch {
    toast('请使用非空 UTF-8 TXT 文件，最多 40,000 字符')
  }
}
function save(ext) {
  const rows = result.value.items
  let body = JSON.stringify(rows, null, 2)
  if (ext === 'csv')
    body =
      '\ufefftext,type,start,end\r\n' +
      rows
        .map((e) =>
          [
            '"' + (/^[=+@-]/.test(e.text) ? "'" : '') + e.text.replaceAll('"', '""') + '"',
            e.type,
            e.start,
            e.end,
          ].join(','),
        )
        .join('\r\n')
  const a = document.createElement('a')
  a.href = URL.createObjectURL(new Blob([body], { type: 'text/plain;charset=utf-8' }))
  a.download = 'NER_' + src.value + '.' + ext
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 5000)
  exporting.value = false
}
// 原文和清单共享未过滤的实体序号，过滤后仍能双向定位。
function focusEntity(i, inText) {
  selected.value = i
  if (inText) filter.value = ''
  nextTick(() =>
    document
      .getElementById((inText ? 'row' : 'entity') + i)
      ?.scrollIntoView({ block: 'center', behavior: motion() }),
  )
}
// 后端的字符下标按 Unicode 码点计数，Array.from 避免代理对导致后续标注错位。
const Marked = defineComponent({
  props: ['data', 'main'],
  setup(props) {
    return () => {
      const d = props.data,
        letters = Array.from(d.text),
        ed = new Set(d.edits),
        parts = []
      let a = 0
      function span(s, e) {
        if (!ed.size) return letters.slice(s, e).join('')
        return letters.slice(s, e).map((ch, j) => (ed.has(j + s) ? h('u', ch) : ch))
      }
      d.items.forEach((ent, i) => {
        parts.push(
          span(a, ent.start),
          h(
            'mark',
            {
              id: props.main ? 'entity' + i : undefined,
              class: [ent.type, props.main && selected.value === i ? 'focus' : ''],
              title: names[ent.type] + ' · ' + ent.start + ' – ' + ent.end,
              tabindex: props.main ? '0' : undefined,
              onKeydown: (e) => {
                if (props.main && e.key === 'Enter') focusEntity(i, true)
              },
              onClick: () => props.main && focusEntity(i, true),
            },
            span(ent.start, ent.end),
          ),
        )
        a = ent.end
      })
      parts.push(span(a))
      return h('div', { class: 'prose' }, parts)
    }
  },
})
const errors = computed(() =>
  db.value.errors.filter(
    (e) =>
      (!ek.value || e.type === ek.value) &&
      (!et.value || e.error === et.value) &&
      [e.article, e.context, e.span].join(' ').toLowerCase().includes(q.value.trim().toLowerCase()),
  ),
)
watch([ek, et, q], () => (idx.value = 1))
async function showcase(e) {
  context.value = null
  detail.value = e
  modal.value = 'detail'
  try {
    const c = await api('context/' + e.article)
    if (detail.value === e) context.value = c
  } catch (x) {
    toast(x.message)
  }
}
const pct = (v) => (v * 100).toFixed(2) + '%'
const mean = (arr) => arr.reduce((a, b) => a + Number(b), 0) / arr.length
const modes = ['dictionary', 'frozen', 'finetuned'],
  methods = ['词典匹配', '冻结编码器', '完整微调'],
  colors = computed(() =>
    dark.value ? ['#94969b', '#50c6ce', '#ffef17'] : ['#92959b', '#007f83', '#272727'],
  )
// 均值取同一方法、干扰比例和类别下的种子结果，词典本身不区分种子。
function metric(m, n = 0, k = 'micro', s = chartMode.value, key = 'f1') {
  return mean(
    db.value.metrics
      .filter(
        (r) =>
          r.mode === m &&
          +r.additional_noise === n &&
          r.entity_type === k &&
          (m === 'dictionary' || s === '全部' || r.seed == s),
      )
      .map((r) => +r[key]),
  )
}
const Chart = defineComponent({
  props: ['type'],
  setup(p) {
    let el = ref(),
      c,
      ro
    function draw() {
      let type = p.type,
        train = type === 2,
        bar = type === 0
      const ms = train ? modes.slice(1) : modes
      let vals = bar
        ? ['精确率', '召回率', 'F1']
        : train
          ? Array.from({ length: 8 }, (_, i) => i + 1)
          : ['0%', '5%', '10%', '20%']
      const data = ms.map((m) => ({
        type: bar ? 'bar' : 'line',
        name: methods[modes.indexOf(m)],
        color: colors.value[modes.indexOf(m)],
        barMaxWidth: 33,
        symbol: 'circle',
        symbolSize: 8,
        lineStyle: { width: 3 },
        itemStyle: { borderRadius: [1, 1, 0, 0] },
        data: vals.map((_, i) => {
          let v = bar
            ? metric(m, 0, 'micro', chartMode.value, ['precision', 'recall', 'f1'][i])
            : train
              ? mean(
                  db.value.history
                    .filter(
                      (r) => r.mode === m && (chartMode.value === '全部' || r.seed == chartMode.value),
                    )
                    .map((r) => r.epochs[i].dev.micro.f1),
                )
              : metric(m, [0, 0.05, 0.1, 0.2][i])
          return +(v * 100).toFixed(2)
        }),
      }))
      const ink = dark.value ? '#d7d7d7' : '#535353',
        line = dark.value ? '#444' : '#ddd'
      c.setOption(
        {
          textStyle: { fontFamily: 'Saira, Microsoft YaHei UI' },
          animation: !reduce.matches,
          animationDuration: 450,
          animationEasing: 'quarticOut',
          tooltip: { trigger: 'axis', valueFormatter: (v) => v + '%' },
          legend: { top: 5, itemWidth: 13, itemHeight: 9, icon: 'roundRect', textStyle: { color: ink } },
          grid: { left: 47, top: 54, bottom: 34, right: 25 },
          xAxis: {
            type: 'category',
            data: vals,
            boundaryGap: bar,
            axisLabel: { color: ink },
            axisLine: { lineStyle: { color: line } },
            axisTick: { show: false },
          },
          yAxis: {
            type: 'value',
            min: 0,
            max: 100,
            interval: 25,
            axisLabel: { formatter: '{value}%', color: ink },
            splitLine: { lineStyle: { type: 'dashed', color: line } },
          },
          series: data,
        },
        true,
      )
    }
    onMounted(() => {
      c = ec.init(el.value)
      draw()
      ro = new ResizeObserver(() => c.resize())
      ro.observe(el.value)
    })
    watch([dark, chartMode], draw)
    onBeforeUnmount(() => {
      ro?.disconnect()
      c?.dispose()
    })
    return () => h('div', { class: 'chart', ref: el })
  },
})
onMounted(async () => {
  try {
    db.value = await api('overview')
    choose(db.value.docs[0])
  } catch (e) {
    error.value = e.message
  }
})
</script>
<template>
  <div class="shell" @click="exporting = false" :class="{ expanded: expanded && page === 0 }">
    <header>
      <div class="identity">
        <svg class="sign" viewBox="0 0 44 44" aria-hidden="true">
          <path
            fill="currentColor"
            fill-rule="evenodd"
            d="M0 4H33L26 12H8V36L0 43ZM12 16H44L37 24H20V35L12 43ZM24 28H44L31 42H24Z"
          />
        </svg>
        <div>报刊地名识别<small>NEWSPAPER NER</small></div>
      </div>
      <aside :style="{ '--tab': page }">
        <div class="indicator"></div>
        <button
          v-for="(p, i) in pages"
          :class="{ active: i === page }"
          @click="jump(i)"
          :aria-current="page === i ? 'page' : undefined"
          :key="i"
        >
          <component :is="icons[i]" /><span>{{ p }}</span
          ><span class="mini">{{ compact[i] }}</span>
        </button>
      </aside>
      <div class="options">
        <button
          class="round"
          @click="dark = !dark"
          :aria-label="dark ? '切换浅色' : '切换深色'"
          :title="dark ? '切换浅色' : '切换深色'"
        >
          <Sun v-if="dark" /><Moon v-else /></button
        ><button class="round" @click="modal = 'help'" title="使用说明" aria-label="使用说明">
          <HelpCircle />
        </button>
      </div>
    </header>
    <main v-if="db">
      <div class="terrain" v-html="terrain" aria-hidden="true"></div>
      <section :key="page">
        <div class="title">
          <div class="name">
            <div class="eyebrow"><span class="reg"></span>0{{ page + 1 }}　//　{{ english[page] }}</div>
            <div class="titleline">
              <h1>{{ frameTitle }}</h1>
              <p>{{ summary[page] }}</p>
            </div>
          </div>
          <div class="actions" v-if="page === 0">
            <input hidden type="file" ref="upload" accept=".txt,text/plain" @change="openfile" />
            <button @click="upload.click()" :disabled="busy"><FileUp />导入 TXT</button>
            <div class="relative">
              <button @click.stop="exporting = !exporting" :disabled="!result || busy">
                <Download />导出结果<ChevronDown />
              </button>
              <div class="menu" v-if="exporting">
                <button @click="save('csv')">CSV 表格</button
                ><button @click="save('json')">JSON 文件</button>
              </div>
            </div>
          </div>
          <div class="actions" v-if="page === 1">
            <button @click="modal = 'library'" :disabled="busy"><BookMarked />更换样本</button>
          </div>
          <select v-if="page === 2" v-model="chartMode">
            <option value="全部">三个种子均值</option>
            <option v-for="s in [42, 43, 44]" :value="s">Seed {{ s }}</option>
          </select>
        </div>
        <template v-if="page === 0">
          <div class="work">
            <article class="reader">
              <div class="bar">
                <div class="beam"></div>
                <b>报刊原文</b><span class="sub">OCR TEXT</span>
                <div class="flex"></div>
                <button class="link blue" @click="modal = 'library'" :disabled="busy">
                  <BookOpen />样本库<kbd>Ctrl K</kbd></button
                ><button
                  class="round expand"
                  @click="expanded = !expanded"
                  :aria-label="expanded ? '收起' : '展开阅读'"
                  :title="expanded ? '收起' : '展开阅读'"
                >
                  <Minimize2 v-if="expanded" /><Maximize2 v-else />
                </button>
              </div>
              <div class="source">
                <Newspaper :size="17" /><span>{{ doc?.paper || src }}</span
                ><small v-if="doc">{{ doc.date.replaceAll('-', ' / ') }}</small>
              </div>
              <div v-if="result && !edit" class="scroll" :key="src">
                <Marked :data="result" main="yes" />
              </div>
              <textarea
                v-else
                v-model="txt"
                @input="alter"
                :disabled="busy"
                spellcheck="false"
                placeholder="在此粘贴英文 OCR 文本，或从样本库选择一篇报纸文章…"
              ></textarea>
              <div class="foot">
                <button class="link" @click="reset" :disabled="busy"><Trash2 />清空</button
                ><small>{{ length.toLocaleString() }} 字符</small>
                <div class="flex"></div>
                <button v-if="result" class="link" @click="edit = !edit">
                  <PenLine />{{ edit ? '查看标注' : '编辑原文' }}
                </button>
                <button class="primary" @click="run" :disabled="busy || !txt.trim()">
                  <LoaderCircle class="spin" v-if="busy" /><span class="lead" v-else></span
                  ><span>{{ busy ? '识别中' : '开始识别' }}</span>
                </button>
              </div>
            </article>
            <article class="list deep">
              <div class="bar">
                <div class="beam"></div>
                <b>实体清单</b><span class="total">{{ count() }}</span>
                <div class="flex"></div>
                <small v-if="result">{{ result.ms }} ms</small>
              </div>
              <div class="counts">
                <button
                  v-for="(k, i) in kinds"
                  :class="[k, { chosen: filter === k }]"
                  @click="filter = filter === k ? '' : k; selected = null"
                >
                  <span><component :is="kis[i]" />{{ names[k] }}</span
                  ><TintNumber :num="count(k)" /><small>{{ k }}</small>
                </button>
              </div>
              <div class="r th">
                <span>序号</span><span>实体原文</span><span>类别</span><span>字符区间</span>
              </div>
              <div class="scroll" :key="filter + src">
                <button
                  v-for="ent in showItems"
                  :id="'row' + ent.i"
                  class="r"
                  :class="{ current: selected === ent.i }"
                  @click="edit = false; focusEntity(ent.i, false)"
                  :key="ent.i"
                  :style="{ '--delay': Math.min(6, ent.i) * 40 + 'ms' }"
                >
                  <span class="ordinal">{{ String(ent.i + 1).padStart(2, '0') }}</span
                  ><b>{{ ent.text }}</b
                  ><span
                    ><em :class="ent.type">{{ names[ent.type] }}</em></span
                  ><small>{{ ent.start }} – {{ ent.end }}</small>
                </button>
                <p v-if="!showItems.length" class="empty">
                  {{ busy ? '模型正在识别…' : result ? '没有匹配的实体' : '点击开始识别，查看结果' }}
                </p>
              </div>
              <div class="hint"><LocateFixed />点击条目定位原文，区间左闭右开。</div>
            </article>
          </div>
        </template>
        <template v-if="page === 1">
          <article class="bar setting">
            <b>新增干扰</b>
            <div class="group" :style="{ '--tab': [0, 5, 10, 20].indexOf(noise) }">
              <button
                v-for="n in [0, 5, 10, 20]"
                :disabled="busy || !result"
                :class="{ on: n === noise }"
                @click="runNoise(n)"
              >
                {{ n }}%
              </button>
            </div>
            <div class="flex"></div>
            <small v-if="changed && !busy"
              >替换 {{ changed.edits.length }} / {{ changed.eligible }} 个可替换字符</small
            ><button class="sync" :aria-pressed="paired" @click="paired = !paired">
              <Link2 v-if="paired" /><Unlink v-else />{{ paired ? '联动滚动' : '独立滚动' }}
            </button>
          </article>
          <div class="two" v-if="result">
            <article v-for="(d, i) in [result, changed]" class="pair">
              <div class="bar">
                <component :is="i ? FlaskConical : FileText" /><b>{{
                  i ? '模拟干扰文本' : '原始 OCR 文本'
                }}</b>
                <div class="flex"></div>
                <small>{{ i && busy ? '处理中…' : (d?.items.length ?? '—') + ' 个实体' }}</small>
              </div>
              <div
                class="scroll"
                tabindex="0"
                @mouseenter="activePair = $event.currentTarget"
                @focus="activePair = $event.currentTarget"
                @touchstart.passive="activePair = $event.currentTarget"
                @scroll.passive="syncPanes"
                :key="i ? displayNoise : src"
              >
                <Marked v-if="d" :data="d" />
              </div>
            </article>
          </div>
          <button v-else @click="jump(0)">请先完成文本识别</button>
          <p class="helper">红色下划线标出替换字符。当前文章的实体数量变化不能直接换算成测试集 F1。</p>
          <article class="panel">
            <h3>实验记录 · 20% 干扰下的实体变化</h3>
            <p>在测试集的可替换字符中抽样，按文章编号和原词序号定位。</p>
            <label class="lookup"
              ><Search /><input v-model="lookup" placeholder="检索原文、替换结果或文章编号"
            /></label>
            <div class="grid4 top"><b>文章编号 · 词序号</b><b>原文</b><b>替换后</b><b>匹配变化</b></div>
            <div class="grid4" v-for="e in displayErrors.slice((sampleIdx - 1) * 8, sampleIdx * 8)">
              <span>{{ e.article }} · {{ e.start_word }}</span
              ><span>{{ e.original_ocr }}</span
              ><span>{{ e.perturbed_ocr }}</span
              ><span
                >{{ e.original_correct === 'True' ? '正确' : '未匹配' }} →
                {{ e.perturbed_correct === 'True' ? '正确' : '未匹配' }}</span
              >
            </div>
            <div class="foot">
              <small>共 {{ displayErrors.length }} 条</small>
              <div class="flex"></div>
              <div class="pager">
                <button @click="sampleIdx--" :disabled="sampleIdx === 1" aria-label="上一页">
                  <ChevronLeft /></button
                >{{ sampleIdx }} / {{ Math.max(1, Math.ceil(displayErrors.length / 8))
                }}<button
                  @click="sampleIdx++"
                  :disabled="sampleIdx * 8 >= displayErrors.length"
                  aria-label="下一页"
                >
                  <ChevronRight />
                </button>
              </div>
            </div>
          </article>
        </template>
        <template v-if="page === 2">
          <div class="three">
            <article v-for="(m, i) in modes" class="metric">
              <span><i :style="{ background: colors[i] }"></i>{{ methods[i] }}</span
              ><TintNumber :num="metric(m)" percent="yes" /><small>实体 micro-F1</small>
              <p>
                精确率 {{ pct(metric(m, 0, 'micro', chartMode, 'precision')) }}　召回率
                {{ pct(metric(m, 0, 'micro', chartMode, 'recall')) }}
              </p>
            </article>
          </div>
          <div class="two charts">
            <article v-for="(a, i) in ['三种方法的表现', 'OCR 干扰与 F1', '验证集 F1 与训练轮次']">
              <h3>{{ a }}</h3>
              <Chart :type="i" />
            </article>
            <article>
              <h3>导出模型分项表现 · Seed 43</h3>
              <div class="grid4 top"><b>类别</b><b>精确率</b><b>召回率</b><b>F1</b></div>
              <div v-for="k in kinds" class="grid4">
                <span
                  ><em :class="k">{{ names[k] }}</em></span
                ><span v-for="key in ['precision', 'recall', 'f1']">{{
                  pct(metric('finetuned', 0, k, 43, key))
                }}</span>
              </div>
              <p>
                严格匹配要求起点、终点与类别同时正确。上方选择器仅切换神经模型对照数据，本表固定展示实际部署的模型。
              </p>
            </article>
          </div>
        </template>
        <template v-if="page === 3">
          <article class="errorlist">
            <div class="bar wrap">
              <label><Search /><input v-model="q" placeholder="搜索文章编号、实体或上下文" /></label>
              <select v-model="ek">
                <option value="">全部类别</option>
                <option v-for="k in kinds" :value="k">{{ names[k] }}</option>
              </select>
              <select v-model="et">
                <option value="">全部错误</option>
                <option value="missed">漏识别</option>
                <option value="spurious">多余识别</option>
              </select>
              <div class="flex"></div>
              <small>共 {{ errors.length }} 条</small>
            </div>
            <div class="err top">
              <span>实体原文</span><span>类别</span><span>错误类型</span><span>上下文</span
              ><span>文章编号</span>
            </div>
            <button class="err" v-for="e in errors.slice((idx - 1) * 9, idx * 9)" @click="showcase(e)">
              <b>{{ e.span }}</b
              ><span
                ><em :class="e.type">{{ names[e.type] }}</em></span
              ><span>{{ e.error === 'missed' ? '漏识别' : '多余识别' }}</span
              ><span>{{ e.context }}</span
              ><small>{{ e.article }}</small
              ><ChevronRight />
            </button>
            <p class="empty" v-if="!errors.length">没有找到相关记录，请更换关键词或筛选条件。</p>
            <div class="foot">
              <small>边界或类型不一致，可能同时产生一条漏识别和一条多余识别。</small>
              <div class="flex"></div>
              <div class="pager">
                <button aria-label="上一页" @click="idx--" :disabled="idx === 1"><ChevronLeft /></button
                >{{ idx }} / {{ Math.max(1, Math.ceil(errors.length / 9))
                }}<button aria-label="下一页" @click="idx++" :disabled="idx * 9 >= errors.length">
                  <ChevronRight />
                </button>
              </div>
            </div></article
        ></template>
        <template v-if="page === 4">
          <div class="two info">
            <article>
              <h3><Database />TopRes19th · HIPE 2022</h3>
              <p>英文历史报刊 OCR 文本，共 455 篇。沿用官方数据划分和原始 BIO 标注。</p>
              <div class="split">
                <div v-for="(v, k, i) in db.splits">
                  <b>{{ v }}</b
                  >{{ ['训练集', '验证集', '测试集'][i] }}
                </div>
              </div>
              <a
                href="https://github.com/hipe-eval/HIPE-2022-data/blob/main/documentation/README-topres19th.md"
                target="_blank"
                rel="noopener"
                >数据说明 ↗</a
              >　<small>CC BY-NC-SA 4.0</small>
            </article>
            <article>
              <h3><Cpu />DistilBERT Base Cased</h3>
              <p>词元分类 · 7 个 BIO 标签 · 完整微调 · 验证集选模</p>
              <div class="split">
                <div>
                  <b>{{ db.config.max_length }}</b
                  >窗口长度
                </div>
                <div>
                  <b>{{ db.config.batch_size }}</b
                  >批次大小
                </div>
                <div>
                  <b>{{ db.config.epochs }}</b
                  >训练轮次
                </div>
              </div>
              <small>分类头学习率 0.001　 /　编码器学习率 0.00003</small>
            </article>
          </div>
          <article class="code">
            <div class="bar">
              <Code2 /><b>核心代码</b>
              <div class="flex"></div>
              <div class="group" :style="{ '--tab': code }">
                <button
                  v-for="(label, i) in ['冻结与微调', '推理流程', '实体评分', '干扰模拟']"
                  :class="{ on: code === i }"
                  @click="code = i"
                >
                  {{ label }}
                </button>
              </div>
            </div>
            <pre><span class="filename">{{db.code[code].file}}</span><div :key="code+'-'+i" v-for="(line,i) in db.code[code].lines" :class="{lineFocus:codeHighlight[code].includes(db.code[code].first+i)}"><span>{{db.code[code].first+i}}</span>{{line}}</div></pre>
          </article>
        </template>
        <footer>
          <div><i></i>本地运行　<span>DistilBERT / CPU</span></div>
          <div class="truncate">{{ page < 2 ? src : 'TopRes19th　/　HIPE 2022' }}</div>
          <div>SEED　43　<span class="reg"></span></div>
        </footer>
      </section>
      <Teleport to="body"><div class="veil" v-if="modal" @click.self="modal = ''">
        <article class="dialog" role="dialog" aria-modal="true">
          <div class="bar">
            <b>{{ { help: '使用说明', library: '测试集样本库', detail: '错例详情' }[modal] }}</b>
            <div class="flex"></div>
            <button class="round close" aria-label="关闭" @click="modal = ''"><X /></button>
          </div>
          <template v-if="modal === 'library'"
            ><label
              ><Search /><input v-model="query" placeholder="检索 112 篇报纸文章的编号、报刊名或原文"
            /></label>
            <div class="scroll">
              <button class="doc" v-for="d in library" @click="choose(d)">
                <b>{{ d.paper }}</b
                ><small>{{ d.date }} · {{ d.id }}</small
                ><span>{{ d.text.slice(0, 100) }}…</span>
              </button>
              <p class="empty" v-if="!library.length">未找到文章，请更换关键词。</p>
            </div></template
          >
          <div class="panel" v-if="modal === 'detail'">
            <h3>
              {{ detail.span }}　<em :class="detail.type">{{ names[detail.type] }}</em>
            </h3>
            <p>
              {{ detail.article }} ·
              {{ detail.error === 'missed' ? '漏识别（人工标注）' : '多余识别（模型预测）' }} · 原词区间 [{{
                detail.start_word
              }}, {{ detail.end_word_exclusive }})
            </p>
            <div class="prose" v-if="context">
              {{ context.words.slice(Math.max(0, detail.start_word - 22), +detail.start_word).join(' ') }}
              <mark :class="detail.type">{{
                context.words.slice(+detail.start_word, +detail.end_word_exclusive).join(' ')
              }}</mark>
              {{
                context.words.slice(+detail.end_word_exclusive, +detail.end_word_exclusive + 22).join(' ')
              }}
            </div>
            <p>复查记录使用测试集原始分词。下方操作将按自由文本重新分词，输出可能变化。</p>
            <button
              class="pill"
              @click="jump(0); choose(db.docs.find((d) => d.id === detail.article))"
            >
              打开全文并重新识别<ArrowRight />
            </button>
          </div>
          <div v-if="modal === 'help'" class="panel help">
            <h3>01　输入报刊文本</h3>
            <p>
              从样本库选取文章会自动运行识别。编辑原文或导入 UTF-8 TXT 后，请点击开始识别。输入上限为 40,000
              字符，推理在本机完成。
            </p>
            <h3>02　核对实体位置</h3>
            <p>
              高亮颜色对应地名、街道和建筑物。点击统计卡筛选，重复点击取消。字符从 0
              起算，包含起点、不包含终点。导出保留全部实体。
            </p>
            <h3>03　比较与复查</h3>
            <p>
              干扰实验按可替换字符抽样，0% 保留原始 OCR
              错误。性能分析使用项目评测文件，错例按原始词元编号记录。自由输入会重新分词，和原实验可能有差异。
            </p>
          </div>
        </article>
      </div>
      </Teleport><div class="toast" v-if="msg">{{ msg }}</div>
    </main>
    <section v-else>{{ error || '正在读取本地档案…' }}</section>
  </div>
</template>
