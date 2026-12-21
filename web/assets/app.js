/* ============================================================
 * ScholarAgent 前端核心：API / SSE / 文献库 / 路由 / 通用 UI
 * ============================================================ */
const SA = window.SA = {
  state: {
    papers: [],
    current: null,
    view: 'reader',
    seenDedup: new Set(),
    polling: null,
    health: null,
  },
};

/* ---------------- HTTP ---------------- */
async function errorDetail(resp) {
  // 响应体只能读一次：先取文本，再尝试按 JSON 取 detail
  const raw = await resp.text().catch(() => '');
  try {
    const data = JSON.parse(raw);
    return data.detail || data.message || raw.slice(0, 300);
  } catch (e) {
    return raw.slice(0, 300);
  }
}

async function fetchJSON(url, options = {}) {
  const resp = await fetch(url, options);
  if (!resp.ok) {
    const detail = await errorDetail(resp);
    throw new Error(detail || `${resp.status} ${resp.statusText}`);
  }
  return resp.json();
}

SA.get = (url) => fetchJSON(url);
SA.post = (url, body) => fetchJSON(url, {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body || {}),
});
SA.del = (url) => fetchJSON(url, { method: 'DELETE' });

/** POST + SSE 流式读取，onEvent 收到每个 JSON 事件 */
SA.stream = async function stream(url, body, onEvent, opts = {}) {
  const resp = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
    signal: opts.signal,
  });
  if (!resp.ok || !resp.body) {
    const msg = await errorDetail(resp);
    throw new Error(msg || `HTTP ${resp.status}`);
  }
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf('\n\n')) >= 0) {
      const chunk = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      const line = chunk.split('\n').find((l) => l.startsWith('data: '));
      if (!line) continue;
      try { onEvent(JSON.parse(line.slice(6))); } catch (e) { console.warn('bad sse', e); }
    }
  }
};

/* ---------------- 通用 UI ---------------- */
SA.esc = (s) => String(s == null ? '' : s)
  .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
  .replace(/"/g, '&quot;').replace(/'/g, '&#39;');

SA.md = (text) => {
  const raw = text || '';
  let html;
  try {
    html = window.marked ? marked.parse(raw, { breaks: true, gfm: true }) : SA.esc(raw).replace(/\n/g, '<br>');
  } catch (e) {
    html = SA.esc(raw).replace(/\n/g, '<br>');
  }
  return html.replace(/<script[\s\S]*?<\/script>/gi, '')
    .replace(/\son\w+="[^"]*"/gi, '')
    .replace(/javascript:/gi, '');
};

SA.toast = (msg, type = '') => {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  document.getElementById('toastWrap').appendChild(el);
  setTimeout(() => { el.style.opacity = '0'; setTimeout(() => el.remove(), 250); }, 3600);
};

SA.modal = ({ title, body, buttons = [], width }) => {
  const modal = document.getElementById('modal');
  document.getElementById('modalTitle').textContent = title || '';
  document.getElementById('modalBody').innerHTML = body || '';
  const foot = document.getElementById('modalFoot');
  foot.innerHTML = '';
  buttons.forEach((btn) => {
    const b = document.createElement('button');
    b.textContent = btn.label;
    if (btn.cls) b.className = btn.cls;
    b.onclick = () => btn.onClick ? btn.onClick({ close: SA.closeModal }) : SA.closeModal();
    foot.appendChild(b);
  });
  if (width) modal.querySelector('.modal-card').style.width = width;
  modal.classList.remove('hidden');
};
SA.closeModal = () => document.getElementById('modal').classList.add('hidden');

function statusChip(p) {
  const map = {
    parsing: ['解析中', 'warn'], indexing: ['索引中', 'warn'], ready: ['就绪', 'ok'],
    archived: ['已归档', ''], error: ['失败', 'bad'], pending: ['排队', ''],
  };
  const [label, cls] = map[p.status] || [p.status, ''];
  return `<span class="pc-badge ${cls}">${label}</span>`;
}

/* ---------------- 文献库 ---------------- */
async function loadPapers({ silent = false } = {}) {
  const data = await SA.get('/api/papers');
  SA.state.papers = data.papers;
  const cur = SA.state.current && data.papers.find((p) => p.id === SA.state.current.id);
  if (cur) SA.state.current = cur;
  renderPaperList();
  renderGlobalStats(data.stats);
  renderScopeOptions();
  if (!silent && cur && window.Reader) Reader.refreshMeta(cur);

  const busy = data.papers.some((p) => ['parsing', 'indexing', 'pending'].includes(p.status));
  if (busy && !SA.state.polling) {
    SA.state.polling = setTimeout(async () => {
      SA.state.polling = null;
      try { await loadPapers({ silent: false }); } catch (e) { /* ignore */ }
    }, 1500);
  }
  checkDedup();
}

function renderPaperList() {
  const list = document.getElementById('paperList');
  const papers = SA.state.papers;
  document.getElementById('libCount').textContent = papers.length;
  if (!papers.length) {
    list.innerHTML = '<div class="empty-mini">尚未上传文献</div>';
    return;
  }
  list.innerHTML = papers.map((p) => {
    const badges = [];
    if (p.is_scanned) badges.push(`<span class="pc-badge warn">扫描件${p.ocr_engine ? '·OCR' : ''}</span>`);
    if (p.arxiv_id) badges.push(`<span class="pc-badge">${SA.esc(p.arxiv_id)}${p.arxiv_version > 1 ? ' v' + p.arxiv_version : ''}</span>`);
    if (Number(p.is_latest) === 0) badges.push('<span class="pc-badge warn">历史版本</span>');
    if (p.tables_count) badges.push(`<span class="pc-badge">${p.tables_count} 表</span>`);
    const active = SA.state.current && SA.state.current.id === p.id ? 'active' : '';
    const title = p.title || p.filename;
    return `<div class="paper-card ${active}" data-id="${p.id}">
      <div class="pc-title">${SA.esc(title)}</div>
      <div class="pc-meta">${statusChip(p)}
        <span>${p.pages || 0} 页</span>
        <span>${p.chunk_count || 0} 片段</span>
        ${badges.join('')}
      </div>
      ${p.status_text ? `<div class="hint" style="margin-top:4px">${SA.esc(p.status_text)}</div>` : ''}
    </div>`;
  }).join('');
  list.querySelectorAll('.paper-card').forEach((el) => {
    el.onclick = () => selectPaper(el.dataset.id);
  });
}

function renderGlobalStats(stats) {
  if (!stats) return;
  document.getElementById('libStats').textContent =
    `${stats.papers} 篇 · ${stats.chunks} 片段 · ${stats.refs} 条引用`;
}

function renderScopeOptions() {
  const sel = document.getElementById('scopeSelect');
  if (!sel) return;
  const cur = sel.value;
  sel.innerHTML = '<option value="">全部文献</option>' + SA.state.papers
    .filter((p) => p.status === 'ready')
    .map((p) => `<option value="${p.id}">${SA.esc((p.title || p.filename).slice(0, 46))}</option>`).join('');
  if ([...sel.options].some((o) => o.value === cur)) sel.value = cur;
}

function selectPaper(id) {
  const paper = SA.state.papers.find((p) => p.id === id);
  if (!paper) return;
  SA.state.current = paper;
  renderPaperList();
  if (paper.status === 'error') {
    SA.toast(paper.error || '该文献解析失败', 'error');
  }
  Reader.load(paper);
  switchView('reader');
}

/* ---------------- 上传 ---------------- */
async function uploadFiles(files) {
  const list = [...files].filter((f) => f.name.toLowerCase().endsWith('.pdf'));
  if (!list.length) { SA.toast('请选择 PDF 文件', 'warn'); return; }
  const fd = new FormData();
  list.forEach((f) => fd.append('files', f));
  SA.toast(`正在上传 ${list.length} 个文件…`);
  try {
    const data = await fetchJSON('/api/library/upload', { method: 'POST', body: fd });
    data.results.forEach((r) => {
      if (r.error) SA.toast(`${r.filename}：${r.error}`, 'error');
      else if (r.duplicate) SA.toast(`${r.filename}：文件已存在，已跳过`, 'warn');
      else SA.toast(`${r.filename}：已接收，开始解析`);
    });
    await loadPapers();
  } catch (e) {
    SA.toast(`上传失败：${e.message}`, 'error');
  }
}

function checkDedup() {
  const hit = SA.state.papers.find((p) => {
    const v = (p.dedup || {}).verdict;
    return v && ['replace', 'keep_existing', 'both'].includes(v.action) && !SA.state.seenDedup.has(p.id);
  });
  if (!hit) return;
  SA.state.seenDedup.add(hit.id);
  const v = hit.dedup.verdict;
  const buttons = [];
  if (v.action === 'replace') {
    buttons.push({ label: '保留新版本', cls: 'primary', onClick: async ({ close }) => {
      await SA.post(`/api/papers/${hit.id}/resolve`, { action: 'keep_new' });
      close(); loadPapers();
    }});
  }
  buttons.push({ label: '保留库中原版', onClick: async ({ close }) => {
    await SA.post(`/api/papers/${hit.id}/resolve`, { action: 'keep_existing' });
    close(); loadPapers();
  }});
  if (v.action === 'both') {
    buttons.push({ label: '两个版本都保留', cls: 'primary', onClick: async ({ close }) => {
      await SA.post(`/api/papers/${hit.id}/resolve`, { action: 'keep_both' });
      close(); loadPapers();
    }});
  }
  if (v.target) {
    buttons.push({ label: '查看版本差异', onClick: ({ close }) => { close(); showDiff(hit.id, v.target); } });
  }
  buttons.push({ label: '删除本次上传', onClick: async ({ close }) => {
    await SA.del(`/api/papers/${hit.id}`);
    close(); loadPapers();
  }});
  SA.modal({
    title: '检测到重复 / 版本冲突',
    body: `<p style="margin-top:0">${SA.esc(v.message)}</p>
      <div class="hint">系统基于正文 SimHash 指纹、arXiv 编号与摘要向量综合判定，而非文件名。</div>`,
    buttons,
  });
}

/* ---------------- 版本差异 ---------------- */
async function showDiff(pid, other) {
  let d;
  try { d = await SA.get(`/api/papers/${pid}/diff/${other}`); }
  catch (e) { SA.toast(`无法比较：${e.message}`, 'error'); return; }
  const C = (o) => `<div class="diff-cell"><b>${SA.esc((o.title || '').slice(0, 60))}</b>
    v${o.arxiv_version || 1} · ${o.pages || 0} 页 · ${o.year || '年份未知'}</div>`;
  const body = `
    <div class="diff-grid">${C(d.old)}${C(d.new)}</div>
    <div class="diff-tags">
      <span>页数 ${d.page_delta >= 0 ? '+' : ''}${d.page_delta}</span>
      <span>摘要相似 ${(d.abstract_similarity * 100).toFixed(0)}%</span>
      <span>正文指纹 ${(d.content_similarity * 100).toFixed(0)}%</span>
      <span>参考文献 ${d.refs.old} → ${d.refs.new}</span>
    </div>
    <p style="margin:12px 0 4px"><b>新增章节</b>：${(d.sections_added || []).map(SA.esc).join('、') || '无'}</p>
    <p style="margin:0 0 4px"><b>移除章节</b>：${(d.sections_removed || []).map(SA.esc).join('、') || '无'}</p>
    <div id="diffAI" class="markdown" style="margin-top:12px"></div>`;
  SA.modal({
    title: '版本演进差异',
    body,
    buttons: [
      { label: 'AI 解读修订', cls: 'primary', onClick: () => streamDiffAI(pid, other) },
      { label: '关闭' },
    ],
  });
}

async function streamDiffAI(pid, other) {
  const out = document.getElementById('diffAI');
  if (!out) return;
  out.innerHTML = '<span class="hint">分析中…</span>';
  let text = '';
  try {
    await SA.stream(`/api/papers/${pid}/diff/${other}/summary`, {}, (ev) => {
      if (ev.type === 'token') { text += ev.text; out.innerHTML = SA.md(text); }
    });
  } catch (e) { out.textContent = `分析失败：${e.message}`; }
}

/* ---------------- 健康检查 ---------------- */
async function checkHealth() {
  const dot = document.querySelector('#modelStatus .dot');
  const line = document.getElementById('modelStatus');
  const pill = document.getElementById('healthPill');
  try {
    const h = await SA.get('/api/health');
    SA.state.health = h;
    const ok = h.llm && h.llm.ok;
    dot.className = `dot ${ok ? 'ok' : 'bad'}`;
    line.innerHTML = `<span class="dot ${ok ? 'ok' : 'bad'}"></span>${SA.esc(h.config.provider)} · ${SA.esc(h.llm.model)}`;
    pill.textContent = ok ? `模型就绪 · ${h.llm.model}` : '模型未连接';
    pill.className = `pill ${ok ? 'ok' : 'bad'}`;
    if (!ok) pill.title = h.llm.detail || '';
    renderGlobalStats(h.library);
  } catch (e) {
    dot.className = 'dot bad';
    line.innerHTML = '<span class="dot bad"></span>后端未连接';
    pill.textContent = '服务异常';
    pill.className = 'pill bad';
  }
}

/* ---------------- 路由 ---------------- */
const VIEW_META = {
  reader: ['阅读', '结构化阅读 · 双语翻译 · 引用双向跳转'],
  chat: ['智能问答', 'Agent 规划 · 混合检索 · 抗幻觉溯源'],
  compare: ['实验对比', '跨论文抽取 · 逐单元格页码溯源'],
  graph: ['引用图谱', 'PageRank 基石挖掘 · 综述 · Future Work'],
  writing: ['学术写作', '无幻觉框架 · 架构图脚本 · 引用校验'],
  viz: ['数据可视化', 'CSV → 图表 → 学术图注'],
};

function switchView(name) {
  SA.state.view = name;
  document.querySelectorAll('.view').forEach((v) => v.classList.toggle('active', v.id === `view-${name}`));
  document.querySelectorAll('#navTabs button').forEach((b) => b.classList.toggle('active', b.dataset.view === name));
  const [title, sub] = VIEW_META[name] || ['', ''];
  document.getElementById('viewTitle').textContent = title;
  document.getElementById('viewSub').textContent = sub;
  if (window.Views) Views.onView(name);
}
SA.switchView = switchView;
SA.loadPapers = loadPapers;
SA.selectPaper = selectPaper;
SA.showDiff = showDiff;

/* ---------------- arXiv 推荐 ---------------- */
async function openRecommend() {
  SA.modal({
    title: 'arXiv 个性化推荐',
    body: '<div class="hint">正在结合本地文献语义中心、开源复现性与你的反馈生成推荐…</div>',
    width: '820px',
  });
  try {
    const { results } = await SA.get('/api/arxiv/recommend?max_results=6');
    if (!results.length) {
      document.getElementById('modalBody').innerHTML = '<div class="hint">暂无推荐，请检查网络或先上传文献。</div>';
      return;
    }
    document.getElementById('modalBody').innerHTML = results.map((r, i) => `
      <div class="rec-item">
        <h4>${SA.esc(r.title)}</h4>
        <p>${SA.esc((r.authors || []).slice(0, 4).join(', '))} · ${SA.esc(r.published)} ·
          <a href="${SA.esc(r.abs_url)}" target="_blank" rel="noopener">arXiv:${SA.esc(r.arxiv_id)}</a></p>
        <p>${SA.esc((r.summary || '').slice(0, 220))}…</p>
        <div class="rec-bar">
          <span class="chip">${SA.esc(r.reason)}</span>
          ${r.has_code ? '<span class="pc-badge ok">开源代码</span>' : ''}
          <button class="ghost-sm" data-add="${SA.esc(r.arxiv_id)}">下载入库</button>
          <button class="ghost-sm" data-vote="1" data-id="${SA.esc(r.arxiv_id)}">👍</button>
          <button class="ghost-sm" data-vote="-1" data-id="${SA.esc(r.arxiv_id)}">👎</button>
        </div>
      </div>`).join('');
    document.querySelectorAll('#modalBody [data-add]').forEach((b) => {
      b.onclick = () => ingestArxiv(b.dataset.add, b);
    });
    document.querySelectorAll('#modalBody [data-vote]').forEach((b) => {
      b.onclick = async () => {
        await SA.post('/api/feedback', { arxiv_id: b.dataset.id, vote: Number(b.dataset.vote) });
        SA.toast('已记录反馈，将影响后续推荐排序');
      };
    });
  } catch (e) {
    document.getElementById('modalBody').innerHTML = `<div class="hint">推荐失败：${SA.esc(e.message)}</div>`;
  }
}

async function ingestArxiv(id, btn) {
  if (btn) { btn.disabled = true; btn.textContent = '下载中…'; }
  try {
    const res = await SA.post('/api/arxiv/ingest', { arxiv_id: id });
    if (res.paper) SA.toast(`已入库：${res.paper.title || id}`);
    else if (res.duplicate) SA.toast('该论文已在库中', 'warn');
    await loadPapers();
  } catch (e) {
    SA.toast(`入库失败：${e.message}`, 'error');
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = '下载入库'; }
  }
}
SA.ingestArxiv = ingestArxiv;

/* ---------------- 初始化 ---------------- */
document.addEventListener('DOMContentLoaded', () => {
  if (window.pdfjsLib) {
    pdfjsLib.GlobalWorkerOptions.workerSrc = '/vendor/pdf.worker.min.js';
  }
  document.querySelectorAll('#navTabs button').forEach((b) => {
    b.onclick = () => switchView(b.dataset.view);
  });
  const dz = document.getElementById('dropzone');
  const fi = document.getElementById('fileInput');
  document.getElementById('pickFiles').onclick = () => fi.click();
  dz.onclick = (e) => { if (e.target === dz || e.target.classList.contains('drop-text')) fi.click(); };
  fi.onchange = () => { uploadFiles(fi.files); fi.value = ''; };
  ['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => {
    e.preventDefault(); dz.classList.add('drag');
  }));
  ['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => {
    e.preventDefault(); dz.classList.remove('drag');
  }));
  dz.addEventListener('drop', (e) => uploadFiles(e.dataTransfer.files));

  document.getElementById('modalClose').onclick = SA.closeModal;
  document.getElementById('modal').addEventListener('click', (e) => {
    if (e.target.id === 'modal') SA.closeModal();
  });
  document.getElementById('recommendBtn').onclick = openRecommend;

  checkHealth();
  loadPapers().catch((e) => SA.toast(`加载文献库失败：${e.message}`, 'error'));
  setInterval(checkHealth, 30000);
  if (window.Views && Views.init) Views.init();
});
