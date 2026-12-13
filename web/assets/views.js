/* ============================================================
 * 业务视图：Agent 问答 / 引用图谱 / 学术写作 / 数据可视化
 * ============================================================ */
const Views = window.Views = {
  init() {
    Chat.init();
    Graph.init();
    Writing.init();
    Viz.init();
  },
  onView(name) {
    if (name === 'graph') Graph.ensure();
    if (name === 'writing') Writing.loadRefs();
    if (name === 'viz') Viz.resize();
  },
};

/* ============================ 问答 ============================ */
const Chat = {
  history: [],
  sending: false,

  init() {
    const btn = document.getElementById('sendBtn');
    const input = document.getElementById('chatInput');
    btn.onclick = () => this.send(input.value);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); this.send(input.value); }
    });
    document.querySelectorAll('#chatSuggest button').forEach((b) => {
      b.onclick = () => { input.value = b.textContent; this.send(b.textContent); };
    });
  },

  async send(text) {
    text = (text || '').trim();
    if (!text || this.sending) return;
    this.sending = true;
    document.getElementById('chatInput').value = '';
    const log = document.getElementById('chatLog');
    const empty = log.querySelector('.chat-empty');
    if (empty) empty.remove();

    this.addUser(log, text);
    const bubble = this.addAssistant(log);
    const trace = bubble.querySelector('.trace');
    const traceBody = trace.querySelector('.trace-body');
    const content = bubble.querySelector('.content');
    const meta = bubble.querySelector('.meta-slot');
    let answer = '';
    let pending = false;
    let sources = [];

    const flush = () => {
      if (!pending) return;
      pending = false;
      content.innerHTML = SA.md(answer);
    };
    const timer = setInterval(flush, 70);

    const addTrace = (html, cls = '') => {
      trace.classList.remove('hidden');
      trace.classList.add('open');
      const div = document.createElement('div');
      div.className = `trace-step ${cls}`;
      div.innerHTML = html;
      traceBody.appendChild(div);
      traceBody.scrollTop = traceBody.scrollHeight;
    };

    const agent = document.getElementById('agentMode').checked;
    const scope = document.getElementById('scopeSelect').value;
    const url = agent ? '/api/agent/stream' : '/api/rag/answer';
    const body = agent
      ? { question: text, history: this.history }
      : { question: text, paper_id: scope || null, history: this.history };

    try {
      await SA.stream(url, body, (ev) => {
        if (ev.type === 'thinking') {
          trace.querySelector('.trace-label').textContent = ev.text || '思考中…';
          addTrace(`🧭 <b>步骤 ${ev.step || 1}</b> · ${SA.esc(ev.text || '')}`);
        } else if (ev.type === 'tool_call') {
          addTrace(`🔧 调用工具 <b>${SA.esc(ev.name)}</b>
            <pre>${SA.esc(JSON.stringify(ev.args || {}, null, 1))}</pre>`);
        } else if (ev.type === 'tool_result') {
          addTrace(`📎 ${SA.esc(ev.name)} 返回
            <pre>${SA.esc((ev.result || '').slice(0, 700))}</pre>`);
        } else if (ev.type === 'status') {
          trace.querySelector('.trace-label').textContent = ev.message || '';
        } else if (ev.type === 'token') {
          answer += ev.text;
          pending = true;
        } else if (ev.type === 'sources') {
          sources = ev.sources || [];
        } else if (ev.type === 'guard') {
          this.renderGuard(meta, ev.issues || [], ev.confidence);
        } else if (ev.type === 'done') {
          if (ev.answer) answer = ev.answer;
          if (ev.sources) sources = ev.sources;
          if (ev.confidence != null) this.renderGuard(meta, ev.guard || [], ev.confidence);
        } else if (ev.type === 'error') {
          addTrace(`⚠️ ${SA.esc(ev.message)}`, 'error');
        }
      });
    } catch (e) {
      answer += `\n\n> 请求失败：${e.message}`;
    }
    clearInterval(timer);
    pending = true;
    flush();
    trace.classList.remove('open');
    trace.querySelector('.spin')?.remove();
    trace.querySelector('.trace-label').textContent =
      trace.querySelectorAll('.trace-step').length ? '已完成工具调用' : '已完成';
    this.renderSources(meta, sources);
    this.history.push({ role: 'user', content: text });
    this.history.push({ role: 'assistant', content: answer.slice(0, 1500) });
    this.sending = false;
    log.scrollTop = log.scrollHeight;
  },

  addUser(log, text) {
    const el = document.createElement('div');
    el.className = 'msg user';
    el.innerHTML = `<div class="avatar">你</div><div class="bubble">
      <div class="who">你</div><div class="content">${SA.esc(text).replace(/\n/g, '<br>')}</div></div>`;
    log.appendChild(el);
    log.scrollTop = log.scrollHeight;
  },

  addAssistant(log) {
    const el = document.createElement('div');
    el.className = 'msg';
    el.innerHTML = `<div class="avatar">SA</div><div class="bubble">
      <div class="who">ScholarAgent</div>
      <div class="trace hidden"><div class="trace-head"><span class="spin"></span>
        <span class="trace-label">正在规划…</span></div><div class="trace-body"></div></div>
      <div class="content"></div>
      <div class="meta-slot"></div></div>`;
    log.appendChild(el);
    log.scrollTop = log.scrollHeight;
    return el;
  },

  renderSources(container, sources) {
    if (!sources || !sources.length) return;
    container.insertAdjacentHTML('beforeend', `<div class="source-grid">
      ${sources.map((s) => `<div class="source-card ${s.used ? 'used' : ''}"
          data-pid="${SA.esc(s.paper_id)}" data-page="${s.page}">
        <div class="sc-head"><span>[S${s.index}] ${SA.esc(s.title || '')}</span>
          <span class="chip">第 ${s.page} 页</span></div>
        <div class="sc-snip">${SA.esc(s.snippet || '')}</div>
      </div>`).join('')}</div>`);
    container.querySelectorAll('.source-card').forEach((el) => {
      el.onclick = () => openSource(el.dataset.pid, Number(el.dataset.page));
    });
  },

  renderGuard(container, issues, confidence) {
    container.querySelectorAll('.guard').forEach((el) => el.remove());
    let html = '';
    if (confidence != null) {
      html += `<div class="guard"><span class="info">证据置信度 ${(confidence * 100).toFixed(0)}%</span>`;
    } else {
      html += '<div class="guard">';
    }
    (issues || []).forEach((i) => {
      html += `<span class="${i.level === 'error' ? 'error' : i.level === 'info' ? 'info' : ''}"
        title="${SA.esc(i.type)}">${SA.esc(i.message)}</span>`;
    });
    html += '</div>';
    container.insertAdjacentHTML('beforeend', html);
  },
};

async function openSource(pid, page) {
  const paper = SA.state.papers.find((p) => p.id === pid);
  if (!paper) { SA.toast('该文献不在库中', 'warn'); return; }
  SA.switchView('reader');
  SA.state.current = paper;
  try {
    await Reader.load(paper);
    Reader.goPage(page);
  } catch (e) { /* ignore */ }
}

/* ============================ 图谱 ============================ */
const Graph = {
  chart: null,
  loaded: false,
  data: null,
  COLORS: ['#2563eb', '#0d9488', '#c2410c', '#7c3aed', '#b91c1c', '#0369a1', '#65a30d', '#db2777'],

  init() {
    document.getElementById('graphRefresh').onclick = () => this.load(true);
    document.getElementById('surveyBtn').onclick = () => this.survey();
    document.getElementById('futureBtn').onclick = () => this.future();
    window.addEventListener('resize', () => this.chart && this.chart.resize());
  },

  ensure() {
    if (!this.loaded) this.load();
  },

  async load(force) {
    if (this.loading) return;
    this.loading = true;
    try {
      const data = await SA.get('/api/graph');
      this.data = data;
      this.loaded = true;
      this.render(data);
      if (force) SA.toast('图谱已重新计算');
    } catch (e) {
      SA.toast(`图谱计算失败：${e.message}`, 'error');
    } finally {
      this.loading = false;
    }
  },

  render(data) {
    document.getElementById('graphChip').textContent = `${data.nodes.length} 节点 · ${data.links.length} 边`;
    const el = document.getElementById('graphChart');
    if (!data.nodes.length) {
      if (this.chart) { this.chart.dispose(); this.chart = null; }
      el.innerHTML = '<div class="empty-mini" style="padding-top:120px">文献库为空，请先上传论文</div>';
      return;
    }
    if (!el.querySelector('canvas')) el.innerHTML = '';
    if (!this.chart) this.chart = echarts.init(el);
    const cats = [...new Set(data.nodes.map((n) => n.community))].map((c) => ({ name: `社区 ${c + 1}` }));
    const nodes = data.nodes.map((n) => ({
      id: n.id,
      name: n.title.length > 26 ? `${n.title.slice(0, 26)}…` : n.title,
      fullTitle: n.title,
      value: n.pagerank,
      symbolSize: 18 + Math.sqrt(n.pagerank) * 120 + n.in_citations * 2,
      category: n.community,
      itemStyle: {
        color: this.COLORS[n.community % this.COLORS.length],
        borderColor: n.role === 'seminal' ? '#0f172a' : '#fff',
        borderWidth: n.role === 'seminal' ? 2.4 : 1.2,
      },
      meta: n,
    }));
    const links = data.links.map((l) => ({
      source: l.source,
      target: l.target,
      lineStyle: {
        color: l.kind === 'semantic' ? '#cbd5e1' : '#94a3b8',
        type: l.kind === 'semantic' ? 'dashed' : 'solid',
        width: l.kind === 'semantic' ? 1 : 1.6,
        curveness: 0.12,
        opacity: 0.9,
      },
      kind: l.kind,
      evidence: l.evidence,
    }));
    this.chart.setOption({
      backgroundColor: 'transparent',
      tooltip: {
        formatter: (p) => {
          if (p.dataType === 'edge') return `引用关系：${SA.esc(p.data.evidence || '')}`;
          const m = p.data.meta || {};
          return `<b>${SA.esc(m.title || '')}</b><br/>
            年份：${m.year || '未知'} · 角色：${roleName(m.role)}<br/>
            PageRank：${m.pagerank} · 被引 ${m.in_citations} · 出引 ${m.out_citations}<br/>
            介数中心性：${m.betweenness}`;
        },
      },
      legend: { data: cats.map((c) => c.name), bottom: 0, type: 'scroll' },
      series: [{
        type: 'graph', layout: 'force', roam: true, draggable: true,
        categories: cats,
        data: nodes, links,
        force: { repulsion: 420, edgeLength: [90, 180], gravity: 0.08 },
        label: { show: true, position: 'right', fontSize: 10.5, color: '#334155' },
        labelLayout: { hideOverlap: true },
        emphasis: { focus: 'adjacency', lineStyle: { width: 3 } },
        lineStyle: { color: 'source', curveness: 0.12 },
      }],
    }, true);
    this.chart.off('click');
    this.chart.on('click', (p) => {
      if (p.dataType === 'node' && p.data.meta) openSource(p.data.meta.id, 1);
    });
    this.renderSide(data);
  },

  renderSide(data) {
    const st = data.stats || {};
    document.getElementById('graphStats').innerHTML = [
      ['论文', st.papers], ['引用边', st.citation_edges], ['语义边', st.semantic_edges],
      ['匹配引用', `${st.matched_refs}/${st.total_refs}`], ['社区', st.communities], ['密度', st.density],
    ].map(([k, v]) => `<div class="stat-cell"><b>${v}</b><span>${k}</span></div>`).join('');

    const top = data.nodes.slice(0, 6);
    const max = top.length ? top[0].pagerank || 1 : 1;
    document.getElementById('rankList').innerHTML = top.length ? top.map((n, i) => `
      <div class="rank-row" data-pid="${n.id}">
        <div class="rr-head"><span class="rr-title" title="${SA.esc(n.title)}">${i + 1}. ${SA.esc(n.title)}</span>
          <span>${n.pagerank.toFixed(3)}</span></div>
        <div class="rank-bar"><i style="width:${(n.pagerank / max) * 100}%"></i></div>
      </div>`).join('') : '<div class="empty-mini">暂无数据</div>';
    document.querySelectorAll('#rankList .rank-row').forEach((el) => {
      el.style.cursor = 'pointer';
      el.onclick = () => openSource(el.dataset.pid, 1);
    });

    document.getElementById('timeline').innerHTML = (data.timeline || []).length
      ? data.timeline.map((t) => `<div class="tl-row"><div class="tl-year">${t.year}</div>
          <div class="tl-body">${t.papers} 篇：${SA.esc(t.titles.join('；'))}</div></div>`).join('')
      : '<div class="empty-mini">缺少年份信息</div>';

    document.getElementById('graphLegend').innerHTML = `
      <span><i style="background:#0f172a"></i>基石论文（PageRank 最高）</span>
      <span><i style="background:#94a3b8"></i>引用边（实线）</span>
      <span><i style="background:#cbd5e1"></i>语义亲缘（虚线）</span>
      <span>节点大小 ∝ PageRank</span>`;
  },

  async survey() {
    const out = document.getElementById('surveyOut');
    out.innerHTML = '<span class="hint">正在结合图谱结构撰写综述…</span>';
    let text = '';
    try {
      await SA.stream('/api/graph/survey', {}, (ev) => {
        if (ev.type === 'token') { text += ev.text; out.innerHTML = SA.md(text); }
        if (ev.type === 'error') out.innerHTML = `<span class="hint">${SA.esc(ev.message)}</span>`;
      });
    } catch (e) { out.innerHTML = `<span class="hint">生成失败：${SA.esc(e.message)}</span>`; }
  },

  async future() {
    const out = document.getElementById('futureOut');
    out.innerHTML = '<span class="hint">抽取 Future Work 并比对后续论文…</span>';
    const cards = new Map();
    try {
      await SA.stream('/api/graph/future', {}, (ev) => {
        if (ev.type === 'status') {
          out.insertAdjacentHTML('beforeend', `<div class="hint">${SA.esc(ev.message)}</div>`);
        } else if (ev.type === 'idea') {
          const key = ev.idea.text;
          cards.set(key, ev.idea);
          out.insertAdjacentHTML('beforeend', `<div class="idea-card" id="idea-${cards.size}">
            <div class="idea-text">${SA.esc(ev.idea.text)}</div>
            <div class="idea-meta">来源：${SA.esc(ev.idea.paper_title || '')} · ${SA.esc(ev.idea.year || '')}</div>
            <div class="idea-judge hint">判定中…</div></div>`);
        } else if (ev.type === 'judged') {
          const el = out.querySelectorAll('.idea-card');
          for (const card of el) {
            if (card.querySelector('.idea-text').textContent === ev.idea.text) {
              const judge = card.querySelector('.idea-judge');
              judge.innerHTML = `<span class="judge ${ev.result.status}">${judgeName(ev.result.status)}</span>
                ${SA.esc(ev.result.reason || '')}
                ${ev.result.evidence ? `<div class="hint">证据：${SA.esc(ev.result.evidence)}</div>` : ''}`;
              break;
            }
          }
        } else if (ev.type === 'error') {
          out.insertAdjacentHTML('beforeend', `<div class="hint">${SA.esc(ev.message)}</div>`);
        }
      });
    } catch (e) { out.insertAdjacentHTML('beforeend', `<div class="hint">挖掘失败：${SA.esc(e.message)}</div>`); }
  },
};

const roleName = (r) => ({
  seminal: '基石论文', core: '核心文献', bridge: '桥梁节点', derivative: '衍生论文', isolated: '孤立节点',
}[r] || r);
const judgeName = (s) => ({ solved: '已被解决', partial: '部分解决', open: '仍开放' }[s] || s);

/* ============================ 写作 ============================ */
const Writing = {
  init() {
    document.getElementById('outlineBtn').onclick = () => this.outline();
    document.getElementById('diagramBtn').onclick = () => this.diagram();
    document.getElementById('copyDiagram').onclick = () => {
      navigator.clipboard.writeText(document.getElementById('diagramCode').textContent);
      SA.toast('已复制代码');
    };
    document.getElementById('downloadDiagram').onclick = () => {
      const kind = document.getElementById('diagramKind').value;
      const ext = { mermaid: 'mmd', graphviz: 'dot', tikz: 'tex', matplotlib: 'py' }[kind] || 'txt';
      downloadText(document.getElementById('diagramCode').textContent, `architecture.${ext}`);
    };
    if (window.mermaid) mermaid.initialize({ startOnLoad: false, theme: 'neutral', securityLevel: 'loose' });
  },

  async loadRefs() {
    try {
      const { papers } = await SA.get('/api/papers');
      const ready = papers.filter((p) => p.status === 'ready');
      const box = document.getElementById('outlineRefs');
      box.innerHTML = ready.length ? ready.map((p, i) => `
        <div class="ref-line" data-idx="${i + 1}" data-pid="${p.id}">
          <b>[${i + 1}]</b>${SA.esc(p.title || p.filename)}
          <div class="hint">${SA.esc(p.authors || '')} ${p.year || ''}</div>
        </div>`).join('') : '<div class="empty-mini">文献库为空</div>';
      box.querySelectorAll('.ref-line').forEach((el) => {
        el.onclick = () => openSource(el.dataset.pid, 1);
      });
      document.getElementById('refCheck').textContent = `${ready.length} 条可用`;
    } catch (e) { /* ignore */ }
  },

  async outline() {
    const topic = document.getElementById('topicInput').value.trim();
    if (!topic) { SA.toast('请输入研究主题', 'warn'); return; }
    const out = document.getElementById('outlineOut');
    const chip = document.getElementById('outlineChip');
    chip.textContent = '生成中…';
    out.innerHTML = '';
    let text = '';
    try {
      await SA.stream('/api/writing/outline', { topic }, (ev) => {
        if (ev.type === 'token') { text += ev.text; out.innerHTML = SA.md(text); out.scrollTop = out.scrollHeight; }
        if (ev.type === 'status') chip.textContent = ev.message;
        if (ev.type === 'refs') this.applyCitationCheck(ev);
        if (ev.type === 'error') { out.innerHTML = `<span class="hint">${SA.esc(ev.message)}</span>`; }
      });
      if (!chip.textContent.startsWith('引用')) chip.textContent = '已完成';
    } catch (e) {
      out.innerHTML = `<span class="hint">生成失败：${SA.esc(e.message)}</span>`;
      chip.textContent = '失败';
    }
  },

  applyCitationCheck(ev) {
    const box = document.getElementById('outlineRefs');
    const valid = new Set(ev.citations || []);
    const invalid = new Set(ev.invalid || []);
    box.querySelectorAll('.ref-line').forEach((el) => {
      const idx = Number(el.dataset.idx);
      el.classList.toggle('invalid', invalid.has(idx));
      el.style.opacity = valid.has(idx) ? '1' : '.55';
    });
    const chip = document.getElementById('outlineChip');
    if (invalid.size) {
      chip.textContent = `引用越界 ${[...invalid].join(',')}`;
      chip.style.background = 'var(--danger-soft)';
      chip.style.color = 'var(--danger)';
    } else {
      chip.textContent = `引用校验通过 · ${valid.size} 条`;
      chip.style.background = 'var(--teal-soft)';
      chip.style.color = 'var(--teal)';
    }
  },

  async diagram() {
    const desc = document.getElementById('diagramDesc').value.trim();
    if (!desc) { SA.toast('请输入架构描述', 'warn'); return; }
    const kind = document.getElementById('diagramKind').value;
    const btn = document.getElementById('diagramBtn');
    btn.disabled = true;
    btn.textContent = '生成中…';
    try {
      const res = await SA.post('/api/writing/diagram', { kind, description: desc });
      const code = document.getElementById('diagramCode');
      code.textContent = res.code;
      code.classList.remove('hidden');
      document.getElementById('diagramActions').classList.remove('hidden');
      const preview = document.getElementById('mermaidPreview');
      preview.innerHTML = '';
      if (kind === 'mermaid' && window.mermaid) {
        try {
          const { svg } = await mermaid.render(`m${Date.now()}`, res.code);
          preview.innerHTML = svg;
        } catch (e) {
          preview.innerHTML = `<div class="hint">Mermaid 预览失败：${SA.esc(e.message)}</div>`;
        }
      }
    } catch (e) {
      SA.toast(`生成失败：${e.message}`, 'error');
    } finally {
      btn.disabled = false;
      btn.textContent = '生成';
    }
  },
};

/* ============================ 数据可视化 ============================ */
const Viz = {
  chart: null,
  dataset: null,
  profile: null,

  init() {
    document.getElementById('csvInput').onchange = (e) => this.upload(e.target.files[0]);
    document.getElementById('captionBtn').onclick = () => this.caption();
    document.getElementById('copyCode').onclick = () => {
      navigator.clipboard.writeText(document.getElementById('vizCode').textContent);
      SA.toast('已复制脚本');
    };
    window.addEventListener('resize', () => this.chart && this.chart.resize());
  },

  async upload(file) {
    if (!file) return;
    const fd = new FormData();
    fd.append('file', file);
    try {
      const data = await fetchJSON('/api/viz/upload', { method: 'POST', body: fd });
      this.dataset = data.dataset_id;
      this.profile = data.profile;
      this.renderControls();
      await this.renderChart();
      SA.toast(`已解析 ${data.profile.rows} 行数据`);
    } catch (e) {
      SA.toast(`CSV 解析失败：${e.message}`, 'error');
    }
  },

  renderControls() {
    const p = this.profile;
    const numeric = p.numeric_columns;
    const all = p.columns.map((c) => c.name);
    const box = document.getElementById('vizControls');
    box.innerHTML = `
      <select id="vizType">
        <option value="line">折线图</option><option value="bar">柱状图</option>
        <option value="area">面积图</option><option value="scatter">散点图</option>
        <option value="pie">饼图</option><option value="radar">雷达图</option>
      </select>
      <select id="vizX">${all.map((c) => `<option>${SA.esc(c)}</option>`).join('')}</select>
      <select id="vizY" multiple size="1" title="按住 Ctrl 多选数值列">
        ${numeric.map((c) => `<option ${c === numeric[0] ? 'selected' : ''}>${SA.esc(c)}</option>`).join('')}
      </select>
      <span class="hint">${p.rows} 行 · ${p.columns.length} 列 · 缺失值 ${p.columns.reduce((s, c) => s + c.missing, 0)}</span>`;
    ['vizType', 'vizX', 'vizY'].forEach((id) => {
      document.getElementById(id).onchange = () => this.renderChart();
    });
    const table = `<table class="profile-table"><thead><tr><th>列</th><th>类型</th><th>缺失</th></tr></thead>
      <tbody>${p.columns.map((c) => `<tr><td>${SA.esc(c.name)}</td><td>${SA.esc(c.dtype)}</td>
        <td>${c.missing}</td></tr>`).join('')}</tbody></table>`;
    box.insertAdjacentHTML('beforeend', table);
  },

  async renderChart() {
    if (!this.dataset) return;
    const type = document.getElementById('vizType').value;
    const x = document.getElementById('vizX').value;
    const y = [...document.getElementById('vizY').selectedOptions].map((o) => o.value);
    try {
      const res = await SA.post('/api/viz/chart',
        { dataset_id: this.dataset, chart_type: type, x, y });
      const el = document.getElementById('vizChart');
      el.innerHTML = '';
      if (!this.chart) this.chart = echarts.init(el);
      this.chart.clear();
      this.chart.setOption(res.option, true);
      document.getElementById('vizCode').textContent = res.code;
      this.lastReq = { chart_type: type, x, y: res.y };
    } catch (e) {
      SA.toast(`绘图失败：${e.message}`, 'error');
    }
  },

  async caption() {
    if (!this.dataset) { SA.toast('请先上传 CSV', 'warn'); return; }
    const out = document.getElementById('captionOut');
    out.innerHTML = '<span class="hint">正在提炼图注…</span>';
    try {
      const res = await SA.post('/api/viz/caption',
        { dataset_id: this.dataset, ...(this.lastReq || { chart_type: 'line' }) });
      out.innerHTML = SA.md(res.caption);
    } catch (e) { out.textContent = `生成失败：${e.message}`; }
  },

  resize() { if (this.chart) setTimeout(() => this.chart.resize(), 60); },
};

function downloadText(text, filename) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
