/* ============================================================
 * 业务视图：Agent 问答 / 引用图谱 / 学术写作 / 数据可视化
 * ============================================================ */
const Views = window.Views = {
  init() {
    Chat.init();
    Compare.init();
    Graph.init();
    Writing.init();
    Viz.init();
  },
  onView(name) {
    if (name === 'compare') Compare.ensure();
    if (name === 'graph') Graph.ensure();
    if (name === 'writing') Writing.loadRefs();
    if (name === 'viz') Viz.resize();
  },
};

/* ============================ 问答 ============================ */
const Chat = {
  history: [],
  sending: false,
  controller: null,
  stick: true,

  init() {
    const btn = document.getElementById('sendBtn');
    const input = document.getElementById('chatInput');
    btn.onclick = () => this.send(input.value);
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); this.send(input.value); return; }
      if (e.key === 'ArrowUp' && !input.value) {
        const last = [...this.history].reverse().find((h) => h.role === 'user');
        if (last) { e.preventDefault(); input.value = last.content; }
      }
    });
    document.querySelectorAll('#chatSuggest button').forEach((b) => {
      b.onclick = () => { input.value = b.textContent; this.send(b.textContent); };
    });
    document.getElementById('stopBtn').onclick = () => this.stop();
    document.getElementById('chatToBottom').onclick = () => this.toBottom(true);
    const log = document.getElementById('chatLog');
    log.addEventListener('scroll', () => {
      this.stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 80;
      document.getElementById('chatToBottom').classList.toggle('hidden', this.stick);
    });
    document.getElementById('scopeSelect').onchange = () => this.renderScopeHint();
    document.getElementById('agentMode').onchange = () => this.renderScopeHint();
    document.addEventListener('keydown', (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        SA.switchView('chat');
        input.focus();
      } else if (e.key === 'Escape' && this.sending) {
        this.stop();
      }
    });
  },

  renderScopeHint() {
    const sel = document.getElementById('scopeSelect');
    const hint = document.getElementById('chatHint');
    const paper = SA.state.papers.find((p) => p.id === sel.value);
    const agent = document.getElementById('agentMode').checked;
    const title = paper ? (paper.title.length > 22 ? `${paper.title.slice(0, 22)}…` : paper.title) : '';
    hint.textContent = paper
      ? `仅检索《${title}》`
      : (agent ? 'Agent 模式 · 混合检索 + 工具调用' : '混合检索 Dense + BM25');
    hint.title = paper ? paper.title : 'Enter 发送 · Shift+Enter 换行 · Ctrl/⌘+K 聚焦 · Esc 停止生成';
  },

  stop() {
    if (this.controller) this.controller.abort();
  },

  toBottom(force) {
    const log = document.getElementById('chatLog');
    if (force) this.stick = true;
    if (this.stick) log.scrollTop = log.scrollHeight;
    document.getElementById('chatToBottom').classList.toggle('hidden', this.stick);
  },

  async send(text) {
    text = (text || '').trim();
    if (!text) return;
    if (this.sending) { SA.toast('正在回答，可按 Esc 或点击停止', 'warn'); return; }
    this.sending = true;
    this.controller = new AbortController();
    document.getElementById('chatInput').value = '';
    document.getElementById('stopBtn').classList.remove('hidden');
    document.getElementById('sendBtn').disabled = true;
    const log = document.getElementById('chatLog');
    const empty = log.querySelector('.chat-empty');
    if (empty) empty.remove();

    this.addUser(log, text);
    this.toBottom(true);
    const bubble = this.addAssistant(log);
    const trace = bubble.querySelector('.trace');
    const traceBody = trace.querySelector('.trace-body');
    const content = bubble.querySelector('.content');
    const meta = bubble.querySelector('.meta-slot');
    let answer = '';
    let pending = false;
    let stopped = false;
    let sources = [];

    const flush = () => {
      if (!pending) return;
      pending = false;
      content.innerHTML = SA.md(answer);
      this.toBottom(false);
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
      ? { question: text, history: this.history, paper_id: scope || null }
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
      }, { signal: this.controller.signal });
    } catch (e) {
      if (e.name === 'AbortError') stopped = true;
      else answer += `\n\n> 请求失败：${e.message}`;
    }
    clearInterval(timer);
    pending = true;
    flush();
    if (stopped) {
      answer += answer ? '\n\n> 已停止生成。' : '> 已停止生成。';
      content.innerHTML = SA.md(answer);
    }
    trace.classList.remove('open');
    trace.querySelector('.spin')?.remove();
    trace.querySelector('.trace-label').textContent = stopped ? '已停止'
      : (trace.querySelectorAll('.trace-step').length ? '已完成工具调用' : '已完成');
    this.renderSources(meta, sources);
    this.renderActions(meta, answer, sources, text);
    this.history.push({ role: 'user', content: text });
    this.history.push({ role: 'assistant', content: answer.slice(0, 1500) });
    this.sending = false;
    this.controller = null;
    document.getElementById('stopBtn').classList.add('hidden');
    document.getElementById('sendBtn').disabled = false;
    this.toBottom(false);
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
          data-pid="${SA.esc(s.paper_id)}" data-page="${s.page}"
          data-bbox="${s.bbox ? SA.esc(JSON.stringify(s.bbox)) : ''}">
        <div class="sc-head"><span>[S${s.index}] ${SA.esc(s.title || '')}</span>
          <span class="chip">第 ${s.page} 页</span></div>
        <div class="sc-snip">${SA.esc(s.snippet || '')}</div>
      </div>`).join('')}</div>`);
    container.querySelectorAll('.source-card').forEach((el) => {
      el.onclick = () => openSource(el.dataset.pid, Number(el.dataset.page),
        el.dataset.bbox ? JSON.parse(el.dataset.bbox) : null);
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

  renderActions(container, answer, sources, question) {
    const div = document.createElement('div');
    div.className = 'msg-actions';
    div.innerHTML = `<button class="ghost-sm" data-act="copy">复制回答</button>
      <button class="ghost-sm" data-act="retry">重新回答</button>
      <span>${answer.length} 字 · ${(sources || []).length} 个来源</span>`;
    div.querySelector('[data-act="copy"]').onclick = async () => {
      try {
        await navigator.clipboard.writeText(answer);
        SA.toast('已复制回答');
      } catch (e) {
        SA.toast('复制失败，请手动选择文本', 'warn');
      }
    };
    div.querySelector('[data-act="retry"]').onclick = () => this.send(question);
    container.appendChild(div);
  },
};

async function openSource(pid, page, bbox) {
  const paper = SA.state.papers.find((p) => p.id === pid);
  if (!paper) { SA.toast('该文献不在库中', 'warn'); return; }
  SA.switchView('reader');
  SA.state.current = paper;
  try {
    await Reader.load(paper);
    Reader.goPage(page);
    if (bbox) Reader.highlight(bbox);
  } catch (e) { /* ignore */ }
}

/* ============================ 图谱 ============================ */
function cleanGraphTitle(node) {
  // 去掉误解析进标题的 arXiv 前缀 / 期刊卷期串；脏标题回退为文件名或 id
  let t = (node.shortTitle || node.title || node.filename || node.id || '').trim();
  t = t.replace(/^arXiv:\s*\S+/i, '').trim();
  t = t.replace(/^Journal of [^,，;；]{3,120}?\s*[\d()\-\s]*$/i, '').trim();
  if (!t || /^Journal of\b/i.test(t) || /^Proceedings of\b/i.test(t) || t.length < 2) {
    t = (node.filename || node.id || '').replace(/\.pdf$/i, '');
  }
  return t;
}

function normalizeCommunity(v) {
  if (v === null || v === undefined || v === '') return 0;
  const n = Number(v);
  return Number.isFinite(n) ? n : 0;
}

const Graph = {
  chart: null,
  loaded: false,
  data: null,
  externalLimit: 12,
  COLORS: ['#2563eb', '#0d9488', '#c2410c', '#7c3aed', '#b91c1c', '#0369a1', '#65a30d', '#db2777'],

  init() {
    document.getElementById('graphRefresh').onclick = () => this.load(true);
    document.getElementById('surveyBtn').onclick = () => this.survey();
    document.getElementById('futureBtn').onclick = () => this.future();
    window.expandGraphExternal = () => {
      Graph.externalLimit = Infinity;
      if (Graph.data) Graph.render(Graph.data);
    };
    window.collapseGraphExternal = () => {
      Graph.externalLimit = 12;
      if (Graph.data) Graph.render(Graph.data);
    };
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
    this.data = data;
    const el = document.getElementById('graphChart');
    if (!data.nodes.length) {
      if (this.chart) { this.chart.dispose(); this.chart = null; }
      el.innerHTML = '<div class="empty-mini" style="padding-top:120px">文献库为空，请先上传论文</div>';
      return;
    }
    // 外部节点默认只显示 Top 12（按被库内引用次数排序），避免作者串铺满画布
    const externalAll = data.nodes.filter((n) => n.external)
      .sort((a, b) => (b.in_citations || 0) - (a.in_citations || 0));
    const limit = this.externalLimit === Infinity
      ? externalAll.length
      : (Number.isFinite(this.externalLimit) ? this.externalLimit : 12);
    const libraryNodes = data.nodes.filter((n) => !n.external);
    const external = externalAll.slice(0, limit);
    const shown = libraryNodes.concat(external);
    const shownIds = new Set(shown.map((n) => n.id));
    document.getElementById('graphChip').textContent =
      `${libraryNodes.length} 篇 · ${external.length}/${externalAll.length} 外部 · ${data.links.length} 边`;
    if (!el.querySelector('canvas')) el.innerHTML = '';
    if (!this.chart) this.chart = echarts.init(el);
    // 社区 -> 颜色：按排序后的社区序号分配，图例复用同一份映射，避免“图例五色、画布一色”
    const communityIds = [...new Set(libraryNodes.map((n) => normalizeCommunity(n.community)))]
      .sort((a, b) => a - b);
    const communityColorMap = new Map();
    communityIds.forEach((cid, idx) => {
      communityColorMap.set(cid, Graph.COLORS[idx % Graph.COLORS.length]);
    });
    this.communityColorMap = communityColorMap;
    const maxPr = Math.max(...libraryNodes.map((n) => n.pagerank || 0), 0.0001);
    const topPr = libraryNodes.slice().sort((a, b) => (b.pagerank || 0) - (a.pagerank || 0))[0];
    const nodes = shown.map((n) => {
      const ext = !!n.external;
      const title = cleanGraphTitle(n);
      const isTop = !ext && topPr && n.id === topPr.id;
      return {
        id: n.id,
        name: title.length > 20 ? `${title.slice(0, 20)}…` : title,
        fullTitle: title,
        value: n.pagerank,
        symbolSize: ext ? 7 : 26 + ((n.pagerank || 0) / maxPr) * 26,
        itemStyle: ext ? {
          color: '#cbd5e1', borderColor: '#94a3b8', borderWidth: 1, borderType: 'dashed', opacity: 1,
        } : {
          color: communityColorMap.get(normalizeCommunity(n.community)) || '#64748b',
          borderColor: isTop ? '#111827' : '#ffffff',
          borderWidth: isTop ? 2.2 : 1,
          opacity: 1,
        },
        label: { show: !ext },
        meta: n,
      };
    });
    const links = data.links
      .filter((l) => shownIds.has(l.source) && shownIds.has(l.target))
      .map((l) => ({
        source: l.source,
        target: l.target,
        lineStyle: {
          color: l.kind === 'semantic' ? '#cbd5e1' : '#94a3b8',
          type: l.kind === 'semantic' ? 'dashed' : 'solid',
          width: l.kind === 'semantic' ? 1 : 1.2,
          curveness: 0.12,
          opacity: 0.75,
        },
        kind: l.kind,
        evidence: l.evidence,
      }));
    this.chart.setOption({
      backgroundColor: 'transparent',
      animationDurationUpdate: 300,
      tooltip: {
        confine: true,
        formatter: (p) => {
          if (p.dataType === 'edge') return `引用关系：${SA.esc(p.data.evidence || '')}`;
          const m = p.data.meta || {};
          if (m.external) {
            return `<b>${SA.esc(cleanGraphTitle(m))}</b><br/>
              外部引用文献（未入库）<br/>
              被库内 ${m.in_citations} 篇论文引用${m.year ? ` · ${m.year}` : ''}<br/>
              ${m.paper_id ? '库中存在历史版本，点击可打开' : m.arxiv_id ? '点击可下载入库' : '无 arXiv 编号'}`;
          }
          return `<b>${SA.esc(cleanGraphTitle(m))}</b><br/>
            年份：${m.year || '未知'} · 角色：${roleName(m.role)}<br/>
            PageRank：${m.pagerank} · 被引 ${m.in_citations} · 出引 ${m.out_citations}<br/>
            介数中心性：${m.betweenness}`;
        },
      },
      legend: { show: false },
      series: [{
        type: 'graph', layout: 'force', roam: true, draggable: true,
        top: 24, bottom: 78, left: 12, right: 12,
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
      if (p.dataType !== 'node' || !p.data.meta) return;
      const n = p.data.meta;
      if (!n.external) { openSource(n.id, 1); return; }
      if (n.paper_id) {
        SA.toast('该文献在库中为历史版本，已为你打开');
        openSource(n.paper_id, 1);
        return;
      }
      if (!n.arxiv_id) {
        SA.toast('该条目没有 arXiv 编号，可下载 PDF 后手动上传入库', 'warn');
        return;
      }
      SA.modal({
        title: '外部引用文献',
        body: `<p style="margin-top:0"><b>${SA.esc(n.title)}</b></p>
          <p class="hint">该文献被库内 ${n.in_citations} 篇论文引用，但尚未入库。
          可从 arXiv 下载并建立索引，入库后图谱会自动建立真实引用边。</p>`,
        buttons: [
          { label: '下载入库', cls: 'primary', onClick: async ({ close }) => {
            close();
            await SA.ingestArxiv(n.arxiv_id);
            Graph.load(true);
          } },
          { label: '关闭' },
        ],
      });
    });
    this.renderSide(data);
  },

  renderSide(data) {
    const st = data.stats || {};
    document.getElementById('graphStats').innerHTML = [
      ['论文', st.papers], ['外部节点', st.external_nodes], ['引用边', st.citation_edges],
      ['语义边', st.semantic_edges], ['库外引用', st.external_refs],
      ['匹配引用', `${st.matched_refs}/${st.total_refs}`],
      ['社区', st.communities], ['密度', st.density],
      ['总库', st.total_papers], ['归档', st.archived_papers],
    ].map(([k, v]) => `<div class="stat-cell"><b>${v}</b><span>${k}</span></div>`).join('');

    const note = document.getElementById('graphStatsNote');
    if (note) {
      const total = st.total_papers ?? 0;
      const archived = st.archived_papers ?? 0;
      note.textContent =
        `总库 ${total} 篇 = ${st.papers ?? 0} 篇最新就绪 + ${archived} 篇历史归档；`
        + `${st.total_refs ?? 0} 条参考文献中 ${st.matched_refs ?? 0} 条匹配库内，`
        + `其余 ${st.external_refs ?? 0} 条按被引聚合为 ${st.external_nodes ?? 0} 个外部节点（上限 30），`
        + '不是解析丢失。图谱默认只显示 Top 12 外部节点，可点「展开全部外部节点」查看。';
    }

    const top = data.nodes.filter((n) => !n.external).slice(0, 6);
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

    const commHtml = [...(this.communityColorMap || new Map()).entries()].map(([cid, color]) =>
      `<span><i style="background:${color}"></i>社区 ${cid + 1}</span>`).join('');
    document.getElementById('graphLegend').innerHTML = `
      <span><i style="background:#0f172a"></i>基石论文（PageRank 最高）</span>
      <span><i style="background:#e2e8f0;border:1px dashed #94a3b8"></i>外部引用（未入库，可点击入库）</span>
      <span><i style="background:#94a3b8"></i>引用边（实线）</span>
      <span><i style="background:#cbd5e1"></i>语义亲缘（虚线）</span>
      <span>节点大小 ∝ PageRank / 被引次数</span>${commHtml}`;
  },

  async survey() {
    const out = document.getElementById('surveyOut');
    out.innerHTML = '<span class="hint">正在结合图谱结构撰写综述…</span>';
    let text = '';
    let guardHtml = '';
    try {
      await SA.stream('/api/graph/survey', {}, (ev) => {
        if (ev.type === 'token') { text += ev.text; out.innerHTML = SA.md(text); }
        if (ev.type === 'guard' && ev.issues) {
          guardHtml = ev.issues.map((i) => `<div class="hint">${SA.esc(i.message)}</div>`).join('');
        }
        if (ev.type === 'done' && ev.answer) {
          // 用清理后的终稿覆盖流式残留，避免越界 [n] 停留在屏幕上
          text = ev.answer;
          out.innerHTML = SA.md(text) + guardHtml;
        }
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
            <div class="idea-meta">来源：${SA.esc(ev.idea.paper_title || '')} · ${SA.esc(ev.idea.year || '')}${ev.idea.page ? ` · 第 ${ev.idea.page} 页` : ''}</div>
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
  seminal: '基石论文', core: '核心文献', bridge: '桥梁节点', derivative: '衍生论文',
  isolated: '孤立节点', external: '外部引用',
}[r] || r);
const judgeName = (s) => ({ solved: '已被解决', partial: '部分解决', open: '仍开放' }[s] || s);

/* ============================ 写作 ============================ */
const Writing = {
  init() {
    document.getElementById('outlineBtn').onclick = () => this.outline();
    document.getElementById('draftBtn').onclick = () => this.draft();
    document.querySelectorAll('#draftActions [data-export]').forEach((b) => {
      b.onclick = () => this.exportDraft(b.dataset.export);
    });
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
        if (ev.type === 'guard') chip.textContent = ev.message;
        if (ev.type === 'done' && ev.answer) {
          text = ev.answer;
          out.innerHTML = SA.md(text);
          this.linkCitations(out);
          chip.textContent = '已完成';
        }
        if (ev.type === 'error') { out.innerHTML = `<span class="hint">${SA.esc(ev.message)}</span>`; }
      });
      if (!chip.textContent.startsWith('引用')) chip.textContent = '已完成';
      this.linkCitations(out);
    } catch (e) {
      out.innerHTML = `<span class="hint">生成失败：${SA.esc(e.message)}</span>`;
      chip.textContent = '失败';
    }
  },

  async draft() {
    const topic = document.getElementById('topicInput').value.trim();
    if (!topic) { SA.toast('请输入研究主题', 'warn'); return; }
    const out = document.getElementById('outlineOut');
    const chip = document.getElementById('outlineChip');
    chip.textContent = '生成中…';
    chip.style.background = '';
    chip.style.color = '';
    out.innerHTML = '';
    document.getElementById('draftActions').classList.add('hidden');
    this.markdown = '';
    this.topic = topic;
    try {
      await SA.stream('/api/writing/draft', { topic }, (ev) => {
        if (ev.type === 'token') {
          this.markdown += ev.text;
          out.innerHTML = SA.md(this.markdown);
          out.scrollTop = out.scrollHeight;
        } else if (ev.type === 'status') {
          chip.textContent = ev.message;
        } else if (ev.type === 'refs') {
          this.applyCitationCheck(ev);
        } else if (ev.type === 'guard') {
          chip.textContent = ev.message;
          chip.style.background = ev.removed ? 'var(--danger-soft)' : 'var(--teal-soft)';
          chip.style.color = ev.removed ? 'var(--danger)' : 'var(--teal)';
        } else if (ev.type === 'done') {
          this.markdown = ev.answer;
          out.innerHTML = SA.md(this.markdown);
          this.linkCitations(out);
          document.getElementById('draftActions').classList.remove('hidden');
          chip.textContent = `草稿完成 · 正文引用 ${(ev.citations || []).length} 条`;
          chip.style.background = 'var(--teal-soft)';
          chip.style.color = 'var(--teal)';
        } else if (ev.type === 'error') {
          out.innerHTML = `<span class="hint">${SA.esc(ev.message)}</span>`;
          chip.textContent = '失败';
        }
      });
    } catch (e) {
      out.innerHTML = `<span class="hint">生成失败：${SA.esc(e.message)}</span>`;
      chip.textContent = '失败';
    }
  },

  linkCitations(root) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) nodes.push(walker.currentNode);
    nodes.forEach((n) => {
      if (!/\[\d+\]/.test(n.nodeValue)) return;
      const span = document.createElement('span');
      span.innerHTML = SA.esc(n.nodeValue).replace(/\[(\d+)\]/g,
        '<a class="ref-cite" data-idx="$1">[$1]</a>');
      n.parentNode.replaceChild(span, n);
    });
    root.querySelectorAll('.ref-cite').forEach((a) => {
      a.onclick = () => {
        const line = document.querySelector(`#outlineRefs .ref-line[data-idx="${a.dataset.idx}"]`);
        if (!line) return;
        line.scrollIntoView({ block: 'center' });
        line.classList.add('flash');
        setTimeout(() => line.classList.remove('flash'), 1200);
      };
    });
  },

  async exportDraft(fmt) {
    if (!this.markdown) { SA.toast('请先生成草稿', 'warn'); return; }
    try {
      const resp = await fetch('/api/writing/export', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topic: this.topic || '', markdown: this.markdown, format: fmt }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const blob = await resp.blob();
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `draft.${fmt === 'md' ? 'md' : fmt}`;
      a.click();
      URL.revokeObjectURL(a.href);
      SA.toast('已导出');
    } catch (e) {
      SA.toast(`导出失败：${e.message}`, 'error');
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
      } else if (kind === 'graphviz') {
        preview.innerHTML = renderDotPreview(res.code);
      } else {
        preview.innerHTML = '<div class="hint">该格式提供可复制/下载的脚本，请在对应工具链中渲染。</div>';
      }
    } catch (e) {
      SA.toast(`生成失败：${e.message}`, 'error');
    } finally {
      btn.disabled = false;
      btn.textContent = '生成';
    }
  },
};

function renderDotPreview(code) {
  const nodes = new Map();
  const edges = [];
  const horizontal = /rankdir\s*=\s*LR/i.test(code);
  const body = code.replace(/^\s*(di)?graph[^{]*\{/i, '').replace(/\}\s*$/, '');
  const clean = (s) => s.trim().replace(/^"|"$/g, '').trim();
  body.split(';').forEach((stmt) => {
    const s = stmt.trim();
    if (!s || /^(rankdir|node|edge|graph|subgraph)\b/i.test(s)) return;
    const em = s.match(/^(.+?)\s*->\s*(.+?)(?:\s*\[(.*)\])?$/);
    if (em) {
      const a = clean(em[1]);
      const b = clean(em[2]);
      if (!a || !b) return;
      edges.push([a, b]);
      [a, b].forEach((id) => { if (!nodes.has(id)) nodes.set(id, id); });
      return;
    }
    const nm = s.match(/^(.+?)\s*\[(.*)\]$/);
    if (nm) {
      const id = clean(nm[1]);
      const lm = nm[2].match(/label\s*=\s*"([^"]*)"/);
      nodes.set(id, lm ? lm[1] : id);
    }
  });
  if (!nodes.size) return '<div class="hint">DOT 解析失败，可复制脚本到 Graphviz 渲染</div>';
  const layer = new Map([...nodes.keys()].map((k) => [k, 0]));
  for (let i = 0; i < 100; i += 1) {
    let changed = false;
    edges.forEach(([a, b]) => {
      const v = (layer.get(a) || 0) + 1;
      if ((layer.get(b) || 0) < v) { layer.set(b, v); changed = true; }
    });
    if (!changed) break;
  }
  const groups = new Map();
  [...nodes.keys()].forEach((k) => {
    const l = layer.get(k) || 0;
    groups.set(l, [...(groups.get(l) || []), k]);
  });
  const layers = [...groups.keys()].sort((a, b) => a - b);
  const maxCount = Math.max(...layers.map((l) => groups.get(l).length));
  const BW = 158; const BH = 40; const GX = 56; const GY = 24;
  const pos = new Map();
  groups.forEach((ids, l) => {
    ids.forEach((id, i) => {
      const x = horizontal ? 20 + l * (BW + GX)
        : 20 + ((maxCount - ids.length) * (BW + GX)) / 2 + i * (BW + GX);
      const y = horizontal ? 20 + ((maxCount - ids.length) * (BH + GY)) / 2 + i * (BH + GY)
        : 20 + l * (BH + GY);
      pos.set(id, { x, y });
    });
  });
  const W = horizontal ? 40 + layers.length * (BW + GX) : 40 + maxCount * (BW + GX);
  const H = horizontal ? 40 + maxCount * (BH + GY) : 40 + layers.length * (BH + GY);
  const paths = edges.map(([a, b]) => {
    const p = pos.get(a); const q = pos.get(b);
    if (!p || !q) return '';
    const x1 = horizontal ? p.x + BW : p.x + BW / 2;
    const y1 = horizontal ? p.y + BH / 2 : p.y + BH;
    const x2 = horizontal ? q.x : q.x + BW / 2;
    const y2 = horizontal ? q.y + BH / 2 : q.y;
    return `<path d="M${x1},${y1} L${x2},${y2}" stroke="#94a3b8" stroke-width="1.4"
      marker-end="url(#dot-arrow)" fill="none"/>`;
  }).join('');
  const boxes = [...nodes.entries()].map(([id, label]) => {
    const p = pos.get(id);
    const text = label.length > 16 ? `${label.slice(0, 16)}…` : label;
    return `<g><rect x="${p.x}" y="${p.y}" width="${BW}" height="${BH}" rx="7"
      fill="#eff6ff" stroke="#93c5fd"/>
      <text x="${p.x + BW / 2}" y="${p.y + BH / 2 + 4}" text-anchor="middle"
      font-size="12" fill="#1e293b">${SA.esc(text)}</text></g>`;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" width="100%" style="max-height:340px">
    <defs><marker id="dot-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4"
      orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#94a3b8"/></marker></defs>
    ${paths}${boxes}</svg>`;
}

/* ============================ 数据可视化 ============================ */const Viz = {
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
    if (!this._resizeBound) {
      this._resizeBound = true;
      window.addEventListener('resize', () => this.chart && this.chart.resize());
    }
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
      document.getElementById(id).onchange = () => {
        // 图表类型或 X 轴变化时重建 Y 选项（雷达图自动选 2~3 个数值列）
        if (id === 'vizX' || id === 'vizType') this.syncYOptions();
        this.renderChart();
      };
    });
    const table = `<table class="profile-table"><thead><tr><th>列</th><th>类型</th><th>缺失</th></tr></thead>
      <tbody>${p.columns.map((c) => `<tr><td>${SA.esc(c.name)}</td><td>${SA.esc(c.dtype)}</td>
        <td>${c.missing}</td></tr>`).join('')}</tbody></table>`;
    box.insertAdjacentHTML('beforeend', table);
  },

  syncYOptions() {
    const p = this.profile;
    if (!p) return;
    const type = document.getElementById('vizType').value;
    const x = document.getElementById('vizX').value;
    const sel = document.getElementById('vizY');
    const keep = new Set([...sel.selectedOptions].map((o) => o.value).filter((c) => c !== x));
    const numeric = p.numeric_columns.filter((c) => c !== x);
    const all = p.columns.map((c) => c.name).filter((c) => c !== x);
    const chosen = numeric.length ? numeric : all;

    // 按图表类型决定默认选中列：雷达图至少 2 个数值列、饼图单列、其余 2 列
    let selected;
    if (type === 'radar') {
      selected = [...keep].filter((c) => numeric.includes(c));
      if (selected.length < 2) selected = numeric.slice(0, Math.min(3, numeric.length));
    } else if (type === 'pie') {
      selected = (keep.size ? [...keep] : numeric).slice(0, 1);
    } else {
      selected = keep.size ? [...keep] : (numeric.length ? numeric.slice(0, 2) : all.slice(0, 1));
    }
    const selSet = new Set(selected);
    sel.innerHTML = chosen.map((c) =>
      `<option ${selSet.has(c) ? 'selected' : ''}>${SA.esc(c)}</option>`).join('');
  },

  async renderChart() {
    if (!this.dataset) return;
    const type = document.getElementById('vizType').value;
    const x = document.getElementById('vizX').value;
    const y = [...document.getElementById('vizY').selectedOptions]
      .map((o) => o.value).filter((c) => c !== x);
    const numeric = (this.profile && this.profile.numeric_columns || []).filter((c) => c !== x);
    if (type === 'radar' && numeric.length < 2) {
      SA.toast('雷达图至少需要 2 个数值指标列', 'warn');
      return;
    }
    // 切图时先清空旧图注，避免把上一张图的说明留在页面上
    document.getElementById('captionOut').innerHTML =
      '<span class="hint">已切换图表，点击「生成图注」获取当前图的说明。</span>';
    try {
      const res = await SA.post('/api/viz/chart',
        { dataset_id: this.dataset, chart_type: type, x, y });
      const el = document.getElementById('vizChart');
      if (!this.chart) this.chart = echarts.init(el);
      else this.chart.clear();
      this.chart.setOption(res.option, true);
      this.chart.resize();
      document.getElementById('vizCode').textContent = res.code;
      this.lastReq = { chart_type: type, x: res.x, y: res.y };
    } catch (e) {
      // 后端会返回 400（如“请选择与横轴不同的 Y 轴指标列”），直接展示原因
      SA.toast(`绘图失败：${e.message}`, 'error');
    }
  },

  async caption() {
    if (!this.dataset) { SA.toast('请先上传 CSV', 'warn'); return; }
    const out = document.getElementById('captionOut');
    const btn = document.getElementById('captionBtn');
    out.innerHTML = '<span class="hint">图注生成中…</span>';
    btn.disabled = true;
    try {
      const res = await SA.post('/api/viz/caption',
        { dataset_id: this.dataset, ...(this.lastReq || { chart_type: 'line' }) });
      out.textContent = (res.caption || '').trim() || '图注为空';
    } catch (e) {
      out.textContent = '图注生成失败，请重试';
      SA.toast(e.message, 'error');
    } finally {
      btn.disabled = false;
    }
  },

  resize() { if (this.chart) setTimeout(() => this.chart.resize(), 60); },
};

/* ============================ 实验对比 ============================ */
const Compare = {
  data: null,
  busy: false,

  init() {
    document.getElementById('compareExtract').onclick = () => this.extract(false);
    document.getElementById('compareRefresh').onclick = () => this.extract(true);
    document.getElementById('compareExport').onclick = () => this.exportCSV();
  },

  ensure() { if (!this.data) this.load(); },

  async load() {
    try {
      this.data = await SA.get('/api/experiments/compare');
      this.render();
    } catch (e) {
      document.getElementById('compareWrap').innerHTML =
        `<div class="empty-mini">对比表加载失败：${SA.esc(e.message)}</div>`;
    }
  },

  setProgress(msg, done = false) {
    const prog = document.getElementById('compareProgress');
    if (!prog) return;
    if (!msg) {
      prog.classList.add('hidden');
      prog.innerHTML = '';
      return;
    }
    prog.classList.remove('hidden');
    prog.dataset.done = done ? '1' : '0';
    prog.innerHTML = `<div class="hint">${SA.esc(msg)}</div>`;
  },

  async extract(force) {
    if (this.busy) { SA.toast('抽取进行中，请稍候', 'warn'); return; }
    this.busy = true;
    if (!this.data) await this.load();
    const prog = document.getElementById('compareProgress');
    const btns = ['compareExtract', 'compareRefresh'].map((id) => document.getElementById(id));
    btns.forEach((b) => { b.disabled = true; });
    this.setProgress('准备抽取…');
    const errors = [];
    try {
      await SA.stream('/api/experiments/extract', { force: !!force }, (ev) => {
        if (ev.type === 'status') {
          this.setProgress(ev.message);
        } else if (ev.type === 'paper') {
          this.upsert(ev.row);
          this.render();
        } else if (ev.type === 'error') {
          errors.push(ev.message);
          SA.toast(`抽取失败：${ev.message}`, 'error');
        }
      });
      // 结束后收敛状态：先给出结果，再自动隐藏，避免“正在抽取《…》”长期残留
      if (errors.length) {
        this.setProgress(`抽取完成，${errors.length} 篇失败`, true);
        prog.classList.remove('hidden');
        prog.innerHTML = `<div class="hint">抽取完成，${errors.length} 篇失败</div>`
          + errors.map((m) => `<div class="hint err">${SA.esc(m)}</div>`).join('');
      } else {
        this.setProgress('抽取完成', true);
        setTimeout(() => { if (prog.dataset.done === '1') this.setProgress(''); }, 1500);
      }
      await this.load();
    } catch (e) {
      this.setProgress(`抽取失败：${e.message}`, true);
      SA.toast(`抽取失败：${e.message}`, 'error');
    } finally {
      this.busy = false;
      btns.forEach((b) => { b.disabled = false; });
    }
  },

  upsert(row) {
    if (!this.data || !row) return;
    const i = this.data.rows.findIndex((r) => r.paper_id === row.paper_id);
    if (i >= 0) this.data.rows[i] = row;
    else this.data.rows.push(row);
  },

  render() {
    const wrap = document.getElementById('compareWrap');
    const chip = document.getElementById('compareChip');
    const d = this.data;
    if (!d || !d.rows.length) {
      wrap.innerHTML = '<div class="empty-mini">文献库中没有已就绪的文献</div>';
      chip.textContent = '0 篇';
      return;
    }
    const st = d.stats || {};
    chip.textContent = `${st.extracted || 0}/${st.papers || d.rows.length} 篇已抽取`
      + (st.stale ? ` · ${st.stale} 篇待更新` : '');
    const cols = d.columns;
    const head = `<thead><tr><th class="cmp-paper">论文</th>
      ${cols.map((c) => `<th title="${SA.esc(c.hint || '')}">${SA.esc(c.label)}</th>`).join('')}</tr></thead>`;
    const body = d.rows.map((r) => {
      const badges = [];
      badges.push(r.cached ? '<span class="pc-badge ok">已抽取</span>' : '<span class="pc-badge">待抽取</span>');
      if (r.stale) badges.push('<span class="pc-badge warn">索引已更新</span>');
      const author = (r.authors || '').split(/[,，]/)[0];
      const meta = [author, r.year, r.pages ? `${r.pages} 页` : ''].filter(Boolean).join(' · ');
      const headCell = `<td class="cmp-paper">
        <div class="cmp-title" data-pid="${r.paper_id}" title="${SA.esc(r.title)}">${SA.esc(r.title)}</div>
        <div class="cmp-meta">${SA.esc(meta)}</div>
        <div class="cmp-badges">${badges.join('')}</div>
        ${r.updated_at ? `<div class="cmp-meta">${SA.esc(String(r.updated_at).slice(0, 16))}</div>` : ''}
      </td>`;
      const cells = cols.map((c) => this.cell(r, c.key)).join('');
      return `<tr>${headCell}${cells}</tr>`;
    }).join('');
    wrap.innerHTML = `<table class="compare-table">${head}<tbody>${body}</tbody></table>`;
    wrap.querySelectorAll('.cmp-title').forEach((el) => {
      el.onclick = () => openSource(el.dataset.pid, 1);
    });
    wrap.querySelectorAll('.cmp-page[data-page]').forEach((el) => {
      el.onclick = () => openSource(el.dataset.pid, Number(el.dataset.page));
    });
  },

  cell(row, key) {
    if (!row.cached) return '<td class="cmp-cell pending">待抽取</td>';
    const c = (row.cells || {})[key];
    if (!c || !c.value) return '<td class="cmp-cell empty">未提及</td>';
    const quote = c.quote
      ? `<div class="cmp-quote" title="${SA.esc(c.quote)}">“${SA.esc(c.quote)}”</div>`
      : '';
    const page = c.page
      ? `<button class="cmp-page" data-pid="${row.paper_id}" data-page="${c.page}">P${c.page}</button>`
      : '<span class="cmp-page missing">无定位</span>';
    const warn = c.verified ? '' : '<span class="cmp-warn" title="原文片段未能在该页逐字命中，请人工核对">未核验</span>';
    return `<td class="cmp-cell">
      <div class="cmp-value">${SA.esc(c.value)}</div>${quote}
      <div class="cmp-foot">${page}${warn}</div></td>`;
  },

  exportCSV() {
    const d = this.data;
    if (!d || !d.rows.length) { SA.toast('暂无可导出的数据', 'warn'); return; }
    const q = (s) => `"${String(s == null ? '' : s).replace(/"/g, '""')}"`;
    const lines = [['论文', '作者', '年份', ...d.columns.map((c) => c.label)].map(q).join(',')];
    d.rows.forEach((r) => {
      const cells = d.columns.map((c) => {
        const v = (r.cells || {})[c.key];
        if (!v || !v.value) return '未提及';
        return v.page ? `${v.value}（P${v.page}）` : v.value;
      });
      lines.push([r.title, r.authors, r.year, ...cells].map(q).join(','));
    });
    downloadText('\ufeff' + lines.join('\r\n'), 'experiment_compare.csv');
    SA.toast('已导出 CSV');
  },
};

function downloadText(text, filename) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/plain;charset=utf-8' }));
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
