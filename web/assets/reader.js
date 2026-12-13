/* ============================================================
 * 阅读器：PDF.js 渲染 + 文本层 + 目录 / 翻译 / 双向引用跳转 / 双语对照
 * ============================================================ */
const Reader = window.Reader = {
  paper: null,
  pdf: null,
  page: 1,
  pages: 1,
  scale: 1.2,
  zoom: 1.2,
  fit: true,
  dual: false,
  refs: [],
  toc: [],
  textCache: {},
  trCache: {},
  reading: false,
  _token: 0,
  _sel: '',
  _dualGuard: false,

  async load(paper) {
    this.paper = paper;
    this.refs = [];
    this.textCache = {};
    document.getElementById('readerEmpty').classList.add('hidden');
    document.getElementById('readerBody').classList.remove('hidden');
    this.renderHeader(paper);

    try {
      const detail = await SA.get(`/api/papers/${paper.id}`);
      this.refs = detail.refs || [];
      this.toc = detail.toc || [];
      this.renderToc();
      this.renderRefs();
      this.renderMeta(detail);
    } catch (e) {
      SA.toast(`加载文献详情失败：${e.message}`, 'error');
    }

    try {
      const task = pdfjsLib.getDocument(`/api/papers/${paper.id}/file`);
      this.pdf = await task.promise;
      this.pages = this.pdf.numPages;
      document.getElementById('pageTotal').textContent = `/ ${this.pages}`;
      document.getElementById('pageInput').max = this.pages;
      this.page = 1;
      if (this.dual) this.renderDual();
      else await this.renderPage();
    } catch (e) {
      SA.toast(`PDF 渲染失败：${e.message}`, 'error');
    }
  },

  renderHeader(p) {
    document.getElementById('readerTitle').textContent = p.title || p.filename;
    const bits = [];
    if (p.authors) bits.push(p.authors.split(',')[0] + (p.authors.includes(',') ? ' 等' : ''));
    if (p.year) bits.push(p.year);
    if (p.pages) bits.push(`${p.pages} 页`);
    if (p.arxiv_id) bits.push(`arXiv:${p.arxiv_id}`);
    if (p.is_scanned) bits.push(p.ocr_engine ? `扫描件·${p.ocr_engine}` : '扫描件·未OCR');
    document.getElementById('readerSub').textContent = bits.join(' · ');
  },

  refreshMeta(p) {
    if (!this.paper || this.paper.id !== p.id) return;
    this.paper = p;
    this.renderHeader(p);
    this.renderMeta({ ...p, refs: this.refs });
  },

  async renderPage() {
    if (!this.pdf) return;
    const token = ++this._token;
    const pdfScroll = document.getElementById('pdfScroll');
    try {
      const page = await this.pdf.getPage(this.page);
      const base = page.getViewport({ scale: 1 });
      const avail = Math.max(pdfScroll.clientWidth - 40, 320);
      const scale = this.fit ? Math.min(avail / base.width, 2.6) : this.zoom;
      this.scale = scale;
      const viewport = page.getViewport({ scale });
      const canvas = document.getElementById('pdfCanvas');
      const ctx = canvas.getContext('2d');
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(viewport.width * dpr);
      canvas.height = Math.floor(viewport.height * dpr);
      canvas.style.width = `${viewport.width}px`;
      canvas.style.height = `${viewport.height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      await page.render({ canvasContext: ctx, viewport }).promise;
      if (token !== this._token) return;

      const layer = document.getElementById('textLayer');
      layer.style.width = `${viewport.width}px`;
      layer.style.height = `${viewport.height}px`;
      layer.style.setProperty('--scale-factor', viewport.scale);
      layer.innerHTML = '';
      const content = await page.getTextContent();
      try {
        await pdfjsLib.renderTextLayer({
          textContentSource: content, container: layer, viewport, textDivs: [],
        }).promise;
      } catch (err) {
        await pdfjsLib.renderTextLayer({
          textContent: content, container: layer, viewport, textDivs: [],
        }).promise;
      }
      this.decorateCitations();

      document.getElementById('pageInput').value = this.page;
      document.getElementById('zoomLabel').textContent = `${Math.round(scale * 100 / 1.2)}%`;
      const rail = document.getElementById('pageRail');
      if (rail.firstElementChild) {
        rail.firstElementChild.style.width = `${(this.page / this.pages) * 100}%`;
      }
      this.textCache[this.page] = (content.items || []).map((i) => i.str).join(' ');
      if (!this.dual) pdfScroll.scrollTop = 0;
    } catch (e) {
      console.error(e);
    }
  },

  decorateCitations() {
    const layer = document.getElementById('textLayer');
    layer.querySelectorAll('span').forEach((span) => {
      const text = span.textContent || '';
      const m = text.match(/\[\s*(\d{1,3})\s*(?:[-,–]\s*\d{1,3}\s*)*\]/);
      if (!m) return;
      span.classList.add('cite');
      span.title = '跳转到参考文献条目';
      span.onclick = (e) => {
        e.stopPropagation();
        this.jumpToRef(Number(m[1]));
      };
    });
  },

  goPage(n) {
    n = Math.max(1, Math.min(this.pages || 1, Number(n) || 1));
    if (n === this.page) return;
    this.page = n;
    if (this.dual) this.scrollDualTo(n);
    else this.renderPage();
  },

  /* ---------------- 目录 / 引用 / 元数据 ---------------- */
  renderToc() {
    const box = document.getElementById('sideToc');
    if (!this.toc.length) {
      box.innerHTML = '<div class="empty-mini">该 PDF 无内嵌目录，也未识别到标题层级</div>';
      return;
    }
    box.innerHTML = this.toc.map((t, i) => `
      <button class="toc-item l${Math.min(t.level || 1, 3)}" data-page="${t.page}" data-i="${i}">
        ${SA.esc(t.title)}<span class="toc-page">P${t.page}</span>
      </button>`).join('');
    box.querySelectorAll('.toc-item').forEach((b) => {
      b.onclick = () => {
        if (this.dual) { this.scrollDualTo(Number(b.dataset.page)); }
        else this.goPage(Number(b.dataset.page));
      };
    });
  },

  renderRefs() {
    const box = document.getElementById('sideRefs');
    if (!this.refs.length) {
      box.innerHTML = '<div class="empty-mini">未识别到参考文献列表</div>';
      return;
    }
    box.innerHTML = `<div class="hint" style="margin-bottom:8px">共 ${this.refs.length} 条 · 点击条目可定位正文引用</div>` +
      this.refs.map((r, i) => `
        <div class="ref-item ${r.matched_paper_id ? 'match' : ''}" data-ref="${i + 1}">
          <span class="ref-num">[${i + 1}]</span>${SA.esc((r.title || r.raw || '').slice(0, 180))}
          <div class="hint">${r.matched_paper_id ? '✓ 库内已匹配' : ''} P${r.page || '?'}</div>
        </div>`).join('');
    box.querySelectorAll('.ref-item').forEach((el) => {
      el.onclick = () => this.locateCitation(Number(el.dataset.ref));
    });
  },

  jumpToRef(n) {
    this.switchSideTab('refs');
    const el = document.querySelector(`#sideRefs .ref-item[data-ref="${n}"]`);
    if (!el) { SA.toast(`未找到参考文献 [${n}]`, 'warn'); return; }
    el.scrollIntoView({ block: 'center', behavior: 'smooth' });
    el.classList.add('hl');
    document.querySelectorAll('#sideRefs .ref-item').forEach((x) => { if (x !== el) x.classList.remove('hl'); });
    setTimeout(() => el.classList.remove('hl'), 2600);
  },

  async locateCitation(n) {
    const re = new RegExp(`\\[\\s*${n}\\s*(?:[,\\-–]\\s*\\d{1,3}\\s*)*\\]`);
    if (this.textCache[this.page] && re.test(this.textCache[this.page])) {
      this.flashCitation(n);
      return;
    }
    const limit = Math.min(this.pages, 60);
    SA.toast(`正在正文中定位引用 [${n}]…`);
    for (let p = 1; p <= limit; p += 1) {
      let text = this.textCache[p];
      if (!text) {
        try {
          const page = await this.pdf.getPage(p);
          const c = await page.getTextContent();
          text = (c.items || []).map((i) => i.str).join(' ');
          this.textCache[p] = text;
        } catch (e) { continue; }
      }
      if (re.test(text)) {
        this.page = p;
        await this.renderPage();
        setTimeout(() => this.flashCitation(n), 80);
        SA.toast(`已定位到第 ${p} 页的引用 [${n}]`);
        return;
      }
    }
    SA.toast(`前 ${limit} 页中未定位到引用 [${n}]`, 'warn');
  },

  flashCitation(n) {
    const layer = document.getElementById('textLayer');
    const spans = [...layer.querySelectorAll('span.cite')];
    const target = spans.find((s) => {
      const m = (s.textContent || '').match(/\[\s*(\d{1,3})/);
      return m && Number(m[1]) === n;
    });
    if (!target) return;
    target.style.background = 'rgba(180,83,9,.35)';
    target.scrollIntoView({ block: 'center', behavior: 'smooth' });
    setTimeout(() => { target.style.background = ''; }, 2400);
  },

  renderMeta(detail) {
    const box = document.getElementById('sideMeta');
    const p = detail || this.paper;
    if (!p) return;
    const row = (k, v) => `<div class="meta-row"><b>${k}</b><span>${SA.esc(v || '—')}</span></div>`;
    const dedup = (p.dedup || {}).verdict;
    box.innerHTML = [
      row('标题', p.title), row('作者', p.authors), row('年份', p.year),
      row('来源', p.venue), row('arXiv', p.arxiv_id ? `${p.arxiv_id} v${p.arxiv_version}` : ''),
      row('页数', `${p.pages} 页`), row('正文', `${p.char_count || 0} 字符`),
      row('片段', `${p.chunk_count || 0} 个`), row('表格', `${p.tables_count || 0} 个`),
      row('参考文献', `${p.refs_count || 0} 条`),
      row('扫描件', p.is_scanned ? (p.ocr_engine ? `是（${p.ocr_engine}）` : '是（未 OCR）') : '否'),
      row('状态', p.status + (p.status_text ? ` · ${p.status_text}` : '')),
      dedup && dedup.message ? row('去重', dedup.message) : '',
      `<div class="meta-actions">
        <button class="ghost-sm" id="metaReindex">重建索引</button>
        <button class="ghost-sm" id="metaOpen">打开原文件</button>
        ${dedup && dedup.target ? '<button class="ghost-sm" id="metaDiff">版本差异</button>' : ''}
        <button class="ghost-sm" id="metaDelete">删除</button>
      </div>`,
    ].join('');
    box.querySelector('#metaReindex').onclick = async () => {
      SA.toast('正在重建索引…');
      try { await SA.post(`/api/papers/${p.id}/reindex`); await SA.loadPapers(); }
      catch (e) { SA.toast(`重建失败：${e.message}`, 'error'); }
    };
    box.querySelector('#metaOpen').onclick = () => window.open(`/api/papers/${p.id}/file`, '_blank');
    box.querySelector('#metaDelete').onclick = async () => {
      if (!confirm(`确定删除《${p.title || p.filename}》？`)) return;
      await SA.del(`/api/papers/${p.id}`);
      document.getElementById('readerBody').classList.add('hidden');
      document.getElementById('readerEmpty').classList.remove('hidden');
      SA.state.current = null;
      SA.loadPapers();
    };
    const diffBtn = box.querySelector('#metaDiff');
    if (diffBtn) diffBtn.onclick = () => SA.showDiff(p.id, dedup.target);
  },

  switchSideTab(name) {
    document.querySelectorAll('.side-tabs button').forEach((b) => b.classList.toggle('active', b.dataset.tab === name));
    ['toc', 'translate', 'refs', 'meta'].forEach((k) => {
      document.getElementById(`side${k[0].toUpperCase()}${k.slice(1)}`).classList.toggle('hidden', k !== name);
    });
  },

  /* ---------------- 翻译 ---------------- */
  async translateCurrentPage() {
    if (!this.paper) return;
    const target = document.getElementById('trTarget').value;
    const out = document.getElementById('trOutput');
    out.innerHTML = '<span class="hint">翻译中…</span>';
    try {
      const res = await SA.post('/api/translate/page',
        { paper_id: this.paper.id, page: this.page, target });
      out.innerHTML = SA.md(res.translation);
    } catch (e) {
      out.innerHTML = `<div class="hint">${SA.esc(e.message)}</div>`;
    }
  },

  async translateSelection(text) {
    this.switchSideTab('translate');
    const out = document.getElementById('trOutput');
    out.innerHTML = `<div class="hint">原文：${SA.esc(text.slice(0, 120))}…</div><div id="selTr"></div>`;
    const target = document.getElementById('trTarget').value;
    const box = out.querySelector('#selTr');
    let acc = '';
    try {
      await SA.stream('/api/translate/stream', { text, target }, (ev) => {
        if (ev.type === 'token') { acc += ev.text; box.innerHTML = SA.md(acc); }
      });
    } catch (e) {
      box.innerHTML = `<div class="hint">翻译失败：${SA.esc(e.message)}</div>`;
    }
  },

  /* ---------------- 双语对照 ---------------- */
  toggleDual() {
    this.dual = !this.dual;
    document.getElementById('readerPanes').classList.toggle('hidden', this.dual);
    document.getElementById('dualPanes').classList.toggle('hidden', !this.dual);
    document.getElementById('dualToggle').classList.toggle('primary', this.dual);
    if (this.dual) this.renderDual();
    else this.renderPage();
  },

  renderDual() {
    const left = document.getElementById('dualLeft');
    const right = document.getElementById('dualRight');
    const limit = Math.min(this.pages, 40);
    left.innerHTML = '';
    right.innerHTML = '';
    for (let p = 1; p <= limit; p += 1) {
      const img = document.createElement('img');
      img.src = `/api/papers/${this.paper.id}/pages/${p}.png?dpr=1.5`;
      img.loading = 'lazy';
      img.dataset.page = p;
      left.appendChild(img);

      const block = document.createElement('div');
      block.className = 'dual-block';
      block.dataset.page = p;
      block.innerHTML = `<div class="dual-page-tag">第 ${p} 页</div><div class="hint">滚动到此处自动翻译…</div>`;
      right.appendChild(block);
    }
    if (this.pages > limit) {
      right.insertAdjacentHTML('beforeend',
        `<div class="hint">长文档模式下仅加载前 ${limit} 页，可在单页模式翻页翻译其余页面。</div>`);
    }
    this.observeDual();
    this.bindDualScroll();
    this.scrollDualTo(this.page);
  },

  observeDual() {
    if (this._dualObserver) this._dualObserver.disconnect();
    const right = document.getElementById('dualRight');
    this._dualObserver = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) {
          const p = Number(en.target.dataset.page);
          document.getElementById('dualStatus').textContent = `第 ${p} 页`;
          this.loadDualTranslation(p);
        }
      });
    }, { root: right, rootMargin: '120px 0px', threshold: 0.01 });
    right.querySelectorAll('.dual-block').forEach((b) => this._dualObserver.observe(b));
  },

  async loadDualTranslation(page) {
    const block = document.querySelector(`#dualRight .dual-block[data-page="${page}"]`);
    if (!block || block.dataset.done) return;
    block.dataset.done = '1';
    const target = document.getElementById('trTarget').value;
    const key = `${this.paper.id}:${page}:${target}`;
    if (this.trCache[key]) { block.innerHTML = SA.md(this.trCache[key]); return; }
    block.dataset.done = '';
    try {
      const res = await SA.post('/api/translate/page', { paper_id: this.paper.id, page, target });
      this.trCache[key] = res.translation;
      block.innerHTML = SA.md(res.translation);
      block.dataset.done = '1';
    } catch (e) {
      block.innerHTML = `<div class="hint">第 ${page} 页翻译失败：${SA.esc(e.message)}</div>`;
    }
  },

  bindDualScroll() {
    if (this._dualBound) return;
    this._dualBound = true;
    const left = document.getElementById('dualLeft');
    const right = document.getElementById('dualRight');
    const sync = (src, dst) => {
      src.addEventListener('scroll', () => {
        if (this._dualGuard) return;
        this._dualGuard = true;
        const ratio = src.scrollTop / Math.max(1, src.scrollHeight - src.clientHeight);
        dst.scrollTop = ratio * Math.max(0, dst.scrollHeight - dst.clientHeight);
        requestAnimationFrame(() => { this._dualGuard = false; });
      });
    };
    sync(left, right);
    sync(right, left);
  },

  scrollDualTo(page) {
    const left = document.querySelector(`#dualLeft img[data-page="${page}"]`);
    if (left) left.scrollIntoView({ block: 'start', behavior: 'smooth' });
  },

  /* ---------------- 划词翻译浮层 ---------------- */
  bindSelection() {
    const layer = document.getElementById('textLayer');
    const btn = document.getElementById('floatTranslate');
    layer.addEventListener('mouseup', (e) => {
      setTimeout(() => {
        const sel = window.getSelection();
        const text = (sel ? sel.toString() : '').trim();
        if (text.length < 2 || text.length > 3000) { btn.classList.add('hidden'); return; }
        this._sel = text;
        btn.style.left = `${e.clientX + 12}px`;
        btn.style.top = `${e.clientY - 34}px`;
        btn.classList.remove('hidden');
      }, 10);
    });
    document.addEventListener('mousedown', (e) => {
      if (e.target !== btn) btn.classList.add('hidden');
    });
    document.getElementById('pdfScroll').addEventListener('scroll', () => btn.classList.add('hidden'));
    btn.onclick = () => {
      btn.classList.add('hidden');
      if (this._sel) this.translateSelection(this._sel);
    };
  },
};

/* ---------------- 事件绑定 ---------------- */
document.addEventListener('DOMContentLoaded', () => {
  Reader.bindSelection();
  document.getElementById('prevPage').onclick = () => Reader.goPage(Reader.page - 1);
  document.getElementById('nextPage').onclick = () => Reader.goPage(Reader.page + 1);
  document.getElementById('pageInput').onchange = (e) => Reader.goPage(e.target.value);
  document.getElementById('zoomIn').onclick = () => {
    Reader.fit = false; Reader.zoom = Math.min(4, Reader.scale * 1.2); Reader.renderPage();
  };
  document.getElementById('zoomOut').onclick = () => {
    Reader.fit = false; Reader.zoom = Math.max(0.4, Reader.scale / 1.2); Reader.renderPage();
  };
  document.getElementById('fitWidth').onclick = () => { Reader.fit = true; Reader.renderPage(); };
  document.getElementById('dualToggle').onclick = () => Reader.toggleDual();
  document.getElementById('refsToggle').onclick = () => Reader.switchSideTab('refs');
  document.getElementById('translatePageBtn').onclick = () => Reader.translateCurrentPage();
  document.getElementById('trTarget').onchange = () => {
    if (Reader.dual) Reader.renderDual();
    else Reader.translateCurrentPage();
  };
  document.querySelectorAll('.side-tabs button').forEach((b) => {
    b.onclick = () => Reader.switchSideTab(b.dataset.tab);
  });
  document.addEventListener('keydown', (e) => {
    const tag = (document.activeElement || {}).tagName;
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(tag)) return;
    if (SA.state.view !== 'reader' || Reader.dual) return;
    if (e.key === 'ArrowLeft') Reader.goPage(Reader.page - 1);
    if (e.key === 'ArrowRight') Reader.goPage(Reader.page + 1);
  });
  let resizeTimer = null;
  window.addEventListener('resize', () => {
    if (!Reader.pdf || Reader.dual) return;
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { if (Reader.fit) Reader.renderPage(); }, 220);
  });
});
