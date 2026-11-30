(function () {
  var style = getComputedStyle(document.documentElement);
  var accent = style.getPropertyValue('--accent').trim();
  var accent2 = style.getPropertyValue('--accent2').trim();
  var ink = style.getPropertyValue('--ink').trim();
  var muted = style.getPropertyValue('--muted').trim();
  var rule = style.getPropertyValue('--rule').trim();
  var bg2 = style.getPropertyValue('--bg2').trim();
  var bg = style.getPropertyValue('--bg').trim();
  var headFont = style.getPropertyValue('--font-head').trim();
  var monoFont = style.getPropertyValue('--font-mono').trim();

  // ---------- Mermaid ----------
  if (window.mermaid) {
    mermaid.initialize({
      startOnLoad: false,
      theme: 'base',
      securityLevel: 'loose',
      fontFamily: headFont,
      themeVariables: {
        background: bg2,
        primaryColor: bg2,
        primaryTextColor: ink,
        primaryBorderColor: rule,
        lineColor: muted,
        secondaryColor: bg,
        tertiaryColor: bg,
        fontFamily: headFont,
        fontSize: '13px',
        noteBkgColor: bg,
        noteTextColor: ink,
        noteBorderColor: rule,
        actorBkg: bg2,
        actorBorder: rule,
        actorTextColor: ink,
        signalColor: muted,
        signalTextColor: ink,
        labelBoxBkgColor: bg2,
        labelBoxBorderColor: rule,
        labelTextColor: ink,
        loopTextColor: ink,
        activationBorderColor: accent,
        activationBkgColor: bg
      },
      flowchart: { curve: 'basis', htmlLabels: true, padding: 12 },
      sequence: { actorMargin: 44, boxMargin: 8, messageMargin: 32, mirrorActors: false }
    });
    try {
      mermaid.run({ querySelector: 'pre.mermaid' });
    } catch (e) {
      // 渲染失败时保留原始文本，不影响页面其它部分
      console.warn('Mermaid render failed:', e);
    }
  }

  // ---------- ECharts: 各层代码行数 ----------
  var chartEl = document.getElementById('chart-lines');
  if (chartEl && window.echarts) {
    var layers = [
      { name: 'L0 入口与启动', value: 128 },
      { name: 'L1 API 接入', value: 1262 },
      { name: 'L2 服务编排与注册', value: 781 },
      { name: 'L3 Agent 图执行', value: 1123 },
      { name: 'L4 工具与 RAG', value: 919 },
      { name: 'L5 基础设施', value: 1316 },
      { name: 'L6 数据契约', value: 74 },
      { name: 'L7 测试与评测', value: 622 }
    ];
    layers.sort(function (a, b) { return a.value - b.value; });

    var chart = echarts.init(chartEl, null, { renderer: 'svg' });
    chart.setOption({
      animation: false,
      grid: { left: 168, right: 76, top: 16, bottom: 34 },
      tooltip: {
        trigger: 'axis',
        axisPointer: { type: 'shadow' },
        appendToBody: true,
        formatter: function (params) {
          var p = params[0];
          return p.name + '<br><b>' + p.value + '</b> 行';
        }
      },
      xAxis: {
        type: 'value',
        axisLabel: { color: muted, fontFamily: monoFont, fontSize: 11 },
        axisLine: { lineStyle: { color: rule } },
        splitLine: { lineStyle: { color: rule, type: 'dashed' } }
      },
      yAxis: {
        type: 'category',
        data: layers.map(function (d) { return d.name; }),
        axisLabel: { color: ink, fontFamily: headFont, fontSize: 12 },
        axisLine: { lineStyle: { color: rule } },
        axisTick: { show: false }
      },
      series: [{
        type: 'bar',
        data: layers.map(function (d) { return d.value; }),
        barWidth: 16,
        itemStyle: { color: accent, borderRadius: [0, 3, 3, 0] },
        emphasis: { itemStyle: { color: accent2 } },
        label: {
          show: true,
          position: 'right',
          color: muted,
          fontFamily: monoFont,
          fontSize: 11
        }
      }]
    });
    window.addEventListener('resize', function () { chart.resize(); });
  }

  // ---------- 文件索引搜索 ----------
  var search = document.getElementById('fileSearch');
  var countEl = document.getElementById('fileCount');
  var table = document.getElementById('fileIndexTable');
  if (search && table) {
    var rows = Array.prototype.slice.call(table.querySelectorAll('tbody tr'));
    rows.forEach(function (row) {
      row.setAttribute('data-search', row.textContent.toLowerCase());
    });
    var update = function () {
      var q = search.value.trim().toLowerCase();
      var shown = 0;
      rows.forEach(function (row) {
        var hit = !q || row.getAttribute('data-search').indexOf(q) !== -1;
        row.style.display = hit ? '' : 'none';
        if (hit) shown += 1;
      });
      if (countEl) {
        countEl.textContent = q ? shown + ' / ' + rows.length + ' 个文件匹配' : rows.length + ' 个文件';
      }
    };
    search.addEventListener('input', update);
    update();
  }

  // ---------- 侧栏当前章节高亮 ----------
  var links = Array.prototype.slice.call(document.querySelectorAll('.nav a'));
  var sections = links.map(function (a) {
    var id = a.getAttribute('href').replace('#', '');
    return document.getElementById(id);
  }).filter(Boolean);
  if ('IntersectionObserver' in window && sections.length) {
    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        links.forEach(function (a) {
          a.classList.toggle('active', a.getAttribute('href') === '#' + entry.target.id);
        });
      });
    }, { rootMargin: '-15% 0px -70% 0px', threshold: 0 });
    sections.forEach(function (s) { observer.observe(s); });
  }
})();
