(function () {
  var style = getComputedStyle(document.documentElement);
  var accent = style.getPropertyValue('--accent').trim();
  var accent2 = style.getPropertyValue('--accent2').trim();
  var ink = style.getPropertyValue('--ink').trim();
  var muted = style.getPropertyValue('--muted').trim();
  var rule = style.getPropertyValue('--rule').trim();
  var bg2 = style.getPropertyValue('--bg2').trim();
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
        secondaryColor: bg2,
        tertiaryColor: bg2,
        fontFamily: headFont,
        fontSize: '13px',
        noteBkgColor: bg2,
        noteTextColor: ink,
        noteBorderColor: rule,
        edgeLabelBackground: bg2
      },
      flowchart: { curve: 'basis', htmlLabels: true, padding: 12 }
    });
    try {
      mermaid.run({ querySelector: 'pre.mermaid' });
    } catch (e) {
      console.warn('Mermaid render failed:', e);
    }
  }

  // ---------- 雷达图：成熟度评分 ----------
  var radarEl = document.getElementById('chart-radar');
  if (radarEl && window.echarts) {
    var chart = echarts.init(radarEl, null, { renderer: 'svg' });
    chart.setOption({
      animation: false,
      tooltip: {
        trigger: 'item',
        appendToBody: true,
        formatter: function (p) {
          return p.name + '<br>' + p.value.map(function (v, i) {
            var names = ['分层与边界', '安全与合规', '可靠性与容错', '性能与成本', '可维护性', '可观测性', '可测试性'];
            return names[i] + '：<b>' + v + '</b> / 10';
          }).join('<br>');
        }
      },
      radar: {
        radius: '64%',
        center: ['50%', '52%'],
        indicator: [
          { name: '分层与边界', max: 10 },
          { name: '安全与合规', max: 10 },
          { name: '可靠性与容错', max: 10 },
          { name: '性能与成本', max: 10 },
          { name: '可维护性', max: 10 },
          { name: '可观测性', max: 10 },
          { name: '可测试性', max: 10 }
        ],
        axisName: { color: ink, fontFamily: headFont, fontSize: 12 },
        splitLine: { lineStyle: { color: rule } },
        splitArea: { areaStyle: { color: ['transparent', 'rgba(0,0,0,0.015)'] } },
        axisLine: { lineStyle: { color: rule } }
      },
      series: [{
        name: '成熟度',
        type: 'radar',
        symbolSize: 6,
        data: [{
          value: [8.0, 6.0, 7.5, 6.0, 7.0, 5.5, 5.5],
          name: '当前评分',
          itemStyle: { color: accent },
          lineStyle: { color: accent, width: 2 },
          areaStyle: { color: accent + '33' },
          label: {
            show: true,
            color: accent,
            fontFamily: monoFont,
            fontSize: 11,
            formatter: function (p) { return p.value; }
          }
        }],
        emphasis: { lineStyle: { width: 3 } }
      }]
    });
    window.addEventListener('resize', function () { chart.resize(); });
  }

  // ---------- 问题优先级筛选 ----------
  var filters = document.getElementById('issueFilters');
  var table = document.getElementById('issueTable');
  if (filters && table) {
    var buttons = Array.prototype.slice.call(filters.querySelectorAll('button'));
    var rows = Array.prototype.slice.call(table.querySelectorAll('tbody tr'));
    var apply = function (value) {
      rows.forEach(function (row) {
        var hit = value === 'all' || row.getAttribute('data-priority') === value;
        row.style.display = hit ? '' : 'none';
      });
      buttons.forEach(function (b) {
        b.classList.toggle('on', b.getAttribute('data-filter') === value);
      });
    };
    buttons.forEach(function (b) {
      b.addEventListener('click', function () { apply(b.getAttribute('data-filter')); });
    });
  }

  // ---------- 侧栏当前章节高亮 ----------
  var links = Array.prototype.slice.call(document.querySelectorAll('.nav a'));
  var sections = links.map(function (a) {
    return document.getElementById(a.getAttribute('href').replace('#', ''));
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
