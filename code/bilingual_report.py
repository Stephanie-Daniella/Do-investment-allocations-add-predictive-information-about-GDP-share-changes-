"""Offline language switching for the report, without refitting any model."""
from pathlib import Path
from html.parser import HTMLParser
import base64
import json
import re


def chinese_figures(root):
    """Translate labels while retaining the original plotted CSV values."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    import numpy as np
    import pandas as pd

    a = Path(root) / 'appendix'
    out = a / 'figures'
    font_path = next((p for p in [
        Path('/System/Library/Fonts/STHeiti Medium.ttc'),
        Path('/System/Library/Fonts/PingFang.ttc'),
        Path('C:/Windows/Fonts/msyh.ttc'),
        Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'),
    ] if p.exists()), None)
    if font_path:
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=str(font_path)).get_name()
    else:
        families = {f.name for f in font_manager.fontManager.ttflist}
        family = next((f for f in ['PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei'] if f in families), None)
    if not family:
        # Never reuse stale translated figures after a recomputation.
        # The report text remains bilingual and the current English figures remain valid.
        return {}
    settings = {'font.family': family, 'font.size': 10, 'axes.unicode_minus': False,
                'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 130}
    paths = {}
    names = {'baseline': '历史均值／频率基线', 'lags': '仅 GDP 历史信息',
             'own': 'GDP 历史＋本省投资', 'full': 'GDP 历史＋本省及外省投资'}
    with plt.rc_context(settings):
        metrics = pd.read_csv(a / 'models/metrics.csv')
        main = metrics[metrics.Experiment.eq('main')]
        specs = ['baseline', 'lags', 'own', 'full']
        colors = ['#aab3bd', '#4676a4', '#58a493', '#d38b42']
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
        for ax, task, column, title in [
            (axes[0], 'trend', 'Log_Loss', '方向：测试集 Log loss'),
            (axes[1], 'magnitude', 'RMSE', '幅度：测试集 RMSE（百分点）'),
        ]:
            values = main[main.Task.eq(task)].set_index('Spec').reindex(specs)[column]
            ax.barh(np.arange(4), values, color=colors)
            ax.set_yticks(np.arange(4), [names[s] for s in specs], fontsize=8)
            ax.invert_yaxis()
            ax.set_title(title, fontsize=11)
            ax.set_xlabel('越低越好')
            ax.set_xlim(0, float(values.max()) * 1.17)
            for i, value in enumerate(values):
                ax.text(value + float(values.max()) * .02, i, f'{value:.4f}', va='center', fontsize=9)
        fig.suptitle('主模型：42 个预测变量\n实际 2021–2024 年测试集：40 条省—年记录', fontsize=12)
        paths['model_comparison.png'] = out / 'model_comparison_zh.png'
        fig.savefig(paths['model_comparison.png'], dpi=170)
        plt.close(fig)

        intervals = pd.read_csv(a / 'models/paired_uncertainty.csv')
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout='constrained')
        for ax, task in zip(axes, ['trend', 'magnitude']):
            d = intervals[intervals.Experiment.eq('main') & intervals.Task.eq(task)
                          & intervals.Candidate.eq('full') & intervals.Year_Block_Length.eq(1)]
            y = np.arange(len(d))
            mean, lo, hi = (d[c].to_numpy() for c in ['Mean_Loss_Difference', 'Lower_95', 'Upper_95'])
            ax.errorbar(mean, y, xerr=np.vstack([mean-lo, hi-mean]), fmt='o', capsize=4, color='#245d7e')
            ax.axvline(0, color='#ad6259', ls='--')
            ax.set_yticks(y, ['完整模型减去\n' + names[x] for x in d.Reference], fontsize=8)
            ax.set_title('方向：Log loss' if task == 'trend' else '幅度：MSE')
            ax.set_xlabel('平均测试损失差异')
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        fig.suptitle('95% 条件年份簇重采样区间\n负值有利于完整模型，测试期仅四年', fontsize=12)
        paths['paired_uncertainty.png'] = out / 'paired_uncertainty_zh.png'
        fig.savefig(paths['paired_uncertainty.png'], dpi=170)
        plt.close(fig)

        starts = pd.read_csv(a / 'game/multistart.csv')
        starts = starts[starts.Variant.eq('minmax_proxy') & starts.Year.eq(2024)]
        fig, axes = plt.subplots(1, 2, figsize=(10, 5.8), layout='constrained')
        for ax, province in zip(axes, ['Alberta', 'Ontario']):
            d = starts[starts.Province.eq(province)].pivot(index='Code', columns='Start', values='Share') * 100
            d = d.reindex(sorted(d.index, key=lambda x: int(x.split('-')[0])))
            for start in d:
                ax.plot(d[start], np.arange(len(d)), marker='o', ms=3, lw=1, label=f'起点 {start+1}', alpha=.8)
            ax.set_yticks(np.arange(len(d)), ['NAICS ' + x for x in d.index], fontsize=8)
            ax.invert_yaxis()
            ax.set_title({'Alberta': '阿尔伯塔', 'Ontario': '安大略'}[province])
            ax.set_xlabel('投资配置（%）')
            ax.legend(fontsize=8)
        fig.suptitle('2024 年不同数值起点得到的候选配置\n通过相似的数值检查，不代表投资配置唯一', fontsize=12)
        paths['multistart_strategies.png'] = out / 'multistart_strategies_zh.png'
        fig.savefig(paths['multistart_strategies.png'], dpi=170)
        plt.close(fig)
    return paths


class _Coverage(HTMLParser):
    def __init__(self, translations):
        super().__init__()
        self.translations = translations
        self.skip = False
        self.missing = set()

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self.skip = True

    def handle_endtag(self, tag):
        if tag in ('script', 'style'):
            self.skip = False

    def handle_data(self, text):
        text = text.strip()
        if not self.skip and re.search(r'[\u3400-\u9fff]', text) and text not in self.translations:
            self.missing.add(text)


def enhance_report(report, root, findings, passed, violations, report_context=None):
    context = {**findings, **(report_context or {}), 'passed': passed, 'alberta_violations': violations['Alberta'],
               'ontario_violations': violations['Ontario']}
    pairs = json.loads(Path(__file__).with_name('report_translations.json').read_text(encoding='utf-8'))
    translations = {}
    for entry in pairs:
        if isinstance(entry, list):
            source, en = (x.format_map(context) for x in entry)
            translations[source] = {'zh': source, 'en': en}
        else:
            source = entry['source'].format_map(context)
            translations[source] = {lang: entry[lang].format_map(context) for lang in ('zh', 'en')}
    coverage = _Coverage(translations)
    coverage.feed(report)
    if coverage.missing:
        raise ValueError('Missing report translations: ' + repr(sorted(coverage.missing)))

    figures = chinese_figures(root)
    chart_names = iter(['model_comparison.png', 'paired_uncertainty.png', 'multistart_strategies.png'])

    def image_pair(match):
        en_src, alt = match.groups()
        name = next(chart_names)
        zh_src = 'data:image/png;base64,' + base64.b64encode(figures[name].read_bytes()).decode('ascii') if name in figures else en_src
        return f'<img src="{zh_src}" data-src-en="{en_src}" alt="{alt}" loading="lazy" decoding="async">'

    report = re.sub(r'<img src="([^"]+)" alt="([^"]+)">', image_pair, report)
    css = '''
html{scroll-padding-top:90px}
.language-bar{position:sticky;top:0;z-index:10;background:#fff;border-bottom:1px solid var(--line)}
.language-inner{max-width:1040px;margin:auto;padding:10px 30px;display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
.language-label{font-size:14px;color:var(--muted)}
.language-buttons{display:flex;gap:8px}
.language-buttons button{font:inherit;font-size:14px;line-height:1.4;min-height:44px;padding:9px 20px;border:1px solid var(--line);border-radius:6px;background:#fff;color:var(--ink);cursor:pointer}
.language-buttons button[aria-pressed="true"]{background:var(--ink);border-color:var(--ink);color:#fff}
.language-buttons button:focus-visible{outline:3px solid #669bb9;outline-offset:3px}
.sr-only{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip-path:inset(50%);white-space:nowrap;border:0}
@media(max-width:650px){.language-inner{padding:10px 18px}.language-buttons button{padding:9px 15px}}
@media print{.language-bar{display:none}html{scroll-padding-top:0}}
'''
    toolbar = '''<div class="language-bar"><div class="language-inner">
<span class="language-label">语言 / Language</span>
<div class="language-buttons" role="group" aria-label="中文 / English">
<button type="button" data-language="zh" lang="zh-CN" aria-pressed="true">中文</button>
<button type="button" data-language="en" lang="en" aria-pressed="false">English</button>
</div><span id="language-status" class="sr-only" role="status" aria-live="polite"></span>
</div></div>
<noscript><p style="text-align:center">启用浏览器 JavaScript 后即可切换语言。Enable JavaScript in your browser to switch languages.</p></noscript>'''
    payload = json.dumps(translations, ensure_ascii=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    script = '''<script id="report-language-data" type="application/json">''' + payload + '''</script>
<script>
(() => {
  'use strict';
  const dictionary = JSON.parse(document.getElementById('report-language-data').textContent);
  const root = document.querySelector('main');
  const nodes = [];
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (node.parentElement.closest('script,style,noscript')) continue;
    const text = node.nodeValue;
    const key = text.trim();
    if (Object.prototype.hasOwnProperty.call(dictionary, key)) {
      nodes.push({node, leading: text.match(/^\\s*/)[0], trailing: text.match(/\\s*$/)[0], pair: dictionary[key]});
    }
  }
  const figures = [...root.querySelectorAll('img[data-src-en]')].map(image => ({
    image, zh: image.getAttribute('src'), en: image.getAttribute('data-src-en'),
    alt: dictionary[image.alt] || {zh: image.alt, en: image.alt}
  }));
  const navigation = root.querySelector('nav');
  const buttons = [...document.querySelectorAll('button[data-language]')];
  const title = dictionary[document.title];
  const storageKey = 'stat562-report-language';
  const status = document.getElementById('language-status');
  function setLanguage(language, announce = false) {
    const lang = language === 'en' ? 'en' : 'zh';
    document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
    if (title) document.title = title[lang];
    nodes.forEach(({node, leading, trailing, pair}) => { node.nodeValue = leading + pair[lang] + trailing; });
    figures.forEach(({image, zh, en, alt}) => {
      const source = lang === 'zh' ? zh : en;
      if (image.getAttribute('src') !== source) image.setAttribute('src', source);
      image.alt = alt[lang];
    });
    if (navigation) navigation.setAttribute('aria-label', dictionary['报告导航'][lang]);
    buttons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.language === lang)));
    if (announce) status.textContent = lang === 'zh' ? '已切换为中文' : 'Switched to English';
    try { localStorage.setItem(storageKey, lang); } catch (_) { /* Local-file storage can be restricted. */ }
  }
  let initial = 'zh';
  try { initial = localStorage.getItem(storageKey) || initial; } catch (_) { /* The switch still works. */ }
  const requested = new URLSearchParams(location.search).get('lang');
  if (requested === 'en' || requested === 'zh') initial = requested;
  buttons.forEach(button => button.addEventListener('click', () => setLanguage(button.dataset.language, true)));
  setLanguage(initial);
})();
</script>'''
    report = report.replace('</style>', css + '</style>', 1)
    report = report.replace('<body><main>', '<body>' + toolbar + '<main>', 1)
    return report.replace('</body>', script + '</body>', 1)
