"""One reading entry for the existing verified statistical results."""
from pathlib import Path
import base64,html
import pandas as pd
from organize import read_views,verify_inputs
from bilingual_report import enhance_report

MODEL_NAMES={'Historical baseline':'历史均值／频率基线','GDP lags only':'仅 GDP 历史信息',
             'GDP lags + own investment':'GDP 历史＋本省投资',
             'GDP lags + own + external investment':'GDP 历史＋本省及外省投资'}

def build_presentation(root):
    root=Path(root);verify_inputs(root);v=read_views(root);meta=v['provenance'];findings=meta['findings']
    def table(frame):return '<div class="table-wrap">'+frame.to_html(index=False,border=0,na_rep='—',float_format=lambda x:f'{x:.4f}')+'</div>'
    def image(name,alt):
        encoded=base64.b64encode((root/'appendix/figures'/name).read_bytes()).decode('ascii')
        return f'<img src="data:image/png;base64,{encoded}" alt="{html.escape(alt)}">'
    p=v['performance'].copy();p.Model=p.Model.map(MODEL_NAMES);p.Accuracy=p.Accuracy.map(lambda x:f'{x:.1%}')
    p=p.rename(columns={'Model':'模型','Log_Loss':'方向 Log loss','Accuracy':'准确率','Macro_F1':'Macro-F1','RMSE':'幅度 RMSE（百分点）'})
    intervals=v['uncertainty'].copy();intervals.Task=intervals.Task.map({'trend':'方向：Log loss 差异','magnitude':'幅度：MSE 差异'})
    intervals=intervals.rename(columns={'Task':'完整模型减去 GDP 历史模型','Mean_Loss_Difference':'平均差异','Lower_95':'95% 区间下限','Upper_95':'95% 区间上限'})
    game=v['game'][['Province','Projected_Historical_Payoff','Candidate_Payoff','Difference_From_Feasible_Projected_Historical']].rename(columns={
        'Province':'省份','Projected_Historical_Payoff':'投影历史收益指标','Candidate_Payoff':'候选收益指标','Difference_From_Feasible_Projected_Historical':'差值（模型内部指标）'})
    sensitivity=v['sensitivity'].copy()
    translations={'Main: threshold 0.05 pp':'主方案：阈值 0.05 个百分点','Threshold 0.025 pp':'阈值 0.025 个百分点','Threshold 0.10 pp':'阈值 0.10 个百分点',
        'Past-mean reconstruction':'使用过去均值重建缺失值','Observed industry groups; no imputation':'完全观测行业分组，不填补缺失值','Manufacturing reference':'制造业作为参照行业','Investment lagged one year':'投资滞后一年'}
    sensitivity.Analysis=sensitivity.Analysis.map(translations);sensitivity.Accuracy=sensitivity.Accuracy.map(lambda x:f'{x:.1%}')
    sensitivity=sensitivity.rename(columns={'Analysis':'分析设置','Log_Loss':'方向 Log loss','Accuracy':'准确率','RMSE':'幅度 RMSE'})
    checks=pd.read_csv(root/'appendix/checks/numerical_checks.csv')
    checks=checks.rename(columns={'Check':'检查','Passed':'通过','Maximum_Error':'最大误差'})
    checks['通过']=checks['通过'].map({True:'是',False:'否'})
    # Keep the original precision visible for numerical verification.
    checks['最大误差']=checks['最大误差'].map(lambda x:f'{x:.3e}')
    passed=int(v['annual'].loc[v['annual'].Variant.eq('minmax_proxy'),'Year'].nunique())
    raw_feas=meta['findings']['historically_infeasible_2024'];violations={r['Province']:r['Violations'] for r in raw_feas}
    html_text=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>STAT562｜整合版分析</title>
<style>
:root{{color-scheme:light;--ink:#203144;--muted:#5d6c7b;--line:#dce3e9;--accent:#285c78}}
*{{box-sizing:border-box}}body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;color:var(--ink);line-height:1.8;margin:0;background:#fff}}main{{max-width:1040px;margin:auto;padding:48px 30px 64px}}header{{padding-bottom:26px;border-bottom:2px solid var(--ink)}}.eyebrow{{font-size:13px;color:var(--muted);letter-spacing:.09em}}h1{{font-size:34px;line-height:1.35;letter-spacing:-.03em;margin:10px 0 16px}}.lead{{font-size:19px;max-width:850px;margin-bottom:12px}}.meta{{font-size:13px;color:var(--muted)}}nav{{display:flex;flex-wrap:wrap;gap:12px 25px;margin-top:22px}}a{{color:var(--accent);text-underline-offset:4px}}section{{padding:27px 0 8px}}h2{{font-size:23px;line-height:1.4;margin:12px 0 18px}}h3{{font-size:17px;margin-top:22px}}p{{margin:12px 0}}.table-wrap{{overflow-x:auto;margin:18px 0}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:11px 12px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}}th{{background:#f1f5f8;font-weight:600}}th:first-child,td:first-child{{text-align:left}}.note{{border-left:3px solid #6d91a8;background:#f5f8fa;padding:12px 17px;margin:20px 0}}.caption{{font-size:13px;color:var(--muted)}}img{{width:100%;height:auto;display:block;margin:18px 0}}details{{border-top:1px solid var(--line);padding:15px 0}}summary{{font-size:16px;cursor:pointer;font-weight:600}}details>div{{padding:7px 0 3px}}ul{{padding-left:23px}}li{{margin:7px 0}}code{{font-size:13px;background:#f0f3f5;padding:2px 5px;border-radius:3px}}footer{{margin-top:30px;padding-top:18px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}}@media(max-width:650px){{main{{padding:28px 18px}}h1{{font-size:28px}}.lead{{font-size:17px}}table{{font-size:12px}}th,td{{padding:8px}}}}@media print{{main{{max-width:none;padding:0}}nav{{display:none}}details{{break-inside:avoid}}h2{{break-after:avoid}}img{{break-inside:avoid}}}}
</style></head><body><main>
<header><div class="eyebrow">STAT562 · 实际数据分析</div><h1>投资配置能否增加 GDP 份额变化的预测信息？</h1>
<p class="lead">相对只使用 GDP 历史信息，完整模型的额外优势尚不稳定；通过数值检查的均衡候选也不足以确定唯一投资配置。</p>
<p class="meta">计算结果沿用已核验的修正版。此次仅整合结构、表格和阅读顺序，未改变原始数据、模型或数值。</p>
<nav aria-label="报告导航"><a href="#data">研究设计</a><a href="#models">模型结果</a><a href="#uncertainty">不确定性</a><a href="#game">博弈结果</a><a href="#appendix">展开附录</a></nav></header>
<section id="data"><h2>1. 研究设计与数据</h2>
<p>使用提供的两份 CSV：投资表 11,430 行，GDP 表 190 行。其记录与原 notebook 对应，原结果已复现。GDP 份额的分母为 <strong>10 个省的 GDP 合计</strong>，不包含三个地区。</p>
<p>训练期为 <strong>2008–2020 年，{findings['train_rows']} 条省—年记录</strong>；测试期为 <strong>2021–2024 年，{findings['test_rows']} 条记录</strong>。用同一时间验证方案比较方向分类与变化幅度预测，再将其用于 Alberta 与 Ontario 的投资配置博弈。</p>
<p>主方案使用同期投资，属于回顾性的预测与关联分析。用于建模的 3,800 条行业记录中，有 {findings['estimated_capital_rows']} 条缺失值经过明确标记的统计重建；另保留完全观测行业分组的对照。2025–2026 年投资记录不参与分析。</p></section>
<section id="models"><h2>2. 模型结果：与历史信息对照一起看</h2>
{table(p)}
<p>完整模型的概率预测优于历史频率基线，但分类准确率仍为 40%，仅使用 GDP 历史信息的模型为 47.5%。完整模型对 16 个实际下降只识别正确 1 个；不能将较低的 Log loss 写成已经可靠区分上涨和下跌。</p>
<p>幅度模型加入本省投资后 RMSE 较低；继续加入外省投资未进一步降低这一测试集上的幅度误差。</p>
<details><summary>展开模型比较图</summary><div>{image('model_comparison.png','四个模型在实际测试集上的概率误差与幅度误差')}</div></details></section>
<section id="uncertainty"><h2>3. 改善是否稳定？</h2>
<p>下表集中比较“完整模型”与“仅 GDP 历史信息”。差异为负有利于完整模型，两个区间都包含零，因此现有测试数据不足以支持稳定的额外预测优势。</p>
{table(intervals)}
<p class="caption">95% 条件区间来自对实际完整年份簇的 5,000 次重采样，同年 10 省保持在一起。测试期只有 4 年，这些区间用于描述不确定性，不构成强显著性证据；长度为 2 的年份区块及其他参照模型见附录。</p>
<details><summary>展开全部主要成对比较图</summary><div>{image('paired_uncertainty.png','完整模型相对不同参照的成对误差差异与条件区间')}</div></details></section>
<section id="game"><h2>4. 博弈结果：保留候选与不确定性</h2>
<p>主方案的 {passed} 个年度游戏通过局部最优反应与额外抽样偏离检查。不同起点仍得到不同配置，因此应报告为<strong>近似均衡候选</strong>。这些检查不证明全局性、唯一性或实施后的经济收益。</p>
{table(game)}
<p class="caption">2024 年模型内部收益指标。原始历史策略有部分行业超出训练期边界，因此此处统一使用投影到相同可行集合后的历史策略作为参照。Alberta 和 Ontario 原始策略分别有 {violations['Alberta']} 与 {violations['Ontario']} 个越界行业；原始历史比较仍完整保留在附录。</p>
{image('multistart_strategies.png','2024 年三组数值起点得到的投资配置，展示配置差异')}
<p>收益函数仍是“预测幅度 × 上涨与下跌概率之差”的 proxy 指标，不能直接视为期望 GDP 增益。替代的带符号变化 LASSO 保留 0 个非零系数，其零 gap 反映该模型收益不随配置变化，不能解释成投资优势。</p></section>
<section><h2>5. 论文结论与待补信息</h2>
<p>目前可以写成一条完整主线：<strong>投资配置在部分测试指标上改善了预测，但相对 GDP 历史信息的增量优势不稳定；预测不确定性和模型对部分配置不敏感，限制了博弈策略的可识别性。</strong></p>
<p>仍需向数据整理者确认 Statistics Canada 原表编号、下载／修订日期、GDP 价格与单位口径，以及投资状态代码的官方定义。这些元数据没有在 CSV 中给出，也没有被推测补写。</p></section>
<section id="appendix"><h2>附录：按需要展开</h2>
<details><summary>A. 方法与数据处理</summary><div>
<p>扩展窗口依次为 2008–2012／2013–2015、2008–2015／2016–2018、2008–2018／2019–2020。标准化和模型在每折单独拟合，使用相同模型族与原有 50 个惩罚候选；不收敛的候选不得被选中。幅度预测在验证、测试中一致截断为非负。</p>
<p>缺失重建只使用本省过去已观测份额；没有本省历史时使用同年已观测其他省的中位数作为剩余预算分配权重。原始金额与处理后金额分列，估计值逐行标记。删除各截止年份之后的实际记录，早期重建值保持不变。主模型将公共管理行业作为参照，共 40 个预测变量；更换制造业参照的结果也予以保留。</p>
<p>训练期另做 100 次实际相邻年份区块重采样，固定已选惩罚参数后重拟合，记录变量选择频率。博弈保留当前策略、多起点、独立偏离检查；其中 20 次训练重采样重新求解均衡。数值起点和重采样记录均不视为新增经济观测。</p>
<p>训练年份的游戏是使用训练期最终模型的回顾性情景。CSV 缺少真实发布日期与修订信息，不能声称实时提前预测或因果政策效果。</p></div></details>
<details><summary>B. 所有稳健性对照</summary><div>{table(sensitivity)}<p class="caption">阈值改变会改变类别比例与分类任务，不能直接挑选最高测试准确率作为新主方案。过去均值、参照行业、完全观测分组和滞后投资的结果全部保留。边界与替代收益的敏感性检查限于 2024 年。</p></div></details>
<details><summary>C. 数值核验与原 notebook 的关系</summary><div>{table(checks)}
<p>原 notebook 的测试准确率 0.40、Log loss 0.999882、幅度 MSE 0.123476 已由两份实际 CSV 复现。整合版正文使用修正版结果；两版模型处理方式不同，不能把数值差异全部归因于单一修正。</p>
<p>本次整理将按实验重复导出的指标与预测合并，调参、类别报告、选择稳定性分别集中保存；博弈的收益、可行性与验证合并到同一年度结果表。源表的对应关系与校验记录保存在 <a href="appendix/provenance.json">provenance.json</a>。</p></div></details>
<details><summary>D. 查看证据表与复现说明</summary><div><ul>
<li>模型：<a href="appendix/models/metrics.csv">全部指标</a>、<a href="appendix/models/predictions.csv">逐行预测</a>、<a href="appendix/models/paired_uncertainty.csv">成对不确定性</a>、<a href="appendix/models/classification.csv">类别表现</a>。</li>
<li>博弈：<a href="appendix/game/annual_results.csv">合并年度结果</a>、<a href="appendix/game/allocations.csv">投资配置</a>、<a href="appendix/game/multistart.csv">不同起点</a>、<a href="appendix/game/bootstrap_summary.csv">重采样摘要</a>。</li>
<li>数据与检查：<a href="appendix/data/reconstruction_audit.csv">逐行重建记录</a>、<a href="appendix/checks/future_information.csv">未来信息检查</a>、<a href="appendix/provenance.json">输入与运行来源记录</a>。</li>
<li>运行：打开同目录的 <code>Project.ipynb</code>；默认读取已有核验结果，将 <code>RECOMPUTE</code> 改为 <code>True</code> 可从原始 CSV 重跑。命令行使用 <code>python run_project.py --recompute</code>，依赖安装说明见 <a href="README.txt">README.txt</a>。</li>
</ul></div></details></section>
<footer>本页图表内嵌，可单独阅读。证据表链接与代码运行需保留完整文件包。原始数据、统计模型和核心数值沿用已核验修正版；未新增经济观测或预测结果。</footer>
</main></body></html>'''
    html_text=enhance_report(html_text,root,findings,passed,violations)
    path=root/'START_HERE.html';path.write_text(html_text,encoding='utf-8');return path
