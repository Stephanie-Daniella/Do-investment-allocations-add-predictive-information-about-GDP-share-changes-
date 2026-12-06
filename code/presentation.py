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
    p=p.rename(columns={'Model':'模型','Predictors':'预测变量数','Log_Loss':'方向 Log loss','Accuracy':'准确率','Macro_F1':'Macro-F1','RMSE':'幅度 RMSE（百分点）'})
    intervals=v['uncertainty'].copy();intervals.Task=intervals.Task.map({'trend':'方向：Log loss 差异','magnitude':'幅度：MSE 差异'})
    intervals=intervals.rename(columns={'Task':'完整模型减去 GDP 历史模型','Mean_Loss_Difference':'平均差异','Lower_95':'95% 区间下限','Upper_95':'95% 区间上限'})
    game=v['game'][['Province','Projected_Historical_Payoff','Candidate_Payoff','Difference_From_Feasible_Projected_Historical']].rename(columns={
        'Province':'省份','Projected_Historical_Payoff':'投影历史收益指标','Candidate_Payoff':'候选收益指标','Difference_From_Feasible_Projected_Historical':'差值（模型内部指标）'})
    sensitivity=v['sensitivity'].copy()
    translations={'Main: threshold 0.05 pp':'主方案：阈值 0.05 个百分点','Threshold 0.025 pp':'阈值 0.025 个百分点','Threshold 0.10 pp':'阈值 0.10 个百分点',
        'Past-mean reconstruction':'使用过去均值重建缺失值','Observed industry groups; no imputation':'完全观测行业分组，不填补缺失值',
        'Public administration reference (40 predictors)':'公共管理参照（40 变量对照）','Manufacturing reference (40 predictors)':'制造业参照（40 变量对照）','Investment lagged one year':'投资滞后一年'}
    sensitivity.Analysis=sensitivity.Analysis.map(translations);sensitivity.Accuracy=sensitivity.Accuracy.map(lambda x:f'{x:.1%}')
    sensitivity=sensitivity.rename(columns={'Analysis':'分析设置','Predictors':'预测变量数','Log_Loss':'方向 Log loss','Accuracy':'准确率','RMSE':'幅度 RMSE'})
    checks=pd.read_csv(root/'appendix/checks/numerical_checks.csv')
    checks=checks.rename(columns={'Check':'检查','Passed':'通过','Maximum_Error':'最大误差'})
    checks['通过']=checks['通过'].map({True:'是',False:'否'})
    # Keep the original precision visible for numerical verification.
    checks['最大误差']=checks['最大误差'].map(lambda x:f'{x:.3e}')
    passed=int(findings['main_games_passing_numerical_checks'])
    raw_feas=meta['findings']['historically_infeasible_2024'];violations={r['Province']:r['Violations'] for r in raw_feas}
    metrics=v['metrics'];main=metrics[metrics.Experiment.eq('main')]
    trend=main[main.Task.eq('trend')].set_index('Spec')
    magnitude=main[main.Task.eq('magnitude')].set_index('Spec')
    confusion=pd.read_csv(root/'appendix/models/confusion.csv')
    decreases=confusion[confusion.Experiment.eq('main')&confusion.Spec.eq('full')&confusion.Observed.eq('Decrease')]
    coefficients=pd.read_csv(root/'appendix/models/coefficients.csv')
    bootstrap=pd.read_csv(root/'appendix/models/bootstrap_selection.csv')
    game_bootstrap=pd.read_csv(root/'appendix/game/bootstrap.csv')
    context={'full_accuracy':f'{trend.loc["full","Accuracy"]:.1%}',
             'lags_accuracy':f'{trend.loc["lags","Accuracy"]:.1%}',
             'full_log_loss':f'{trend.loc["full","Log_Loss"]:.4f}',
             'lags_log_loss':f'{trend.loc["lags","Log_Loss"]:.4f}',
             'own_rmse':f'{magnitude.loc["own","RMSE"]:.4f}',
             'full_rmse':f'{magnitude.loc["full","RMSE"]:.4f}',
             'lags_rmse':f'{magnitude.loc["lags","RMSE"]:.4f}',
             'decrease_correct':int(decreases.loc[decreases.Predicted.eq('Decrease'),'Count'].sum()),
             'decrease_total':int(decreases.Count.sum()),
             'zero_interval_count':int((v['uncertainty'].Lower_95.le(0)&v['uncertainty'].Upper_95.ge(0)).sum()),
             'main_game_total':int(findings['main_annual_games']),
             'signed_nonzero':int(coefficients[coefficients.Spec.eq('full')&coefficients.Task.eq('signed')&coefficients.Selected].Feature.nunique()),
             'model_resamples':int(bootstrap.Resample.nunique()),
             'game_resamples':int(game_bootstrap.loc[game_bootstrap.Reoptimized,'Resample'].nunique())}
    count=context['zero_interval_count']
    context['interval_sentence_zh']='两个区间均包含零。' if count==2 else f'两个区间中有 {count} 个包含零。'
    context['interval_sentence_en']='Both intervals include zero. ' if count==2 else f'Of the two intervals, {count} include zero. '
    html_text=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>STAT562｜资本投资与 GDP 份额</title>
<style>
:root{{color-scheme:light;--ink:#203144;--muted:#5d6c7b;--line:#dce3e9;--accent:#285c78}}
*{{box-sizing:border-box}}body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;color:var(--ink);line-height:1.8;margin:0;background:#fff}}main{{max-width:1040px;margin:auto;padding:48px 30px 64px}}header{{padding-bottom:26px;border-bottom:2px solid var(--ink)}}.eyebrow{{font-size:13px;color:var(--muted);letter-spacing:.09em}}h1{{font-size:34px;line-height:1.35;letter-spacing:-.03em;margin:10px 0 16px}}.lead{{font-size:19px;max-width:850px;margin-bottom:12px}}.meta{{font-size:13px;color:var(--muted)}}nav{{display:flex;flex-wrap:wrap;gap:12px 25px;margin-top:22px}}a{{color:var(--accent);text-underline-offset:4px}}section{{padding:27px 0 8px}}h2{{font-size:23px;line-height:1.4;margin:12px 0 18px}}h3{{font-size:17px;margin-top:22px}}p{{margin:12px 0}}.table-wrap{{overflow-x:auto;margin:18px 0}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:11px 12px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}}th{{background:#f1f5f8;font-weight:600}}th:first-child,td:first-child{{text-align:left}}.note{{border-left:3px solid #6d91a8;background:#f5f8fa;padding:12px 17px;margin:20px 0}}.caption{{font-size:13px;color:var(--muted)}}img{{width:100%;height:auto;display:block;margin:18px 0}}details{{border-top:1px solid var(--line);padding:15px 0}}summary{{font-size:16px;cursor:pointer;font-weight:600}}details>div{{padding:7px 0 3px}}ul{{padding-left:23px}}li{{margin:7px 0}}code{{font-size:13px;background:#f0f3f5;padding:2px 5px;border-radius:3px}}footer{{margin-top:30px;padding-top:18px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}}@media(max-width:650px){{main{{padding:28px 18px}}h1{{font-size:28px}}.lead{{font-size:17px}}table{{font-size:12px}}th,td{{padding:8px}}}}@media print{{main{{max-width:none;padding:0}}nav{{display:none}}details{{break-inside:avoid}}h2{{break-after:avoid}}img{{break-inside:avoid}}}}
</style></head><body><main>
<header><div class="eyebrow">STAT562 · 项目分析</div><h1>资本投资能否帮助预测省级 GDP 份额变化？</h1>
<p class="lead">我们比较仅用 GDP 历史信息的模型和加入投资结构的模型，并用拟合结果分析阿尔伯塔与安大略的投资配置。</p>
<p class="meta">数据覆盖 2006–2024 年。主模型有 42 个预测变量，测试集包含 40 条省—年记录。</p>
<nav aria-label="报告导航"><a href="#data">研究设计</a><a href="#models">模型结果</a><a href="#uncertainty">不确定性</a><a href="#game">博弈结果</a><a href="#appendix">展开附录</a></nav></header>
<section id="data"><h2>1. 数据与模型</h2>
<p>两份 CSV 分别包含 11,430 条投资记录和 190 条 GDP 记录。我们计算各省 GDP 占比时，分母使用 <strong>10 个省的 GDP 合计</strong>，不包含三个地区。</p>
<p>模型先用 <strong>2008–2020 年的 {findings['train_rows']} 条省—年记录</strong>训练，再用 <strong>2021–2024 年的 {findings['test_rows']} 条记录</strong>进行测试。两个模型分别预测份额变化的方向和绝对幅度。</p>
<p>42 个预测变量包括 20 个本省行业投资份额、20 个外省行业投资份额，以及上一年的 GDP 份额和份额变化。主模型保留两个 GDP 滞后变量和全部行业份额。</p>
<p>方向模型采用带 L1 惩罚的多项 logistic 回归，按 ±0.05 个百分点划分下降、稳定和上升。幅度模型用线性 LASSO 预测所有样本的绝对变化。</p>
<p>分析只使用 2006–2024 年的投资记录。3,800 条主行业记录中有 {findings['estimated_capital_rows']} 条缺失，按附录的方法估算并标记。投资和 GDP 来自同一年，因此这里考察的是回顾性的预测关系。</p></section>
<section id="models"><h2>2. 测试结果</h2>
{table(p)}
<p>完整模型的 Log loss 为 {context['full_log_loss']}，GDP 历史模型为 {context['lags_log_loss']}。两者的方向准确率分别为 {context['full_accuracy']} 和 {context['lags_accuracy']}。完整模型只识别出 {context['decrease_total']} 次下降中的 {context['decrease_correct']} 次，说明下降类别仍是预测的弱点。</p>
<p>本省投资模型的幅度 RMSE 为 {context['own_rmse']} 个百分点，完整模型为 {context['full_rmse']}，GDP 历史模型为 {context['lags_rmse']}。这次测试中，加入外省投资没有继续降低幅度误差。</p>
<details><summary>展开模型比较图</summary><div>{image('model_comparison.png','四个模型在实际测试集上的概率误差与幅度误差')}</div></details></section>
<section id="uncertainty"><h2>3. 结果的不确定性</h2>
<p>下表用完整模型的损失减去 GDP 历史模型的损失，负值表示完整模型误差更小。{context['interval_sentence_zh']}测试期只有四年，目前还不能确认投资变量带来了稳定的额外预测优势。</p>
{table(intervals)}
<p class="caption">95% 条件区间使用 5,000 次年份簇 bootstrap，每次保留同一年十个省的记录。区间以已拟合模型为条件，未覆盖所有数据重建和模型选择的不确定性。两年区块及其他模型对照见附录。</p>
<details><summary>展开全部主要成对比较图</summary><div>{image('paired_uncertainty.png','完整模型相对不同参照的成对误差差异与条件区间')}</div></details></section>
<section id="game"><h2>4. 阿尔伯塔与安大略的投资配置</h2>
<p>两个省各自在固定投资预算和行业份额边界内选择配置，其余八个省保持观测到的配置。{context['main_game_total']} 个年度游戏中有 {passed} 个通过局部最优反应和抽样偏离检查。我们将这些结果称为<strong>近似 Nash 均衡候选</strong>。这些数值检查不能证明全局性或唯一性。</p>
<p>代理分数等于预测幅度乘以上涨概率与下跌概率之差。该分数用于模型内的配置比较，不能直接当作预期 GDP 份额增益。</p>
{table(game)}
<p class="caption">表中为 2024 年的模型代理分数。阿尔伯塔和安大略的历史配置分别有 {violations['Alberta']} 和 {violations['Ontario']} 个行业超出训练期边界，因此先将历史配置投影到相同可行集合，再与候选配置比较。原始历史配置的比较结果见附录。</p>
{image('multistart_strategies.png','2024 年三组数值起点得到的投资配置，展示配置差异')}
</section>
<section><h2>5. 结论与局限</h2>
<p>这些结果说明：<strong>投资信息对不同预测指标的作用并不一致。本省投资模型的幅度误差较低，而加入外省投资没有进一步改善这项指标。博弈中的不同起点也给出了不同配置，因此不能据此确定一个唯一的投资方案。</strong></p>
<p>测试期只有四年，部分投资记录需要估算，且主模型使用当年投资。这些因素限制了结果的推广，也使我们无法把模型关系解释为提前预测或因果政策效果。</p>
<p>CSV 没有注明 Statistics Canada 原表编号、下载或修订日期、GDP 价格与单位口径，以及投资状态代码的官方定义。这些来源信息仍需向数据整理者确认。</p></section>
<section id="appendix"><h2>附录</h2>
<details><summary>A. 方法与数据处理</summary><div>
<p>调参采用三组训练／验证窗口：2008–2012／2013–2015、2008–2015／2016–2018、2008–2018／2019–2020。每折单独拟合标准化和模型，并比较 50 个惩罚候选值。未收敛的候选被排除。幅度预测在验证和测试中均截断为非负。</p>
<p>缺失行业按本省过去观测到的份额分配剩余预算。没有本省历史记录时，使用当年已观测其他省份额的中位数作为权重。审计表保留原始金额、处理后金额、估算标记及归一化系数。删除截止年份之后的记录后，早期重建值保持不变。</p>
<p>主模型保留全部 42 个输入。省略公共管理或制造业份额后，各得到一个 40 变量对照。由于每组份额之和为 1，不同编码会影响 LASSO 的惩罚和变量选择。单个系数因此不能解释为独立的因果投资效果。</p>
<p>模型选择稳定性使用 {context['model_resamples']} 次训练年份重采样，按长度为 2 的循环年份区块抽取，并固定已选惩罚参数。另有 {context['game_resamples']} 次重采样重新求解 2024 年博弈，用于观察候选配置的变化。</p>
<p>带符号变化 LASSO 有 {context['signed_nonzero']} 个非零斜率。收益若不随配置变化，求解得到零偏离 gap 只反映这个常数模型，不能说明存在投资优势。</p>
<p>行业调配优势比对应一个行业份额增加、另一个减少。主模型包含公共管理份额，所以从该行业调出投资时，需要使用两个行业系数之差。</p>
<p>训练年份的游戏是使用训练期最终模型的回顾性情景。CSV 缺少真实发布日期与修订信息，不能声称实时提前预测或因果政策效果。</p></div></details>
<details><summary>B. 所有稳健性对照</summary><div>{table(sensitivity)}<p class="caption">阈值改变会改变类别比例与分类任务，不能直接挑选最高测试准确率作为新主方案。过去均值、参照行业、完全观测分组和滞后投资的结果全部保留。边界与替代收益的敏感性检查限于 2024 年。</p></div></details>
<details><summary>C. 数值核验与原 notebook 的关系</summary><div>{table(checks)}
<p>原 notebook 的测试准确率 0.40、Log loss 0.999882 和幅度 MSE 0.123476 已复现，作为原版对照保留。正文使用当前 42 变量结果。两版在缺失值处理、调参和数值检验等方面存在差异，不能将结果变化归因于单一调整。</p>
<p>详细指标、预测、调参和选择稳定性分别归档。博弈年度表合并了代理分数、可行性和数值检查。原表映射及一致性检查见 <a href="appendix/provenance.json">provenance.json</a>。</p></div></details>
<details><summary>D. 查看证据表与复现说明</summary><div><ul>
<li>模型：<a href="appendix/models/metrics.csv">全部指标</a>、<a href="appendix/models/predictions.csv">逐行预测</a>、<a href="appendix/models/paired_uncertainty.csv">成对不确定性</a>、<a href="appendix/models/classification.csv">类别表现</a>。</li>
<li>博弈：<a href="appendix/game/annual_results.csv">合并年度结果</a>、<a href="appendix/game/allocations.csv">投资配置</a>、<a href="appendix/game/multistart.csv">不同起点</a>、<a href="appendix/game/bootstrap_summary.csv">重采样摘要</a>。</li>
<li>数据与检查：<a href="appendix/data/reconstruction_audit.csv">逐行重建记录</a>、<a href="appendix/checks/future_information.csv">未来信息检查</a>、<a href="appendix/provenance.json">输入与运行来源记录</a>。</li>
<li>运行：打开同目录的 <code>Project.ipynb</code>；默认读取已有核验结果，将 <code>RECOMPUTE</code> 改为 <code>True</code> 可从原始 CSV 重跑。命令行使用 <code>python run_project.py --recompute</code>，依赖安装说明见 <a href="README.txt">README.txt</a>。</li>
</ul></div></details></section>
<footer>图表已内嵌在本页。查看详细证据表或重新运行分析时，请保留完整文件包。原始 CSV、数据重建记录及运行来源均随包提供。</footer>
</main></body></html>'''
    html_text=enhance_report(html_text,root,findings,passed,violations,context)
    path=root/'START_HERE.html';path.write_text(html_text,encoding='utf-8');return path
