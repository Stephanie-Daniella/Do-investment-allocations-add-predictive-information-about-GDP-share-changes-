"""Figures and bilingual reading view for the STAT562 project."""
from pathlib import Path
import base64
import html
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap,TwoSlopeNorm

INK='#203144';BLUE='#285c78';GREEN='#438a72';ORANGE='#c78b3e';RED='#b76259'

def read_views(root):
    a=Path(root)/'results'
    meta=json.loads((a/'run.json').read_text())
    tables={k:pd.read_csv(a/p) for k,p in {'metrics':'models/metrics.csv','predictions':'models/predictions.csv','coefficients':'models/coefficients.csv','odds':'models/odds_ratios.csv','confusion':'models/confusion.csv','budget':'data/budget_consistency.csv','stages':'data/imputation_stages.csv','annual':'game/annual_results.csv','allocations':'game/allocations.csv','iterations':'game/iterations.csv','checks':'checks.csv','folds':'models/temporal_folds.csv'}.items()}
    return {**tables,'summary':meta['summary'],'provenance':meta,'game_summary':pd.DataFrame(meta['game_summary'])}

def feature_label(f,zh=False):
    if f=='GDP_Share_Lag1':return '上一年 GDP 份额' if zh else 'Lagged GDP share'
    if f=='GDP_Share_Change_Lag1':return '上一年份额变化' if zh else 'Lagged share change'
    code=re.search(r'\[([^]]+)\]',f).group(1)
    names={'11':('农业','Agriculture'),'21':('采矿与油气','Mining / oil and gas'),'22':('公用事业','Utilities'),'44-45':('零售业','Retail trade'),'61':('教育服务','Education'),'62':('医疗与社工','Health care'),'71':('艺术与娱乐','Arts / recreation'),'72':('住宿与餐饮','Accommodation / food'),'91':('公共管理','Public administration')}
    sector=names.get(code,(code,code))[0 if zh else 1]
    prefix=('本省' if f.startswith('Own_') else '外省') if zh else ('Own' if f.startswith('Own_') else 'External')
    return f'{prefix}: {sector} [{code}]'

def make_figures(root):
    root=Path(root);v=read_views(root);a=root/'results';figdir=root/'.cache/figures';figdir.mkdir(parents=True,exist_ok=True)
    font_path=next((p for p in [Path('/System/Library/Fonts/STHeiti Medium.ttc'),Path('C:/Windows/Fonts/msyh.ttc'),Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')] if p.exists()),None)
    if font_path:font_manager.fontManager.addfont(str(font_path))
    zhfamily=font_manager.FontProperties(fname=str(font_path)).get_name() if font_path else None
    if not zhfamily:
        for stale in figdir.glob('*_zh.png'):
            stale.unlink()
    base={'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':INK,'text.color':INK,'axes.titleweight':'bold','axes.unicode_minus':False,'figure.dpi':130,'savefig.facecolor':'white'}
    for lang in ['en','zh']:
        if lang=='zh' and not zhfamily:continue
        zh=lang=='zh';T=lambda en,cn:cn if zh else en
        settings={**base,'font.family':zhfamily if zh else 'DejaVu Sans'}
        def save(fig,name):
            fig.savefig(figdir/(name+('_zh' if zh else '')+'.png'),dpi=155,bbox_inches='tight');plt.close(fig)
        with plt.rc_context(settings):
            # Calendar cells represent real years, not a conceptual unlabeled diagram.
            fig,ax=plt.subplots(figsize=(11,2.6),layout='constrained');years=np.arange(2008,2025);grid=np.zeros((3,17))
            for i,row in v['folds'].iterrows():
                grid[i,years<=row.Train_End]=1;grid[i,(years>=row.Validation_Start)&(years<=row.Validation_End)]=2;grid[i,years>=2021]=3
            ax.imshow(grid,aspect='auto',cmap=ListedColormap(['#edf1f4',BLUE,ORANGE,'#404a58']),vmin=0,vmax=3)
            ax.set_xticks(range(17),years,rotation=45);ax.set_yticks(range(3),[T('Fold ','折 ')+str(i) for i in [1,2,3]])
            ax.set_title(T('Expanding-window validation with a held-out test period','扩展窗口验证与独立测试期'))
            ax.set_xlabel(T('Blue: training    Orange: validation    Dark gray: test','蓝色：训练    橙色：验证    深灰：测试'));save(fig,'temporal_validation')
            # Budget consistency, preserving the small residual discrepancies.
            b=v['budget'].groupby('Province')[['Error_Before','Error_After']].mean()*100
            fig,ax=plt.subplots(figsize=(11,4.3),layout='constrained');x=np.arange(len(b))
            ax.bar(x-.18,b.Error_Before,.36,label=T('Before adjustment','调整前'),color=RED)
            ax.bar(x+.18,b.Error_After,.36,label=T('After adjustment','调整后'),color=GREEN)
            short={'Alberta':'AB','British Columbia':'BC','Manitoba':'MB','New Brunswick':'NB','Newfoundland and Labrador':'NL','Nova Scotia':'NS','Ontario':'ON','Prince Edward Island':'PE','Quebec':'QC','Saskatchewan':'SK'}
            ax.set_xticks(x,[short[p] for p in b.index]);ax.set_ylabel(T('Mean absolute budget error (%)','平均绝对预算误差（%）'));ax.set_title(T('Only imputed amounts receive the budget adjustment','预算调整只改变估算金额'));ax.legend();save(fig,'budget_consistency')
            cm=v['confusion'].set_index('Observed');labels=['Decrease','Stable','Increase'];cm=cm.loc[labels,labels]
            fig,ax=plt.subplots(figsize=(6.2,5),layout='constrained');ax.imshow(cm.to_numpy(),cmap='Blues',vmin=0,vmax=10)
            tick=T(labels,['下降','稳定','上升']);ax.set_xticks(range(3),tick);ax.set_yticks(range(3),tick);ax.set_xlabel(T('Predicted class','预测类别'));ax.set_ylabel(T('Observed class','真实类别'))
            for i in range(3):
                for j in range(3):ax.text(j,i,str(cm.iloc[i,j]),ha='center',va='center',fontsize=16,color='white' if cm.iloc[i,j]>=6 else INK)
            ax.set_title(T('Held-out classification: 16 / 40 correct','测试集分类：40 条中正确 16 条'));save(fig,'confusion')
            fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
            for ax,task,title in [(axes[0],'trend',T('Direction model','方向模型')),(axes[1],'magnitude',T('Magnitude model','幅度模型'))]:
                tuning=pd.read_csv(a/'models/tuning.csv');d=tuning[tuning.Task.eq(task)];value=v['summary']['C' if task=='trend' else 'alpha']
                ax.plot(d.Parameter,d.CV_Loss,label=T('Validation','验证'),color=BLUE);ax.plot(d.Parameter,d.Training_Loss,label=T('Training','训练'),color=ORANGE)
                ax.axvline(value,color=RED,linestyle='--',label=T('Selected penalty','所选惩罚参数'));ax.set_xscale('log');ax.set_ylim(0,3 if task=='trend' else .8)
                ax.set_xlabel('C' if task=='trend' else 'alpha');ax.set_ylabel('Log loss' if task=='trend' else 'MSE (pp²)');ax.set_title(title);ax.legend(fontsize=8)
            fig.suptitle(T('Temporal validation losses (vertical axis zoomed)','时间验证损失（纵轴局部放大）'));save(fig,'regularization')
            ors=v['odds'][v['odds'].Selected].copy();cols=['Increase_vs_Stable','Decrease_vs_Stable','Increase_vs_Decrease'];arr=ors[cols].to_numpy()
            fig,ax=plt.subplots(figsize=(9.8,4.6),layout='constrained');im=ax.imshow(arr,cmap='RdYlGn',norm=TwoSlopeNorm(vcenter=1,vmin=min(.8,float(arr.min())),vmax=max(1.8,float(arr.max()))),aspect='auto')
            ax.set_yticks(range(len(ors)),[feature_label(f,zh) for f in ors.Feature],fontsize=10);ax.set_xticks(range(3),T(['Increase / Stable','Decrease / Stable','Increase / Decrease'],['上升 / 稳定','下降 / 稳定','上升 / 下降']))
            for i in range(len(ors)):
                for j in range(3):ax.text(j,i,f'{arr[i,j]:.4f}',ha='center',va='center')
            ax.set_title(T('Selected-feature odds ratios per one training SD','所选变量每增加一个训练标准差的优势比'));fig.colorbar(im,ax=ax,shrink=.75);save(fig,'odds_ratios')
            fig,axes=plt.subplots(1,2,figsize=(11,4.1),layout='constrained');met=v['metrics'];d=met[met.Task.eq('magnitude')].copy()
            axes[0].barh(range(3),np.sqrt(d.CV_Loss),color=['#aab3bd',ORANGE,BLUE]);axes[0].set_yticks(range(3),T(['Historical mean','GDP lags (OLS)','Full LASSO'],['历史均值','GDP 滞后（OLS）','完整 LASSO']));axes[0].invert_yaxis();axes[0].set_title(T('Temporal CV RMSE','时间交叉验证 RMSE'))
            dt=d[d.Test_RMSE.notna()];axes[1].barh(range(2),dt.Test_RMSE,color=['#aab3bd',BLUE]);axes[1].set_yticks(range(2),T(['Historical mean','Full LASSO'],['历史均值','完整 LASSO']));axes[1].invert_yaxis();axes[1].set_title(T('Held-out test RMSE','独立测试集 RMSE'))
            for ax in axes:
                ax.set_xlabel(T('Percentage points; lower is better','百分点，越低越好'));ax.set_xlim(0,.52)
                for patch in ax.patches:ax.text(patch.get_width()+.008,patch.get_y()+patch.get_height()/2,f'{patch.get_width():.6f}',va='center',fontsize=9)
            save(fig,'magnitude_comparison')
            annual=v['annual'];fig,axes=plt.subplots(2,1,figsize=(11,6),sharex=True,layout='constrained')
            for ax,p in zip(axes,['Alberta','Ontario']):
                d=annual[annual.Province.eq(p)];ax.bar(d.Year,d.Payoff_Difference,color=np.where(d.Payoff_Difference.gt(0),GREEN,RED));ax.axhline(0,color=INK,lw=.8);ax.axvline(2020.5,color=INK,ls='--',lw=1);ax.set_title(p);ax.set_ylabel(T('Proxy-score difference','代理分数差'));ax.ticklabel_format(axis='y',style='plain')
            axes[-1].set_xticks(range(2008,2025));axes[-1].set_xlabel(T('Year; test period begins in 2021','年份；2021 年起为测试期'));fig.suptitle(T('Numerical candidate minus raw historical allocation','数值候选配置减去原始历史配置'));save(fig,'annual_payoffs')
            alloc=v['allocations'];sectors=alloc.Sector.drop_duplicates().tolist();fig,axes=plt.subplots(1,2,figsize=(11.5,7),sharey=True,layout='constrained');vmax=float(alloc.Difference_pp.abs().max())
            for ax,p in zip(axes,['Alberta','Ontario']):
                d=alloc[alloc.Province.eq(p)].pivot(index='Sector',columns='Year',values='Difference_pp').reindex(sectors)
                im=ax.imshow(d,aspect='auto',cmap='RdYlGn',vmin=-vmax,vmax=vmax);ax.set_xticks(range(17),d.columns,rotation=90);ax.set_yticks(range(20),['NAICS '+re.search(r'\[([^]]+)\]',x).group(1) for x in sectors],fontsize=9);ax.set_title(p)
            fig.colorbar(im,ax=axes,shrink=.8,label=T('Share difference (pp)','投资份额差（百分点）'));fig.suptitle(T('Candidate allocation minus historical allocation','候选投资配置与历史配置之差'));save(fig,'allocation_changes')
            d=alloc[alloc.Year.eq(2024)];fig,axes=plt.subplots(1,2,figsize=(11.5,7),sharey=True,layout='constrained')
            for ax,p in zip(axes,['Alberta','Ontario']):
                dd=d[d.Province.eq(p)].set_index('Sector').reindex(sectors);y=np.arange(20)
                ax.barh(y-.18,dd.Historical_Share*100,height=.36,color='#b8c2ca',label=T('Historical','历史'));ax.barh(y+.18,dd.Equilibrium_Share*100,height=.36,color=BLUE if p=='Alberta' else ORANGE,label=T('Candidate','候选'))
                ax.set_yticks(y,['NAICS '+re.search(r'\[([^]]+)\]',x).group(1) for x in sectors],fontsize=9);ax.invert_yaxis();ax.set_title(p);ax.set_xlabel(T('Investment share (%)','投资份额（%）'));ax.legend(fontsize=9)
            fig.suptitle(T('2024 model allocations (raw historical benchmark)','2024 年模型配置（原始历史比较基准）'));save(fig,'allocation_2024')
    return figdir

def fmt(x,d=6):
    if pd.isna(x):return '—'
    if isinstance(x,(bool,np.bool_)):return '✓' if x else '✗'
    if isinstance(x,(float,np.floating)):return f'{x:.{d}f}'
    return str(x)

def table(rows,headers):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def figure(root,name,lang,caption):
    a=Path(root)/'.cache/figures';file=a/(name+('_zh' if lang=='zh' else '')+'.png')
    if not file.exists():file=a/(name+'.png')
    src=base64.b64encode(file.read_bytes()).decode('ascii')
    return '<figure><img src="data:image/png;base64,'+src+'" alt="'+html.escape(caption)+'" loading="lazy"><figcaption>'+html.escape(caption)+'</figcaption></figure>'

def body(root,v,lang):
    zh=lang=='zh';T=lambda en,cn:cn if zh else en
    s=v['summary'];m=v['metrics'];budget=v['budget']
    fig=lambda name,caption:figure(root,name,lang,caption)
    title=T('Capital investment and provincial GDP shares','资本投资与省级 GDP 份额')
    nav=[('data',T('Data','数据')),('models',T('Models','模型')),('game',T('Allocation game','投资博弈')),('limits',T('Discussion','讨论')),('appendix',T('Methods and files','方法与文件'))]
    out='<header><div class="eyebrow">STAT562 · Group 2</div><h1>'+title+'</h1><p class="lead">'+T('We study whether sectoral investment helps predict changes in provincial GDP shares, then compare investment allocations for Alberta and Ontario using the fitted models.','我们研究行业投资能否帮助预测省级 GDP 份额变化，并用拟合模型比较阿尔伯塔与安大略的投资配置。')+'</p><p class="meta">Stephanie Daniella Hernandez Prado · Ha Nguyen · Elena Yin · Yuning Bao<br>University of Alberta</p><nav>'+''.join(f'<a href="#{key}-{lang}">{label}</a>' for key,label in nav)+'</nav></header>'
    out+=f'<section id="data-{lang}"><h2>'+T('1. Data','1. 数据')+'</h2><p>'+T('The investment data cover ten provinces and 20 main NAICS sectors from 2006–2026: 4,200 records, including 538 missing amounts. GDP data cover 2006–2024. Each province’s GDP share uses the ten-province total as its denominator.','投资数据涵盖十个省、20 个 NAICS 主行业和 2006–2026 年，共 4,200 条记录，其中 538 条金额缺失。GDP 数据覆盖 2006–2024 年，各省份额以十省 GDP 合计为分母。')+'</p><p>'+T('Missing amounts are filled by interpolation and edge extrapolation. The entirely missing PEI mining series is assigned zero. Budget adjustment changes only imputed amounts, reducing mean absolute budget error from 0.9870% to 0.0005%.','缺失金额通过插值和首尾外推填补，PEI 采矿业整段缺失序列按零值处理。预算调整只改变估算金额，平均绝对预算误差从 0.9870% 降至 0.0005%。')+'</p></section>'
    out+=f'<section id="models-{lang}"><h2>'+T('2. Predictive models','2. 预测模型')+'</h2><p>'+T('The analysis uses 170 province-year observations: 130 for training (2008–2020) and 40 for testing (2021–2024). The 42 inputs consist of 20 own-sector shares, 20 external-sector shares, the previous GDP share and the previous share change.','建模样本共 170 条省—年记录，其中 2008–2020 年的 130 条用于训练，2021–2024 年的 40 条用于测试。42 个输入包括 20 个本省行业份额、20 个外省行业份额、上一年 GDP 份额和上一年份额变化。')+'</p><h3>'+T('Direction of change','变化方向')+'</h3><p>'+T('Multinomial logistic LASSO predicts Decrease, Stable or Increase. Stable includes changes between −0.05 and +0.05 percentage points, including both boundaries.','多项 logistic LASSO 预测下降、稳定和上升三类。份额变化在 −0.05 至 +0.05 个百分点之间（含边界）归为稳定。')+'</p>'
    d=m[m.Task.eq('trend')];names=T(['Uniform probabilities','Historical frequencies','Multinomial LASSO'],['均匀概率','历史类别频率','多项 logistic LASSO'])
    out+=table([[names[i],fmt(r.Test_Loss),'—' if pd.isna(r.Test_Accuracy) else f'{r.Test_Accuracy:.1%}'] for i,(_,r) in enumerate(d.iterrows())],T(['Model','Test Log loss','Test accuracy'],['模型','测试 Log loss','测试准确率']))
    out+='<p>'+T('The LASSO model improves log loss against the simple baselines, but identifies only one of the 16 observed decreases. Its quadratic weighted kappa is −0.0435.','LASSO 的 Log loss 优于两个简单基线，但 16 次真实下降中只正确识别 1 次，二次加权 kappa 为 −0.0435。')+'</p>'
    out+=fig('confusion',T('Rows: observed class. Columns: predicted class.','行表示真实类别，列表示预测类别。'))
    out+='<h3>'+T('Size of change','变化幅度')+'</h3><p>'+T(f'Linear LASSO predicts absolute share changes for all observations. In temporal validation, its MSE is {s["cv_incremental_mse_reduction"]:.2%} lower than GDP-lags OLS. Test RMSE is {s["test_magnitude_rmse"]:.6f} percentage points, compared with 0.428699 for the historical mean.',f'线性 LASSO 预测全部样本的绝对份额变化。在时间交叉验证中，MSE 比 GDP 滞后 OLS 低 {s["cv_incremental_mse_reduction"]:.2%}；测试 RMSE 为 {s["test_magnitude_rmse"]:.6f} 个百分点，历史均值基线为 0.428699。')+'</p>'
    out+=fig('magnitude_comparison',T('The GDP-lags comparison is available for cross-validation only.','GDP 滞后模型的比较仅在交叉验证中报告。'))
    out+='<details><summary>'+T('Coefficients and full metrics','系数与详细指标')+'</summary>'
    d=m[m.Task.eq('magnitude')];names=T(['Historical mean','GDP lags (OLS)','Linear LASSO'],['历史均值','GDP 滞后（OLS）','线性 LASSO'])
    out+=table([[names[i],fmt(r.CV_Loss),fmt(r.Test_Loss)] for i,(_,r) in enumerate(d.iterrows())],T(['Model','CV MSE','Test MSE'],['模型','验证 MSE','测试 MSE']))
    out+='<p>'+T(f'The selected penalties are C = {s["C"]:.7f} and alpha = {s["alpha"]:.1f}. The models retain five direction predictors and six magnitude predictors.',f'所选惩罚参数为 C = {s["C"]:.7f}、alpha = {s["alpha"]:.1f}，方向模型保留 5 个变量，幅度模型保留 6 个变量。')+'</p>'
    out+=fig('odds_ratios',T('Odds ratios for a one-standard-deviation increase in each selected predictor. Fixed-budget reallocations require changing more than one share.','所选变量增加一个训练标准差时的优势比。固定预算下的行业调配需要同时改变多个份额。'))
    for task,label in [('magnitude',T('Magnitude predictors','幅度模型变量'))]:
        out+='<p>'+label+'：</p><ul>'+''.join('<li>'+html.escape(feature_label(x,zh))+'</li>' for x in s['selected_features'][task])+'</ul>'
    out+='</details></section>'
    out+=f'<section id="game-{lang}"><h2>'+T('3. Alberta–Ontario allocation game','3. 阿尔伯塔—安大略投资博弈')+'</h2><p>'+T('Each province reallocates a fixed annual budget across 20 sectors, within its training-period sector bounds. The other eight provinces keep their observed investments. The payoff combines the predicted magnitude with the difference between upward and downward probabilities.','两省在训练期行业份额边界内，把固定年度预算分配到 20 个行业，其余八省保持观测到的投资。收益指标由预测幅度和上涨、下跌概率之差构成。')+'</p><p class="formula">U = max(0, predicted magnitude) × [P(Increase) − P(Decrease)]</p>'
    it=v['iterations'];out+='<p>'+T(f'All 17 annual games met the numerical stopping criterion after one iteration. The largest estimated unilateral improvement was {it.Max_Gap.max():.2e}. The table compares the candidate with the raw historical allocation.',f'17 个年度博弈均在一次迭代后达到数值停止条件，最大估计单方改进为 {it.Max_Gap.max():.2e}。下表以原始历史配置为比较基准。')+'</p>'
    out+=table([[r.Province,f'{int(r.Years_With_Higher_Payoff)}/{int(r.Total_Years)}',fmt(r.Mean_Payoff_Difference),f'{int(r.Test_Years_With_Higher_Payoff)}/{int(r.Test_Years)}'] for _,r in v['game_summary'].iterrows()],T(['Province','Years above history','Mean payoff difference','Test years above history'],['省份','高于历史的年份数','平均收益指标差','测试期高于历史的年份数']))
    out+=fig('annual_payoffs',T('Positive bars favor the candidate. The dashed line separates training and testing years.','正柱表示候选指标较高，虚线区分训练期与测试期。'))
    out+=f'<div class="year-view" data-report-lang="{lang}"><label>'+T('Annual results: ','年度结果：')+f'<select class="game-year" aria-label="{T("Game year","博弈年份")}">'+''.join(f'<option value="{y}"'+(' selected' if y==2024 else '')+f'>{y}</option>' for y in range(2008,2025))+'</select></label><div class="annual-detail" aria-live="polite"></div></div>'
    out+='<details><summary>'+T('Sector allocation differences','行业配置差异')+'</summary>'+fig('allocation_changes',T('Candidate share minus historical share, in percentage points.','候选配置减去历史配置，单位为百分点。'))+'</details></section>'
    out+=f'<section id="limits-{lang}"><h2>'+T('4. Discussion','4. 讨论')+'</h2><p>'+T('Investment composition adds information for magnitude prediction in validation, while direction classification remains weak. The allocation game gives a way to compare strategies under the fitted models. Its practical value depends on stronger predictive evidence.','投资结构在验证中为幅度预测提供了额外信息，方向分类能力仍较弱。配置博弈提供了一种在拟合模型内比较策略的方法，其实际用途取决于更充分的预测证据。')+'</p><ul>'
    limits=T(['Imputation uses the full period and may draw on future observations. Investment and GDP are contemporaneous, so the results describe retrospective associations rather than advance forecasts or causal policy effects.','The test period has only four years, and pooled coefficients may miss differences between provinces. The held-out comparison with a GDP-history-only model is not reported.','Payoffs are model proxies. Similar upward and downward probabilities can cancel. Local numerical convergence does not establish global optimality or uniqueness, and historical allocations may fall outside the candidate bounds.'],['填补使用完整时期，可能涉及未来观测；投资与 GDP 又来自同一年，因此结果反映回顾性关联，不能直接解释为提前预测或因果政策效果。','测试期仅四年，合并系数可能忽略省际差异；报告也未给出相对仅 GDP 历史模型的独立测试对照。','收益是模型代理指标，上涨与下跌概率接近时可能相互抵消。局部数值收敛不能证明全局最优或唯一性，历史配置也可能不满足候选配置的边界。'])
    out+=''.join('<li>'+x+'</li>' for x in limits)+'</ul></section>'
    out+=f'<section id="appendix-{lang}"><h2>'+T('5. Methods and files','5. 方法与文件')+'</h2><details><summary>'+T('Data preparation and model fitting','数据处理与模型拟合')+'</summary><p>'+T('Interpolation is performed separately within each province-sector series. End gaps use the first or last three available points after interpolation, with negative extrapolations set to zero. Budget adjustment scales imputed values when the residual budget is nonnegative and the imputed total is positive; reported amounts remain fixed.','插值在各省、各行业内分别进行。首尾缺失值用插值后最早或最晚三个可用点外推，负值设为零。当剩余预算非负、估算金额合计为正时，对估算值同比例调整，原始观测金额固定。')+'</p>'
    names=T(['Before imputation','Initial interpolation','Additional interpolation','Extrapolation','Zero assumption'],['填补前','初次插值','补充插值','外推','零值假设'])
    out+=table([[names[i],int(r.Values_Imputed),int(r.Remaining_Missing)] for i,(_,r) in enumerate(v['stages'].iterrows())],T(['Stage','Filled','Still missing'],['阶段','填补数','剩余缺失']))
    out+=fig('budget_consistency',T('Budget errors before and after adjustment.','预算调整前后的误差。'))
    out+='<p>'+T('Each of three expanding-window folds fits its own scaler. C and alpha each have 50 candidates; mean validation loss gives each fold equal weight. The direction model uses saga with seed 96 and 20,000 maximum iterations. Linear LASSO uses the same iteration limit and tolerance 10⁻⁶. Magnitude predictions are clipped at zero only in the game.','三组扩展窗口各自拟合标准化器。C 和 alpha 各有 50 个候选值，验证损失按折等权平均。方向模型使用 saga、随机种子 96 和最多 20,000 次迭代；线性 LASSO 采用相同迭代上限和 10⁻⁶ 容差。幅度预测仅在博弈中截断为非负。')+'</p>'
    out+=fig('temporal_validation',T('Training, validation and test years.','训练、验证与测试年份。'))+fig('regularization',T('Penalty selection using temporal validation; vertical axes are zoomed.','按时间验证选择惩罚参数，纵轴为局部放大。'))
    out+='<p>'+T('The game alternates Alberta and Ontario best responses using one feasible start per SLSQP call, maxiter 1000 and ftol 10⁻¹². The stopping threshold is a maximum estimated unilateral gain of 10⁻⁶, with at most 100 outer iterations.','博弈交替求解两省最优反应，每次 SLSQP 使用一个可行起点，maxiter 为 1000、ftol 为 10⁻¹²。最大估计单方收益增量不超过 10⁻⁶ 时停止，外循环最多 100 次。')+'</p></details>'
    links=[('results/models/metrics.csv',T('Model metrics','模型指标')),('results/models/predictions.csv',T('Test predictions','逐行预测')),('results/game/annual_results.csv',T('Annual game results','年度博弈结果')),('results/game/allocations.csv',T('Sector allocations','行业配置')),('results/data/reconstruction_audit.csv',T('Data preparation records','数据处理记录')),('reference/report.pdf',T('Full report','完整报告'))]
    out+='<ul>'+''.join(f'<li><a href="{path}">{label}</a></li>' for path,label in links)+'</ul><p class="caption">'+T('The report identifies Statistics Canada tables 34-10-0035-01 and 36-10-0221-01 as the sources, with amounts in millions of CAD. Download dates, revisions, exact GDP price basis and investment status definitions remain unconfirmed.','报告列出的数据来源为 Statistics Canada 表 34-10-0035-01 与 36-10-0221-01，金额单位为百万加元。下载日期、修订批次、GDP 的具体价格口径和投资状态定义尚待确认。')+'</p></section>'
    out+='<footer>STAT562 · University of Alberta</footer>'
    return out

CSS='''
:root{--ink:#203144;--muted:#5d6c7b;--line:#dce3e9;--accent:#285c78}*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:90px}body{margin:0;background:white;color:var(--ink);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;line-height:1.8}main{max-width:1080px;margin:auto;padding:44px 32px 64px}[hidden]{display:none!important}.language-bar{position:sticky;top:0;z-index:10;background:#fff;border-bottom:1px solid var(--line)}.language-inner{max-width:1080px;margin:auto;display:flex;justify-content:space-between;align-items:center;padding:10px 32px;gap:20px}.language-label{font-size:14px;color:var(--muted)}button,select{font:inherit;min-height:44px;border:1px solid var(--line);border-radius:5px;background:#fff;color:var(--ink);padding:8px 18px;cursor:pointer}button[aria-pressed=true]{background:var(--ink);color:white}button:focus-visible,select:focus-visible{outline:3px solid #669bb9;outline-offset:3px}header{border-bottom:2px solid var(--ink);padding-bottom:26px}.eyebrow{font-size:13px;letter-spacing:.08em;color:var(--muted)}h1{font-size:34px;line-height:1.3;letter-spacing:-.025em;margin:10px 0 18px}.lead{font-size:19px;max-width:950px}.meta,.caption,figcaption,footer{font-size:13px;color:var(--muted)}nav{display:flex;flex-wrap:wrap;gap:10px 26px;margin-top:22px}a{color:var(--accent);text-underline-offset:4px}section{padding:26px 0 12px}h2{font-size:24px;line-height:1.4}h3{font-size:20px;margin-top:28px}p{margin:13px 0}.table-wrap{overflow-x:auto;margin:18px 0}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:right;vertical-align:top}th{background:#f1f5f8}th:first-child,td:first-child{text-align:left}figure{margin:25px 0}img{width:100%;height:auto;display:block}figcaption{margin-top:8px}.note,.formula{background:#f5f8fa;border-left:3px solid #6d91a8;padding:14px 18px;margin:22px 0}.formula{font-size:18px;overflow-wrap:anywhere}details{border-top:1px solid var(--line);padding:16px 0}summary{cursor:pointer;font-weight:600}li{margin:7px 0}footer{border-top:1px solid var(--line);padding-top:20px;margin-top:30px}.year-view{background:#f5f8fa;padding:18px;margin:24px 0}.annual-detail{margin-top:14px}.annual-detail p{font-size:13px;color:var(--muted)}@media(max-width:650px){main{padding:28px 18px}.language-inner{padding:10px 18px}h1{font-size:28px}.lead{font-size:17px}th,td{padding:8px;font-size:12px}nav{gap:10px 18px}.language-label{max-width:50%}}@media print{.language-bar,nav{display:none}main{max-width:none;padding:0}details{break-inside:avoid}h2,h3{break-after:avoid}figure{break-inside:avoid}}
'''

def build_report(root,regenerate_figures=True):
    root=Path(root);v=read_views(root)
    if regenerate_figures or not (root/'.cache/figures/annual_payoffs.png').exists():make_figures(root)
    content=''.join(f'<main id="report-{lang}" lang="'+('zh-CN' if lang=='zh' else 'en')+'"'+(' hidden' if lang=='en' else '')+'>'+body(root,v,lang)+'</main>' for lang in ['zh','en'])
    annual=v['annual'].to_dict('records');payload=json.dumps(annual,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    script='''
(()=>{'use strict';const data=JSON.parse(document.getElementById('annual-results').textContent);const controls=[...document.querySelectorAll('[data-language]')];
function yearView(box){const lang=box.dataset.reportLang;const zh=lang==='zh';const year=Number(box.querySelector('select').value);const rows=data.filter(r=>r.Year===year);const headings=zh?['省份','历史代理分数','候选代理分数','差值']:['Province','Historical proxy','Candidate proxy','Difference'];const container=box.querySelector('.annual-detail');container.replaceChildren();const wrap=document.createElement('div');wrap.className='table-wrap';const table=document.createElement('table');const tr=document.createElement('tr');for(const h of headings){const th=document.createElement('th');th.textContent=h;tr.append(th);}const thead=document.createElement('thead');thead.append(tr);table.append(thead);const tbody=document.createElement('tbody');for(const r of rows){const tr=document.createElement('tr');for(const v of [r.Province,r.Historical_Payoff.toFixed(6),r.Equilibrium_Payoff.toFixed(6),r.Payoff_Difference.toFixed(6)]){const td=document.createElement('td');td.textContent=v;tr.append(td);}tbody.append(tr);}table.append(tbody);wrap.append(table);container.append(wrap);const p=document.createElement('p');}
for(const box of document.querySelectorAll('.year-view')){box.querySelector('select').addEventListener('change',()=>yearView(box));yearView(box);}
function language(lang){lang=lang==='en'?'en':'zh';for(const l of ['zh','en'])document.getElementById('report-'+l).hidden=l!==lang;controls.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.language===lang)));document.documentElement.lang=lang==='en'?'en':'zh-CN';document.title=lang==='en'?'STAT562 | Capital investment':'STAT562｜资本投资与 GDP 份额';try{localStorage.setItem('stat562-pdf-language',lang);}catch(e){}}
controls.forEach(b=>b.addEventListener('click',()=>language(b.dataset.language)));let initial='zh';try{initial=localStorage.getItem('stat562-pdf-language')||initial;}catch(e){}const requested=new URLSearchParams(location.search).get('lang');if(['zh','en'].includes(requested))initial=requested;language(initial);})();
'''
    report='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>STAT562｜资本投资与 GDP 份额</title><style>'+CSS+'</style></head><body><div class="language-bar"><div class="language-inner"><span class="language-label">STAT562 · 语言 / Language</span><div role="group" aria-label="中文 / English"><button type="button" data-language="zh" aria-pressed="true">中文</button> <button type="button" data-language="en" aria-pressed="false">English</button></div></div></div>'+content+'<script type="application/json" id="annual-results">'+payload+'</script><script>'+script+'</script></body></html>'
    path=root/'START_HERE.html';path.write_text(report,encoding='utf-8');return path
