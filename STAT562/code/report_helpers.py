"""Create tables, figures and a factual report from completed actual-data runs."""
from pathlib import Path
import json,pickle,hashlib,html,base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import accuracy_score,f1_score,log_loss

NAMES={'baseline':'Historical mean / frequency','lags':'GDP lags only','own':'GDP lags + own investment','full':'GDP lags + own + external investment'}

def verify_and_summarize(root):
    root=Path(root); out=root/'results'
    with open(out/'model_state.pkl','rb') as f: state=pickle.load(f)
    from game import Game
    b=state['bundles']['main']; g=Game(b,state['shares'],state['totals'])
    checks=[]
    manifest=json.loads((out/'input_manifest.json').read_text())
    for file in manifest['inputs']:
        checks.append({'Check':'Input SHA256 '+file['name'],'Passed':hashlib.sha256((root/'data'/file['name']).read_bytes()).hexdigest()==file['sha256'],'Maximum_Error':0})
    expected=['Own_'+s for s in state['shares'].columns]+['External_'+s for s in state['shares'].columns]+['GDP_Share_Lag1','GDP_Share_Change_Lag1']
    checks.append({'Check':'Main model retains 20 own shares, 20 external shares and both GDP lag predictors',
                   'Passed':len(b['specs']['full'])==42 and set(b['specs']['full'])==set(expected),'Maximum_Error':0})
    max_feature_error=0.;max_payoff_error=0.
    for y in sorted(b['panel'].Year.unique()):
        a=state['shares'].loc[(y,'Alberta')].to_numpy();o=state['shares'].loc[(y,'Ontario')].to_numpy()
        for p,w,v in [('Alberta',a,o),('Ontario',o,a)]:
            c,A,D=g.affine[int(y),p];x=c+A@w+D@v
            actual=b['panel'].loc[b['panel'].Year.eq(y)&b['panel'].Province.eq(p),b['specs']['full']]
            max_feature_error=max(max_feature_error,float(np.max(np.abs(x-actual.to_numpy()[0]))))
            tm=b['models']['full','trend'];mm=b['models']['full','magnitude']
            q=dict(zip(tm.classes_,tm.predict_proba(actual)[0]))
            expected=max(0.,float(mm.predict(actual)[0]))*(q['Increase']-q['Decrease'])
            max_payoff_error=max(max_payoff_error,abs(expected-g.value(w,v,y,p)))
    checks.extend([{'Check':'Game feature vectors agree with actual panel','Passed':max_feature_error<1e-12,'Maximum_Error':max_feature_error},
                   {'Check':'Analytical payoff agrees with sklearn predictions','Passed':max_payoff_error<1e-10,'Maximum_Error':max_payoff_error}])
    future=pd.read_csv(out/'future_invariance_checks.csv')
    checks.append({'Check':'Removing actual future records leaves earlier inputs unchanged','Passed':bool(future.Passed.all()),'Maximum_Error':float(future.Max_Share_Difference.max())})
    gradient=pd.read_csv(out/'actual_input_gradient_checks.csv')
    checks.append({'Check':'Analytical gradient matches numerical differentiation at actual inputs','Passed':bool(gradient.Max_Absolute_Gradient_Error.lt(1e-7).all()),'Maximum_Error':float(gradient.Max_Absolute_Gradient_Error.max())})
    alloc=pd.read_csv(out/'game_allocations.csv')
    sums=alloc.groupby(['Variant','Year','Province']).Candidate.sum()
    checks.append({'Check':'Candidate strategies sum to one and respect bounds','Passed':bool(np.allclose(sums,1,atol=1e-8) and alloc.Candidate.ge(alloc.Lower-1e-8).all() and alloc.Candidate.le(alloc.Upper+1e-8).all()),'Maximum_Error':float(abs(sums-1).max())})
    audit=pd.read_csv(out/'capital_reconstruction_audit.csv')
    observed=audit[~audit.Estimated]
    raw=pd.read_csv(root/'data'/'Capital_Expenditures_2006_2026.csv')
    raw['Code']=raw.Industry.str.extract(r'\[([0-9]+(?:-[0-9]+)?)\]')
    joined=observed.merge(raw,on=['Year','Province','Code'],validate='one_to_one')
    err=float(abs(joined.Original_Million_CAD-joined.Capital_Expenditures_Million_CAD).max())
    checks.append({'Check':'Observed amounts in reconstruction audit exactly preserve raw CSV values','Passed':err<1e-12,'Maximum_Error':err})
    # Per-province performance is explicitly based on only four observations each.
    per=[]
    pr=b['predictions']; tr=pr[(pr.Task=='trend')&(pr.Spec=='full')]
    for p,df in tr.groupby('Province'):
        per.append({'Province':p,'N':len(df),'Accuracy':accuracy_score(df.Trend,df.Prediction),
                    'Macro_F1':f1_score(df.Trend,df.Prediction,labels=['Decrease','Increase','Stable'],average='macro',zero_division=0),
                    'Log_Loss':log_loss(df.Trend,df[['P_Decrease','P_Increase','P_Stable']].to_numpy(),labels=['Decrease','Increase','Stable'])})
    pd.DataFrame(per).to_csv(out/'main_per_province_classification.csv',index=False)
    # Coefficients are penalized estimates. Reallocation changes TWO included
    # shares in the 42-input main model. Contrast beta_j-beta_reference in each
    # class before contrasting classes. Sector 91 is included, not omitted.
    co=[]
    for (spec,task),pipe in b['models'].items():
        features=b['specs'][spec]; B=np.atleast_2d(pipe[-1].coef_); rawcoef=B/pipe[0].scale_[None,:]
        labels=list(pipe[-1].classes_) if task=='trend' else [task]
        for k,label in enumerate(labels):
            for j,f in enumerate(features): co.append({'Spec':spec,'Task':task,'Response':label,'Feature':f,'Standardized_Coefficient':B[k,j],'Original_Unit_Coefficient':rawcoef[k,j],'Selected':abs(B[k,j])>1e-8})
    pd.DataFrame(co).to_csv(out/'main_coefficients.csv',index=False)
    pipe=b['models']['full','trend'];B=pipe[-1].coef_/pipe[0].scale_[None,:];ix={c:i for i,c in enumerate(pipe[-1].classes_)}
    ors=[];max_or_error=0.;features=b['specs']['full'];x=b['train'][features].iloc[[0]].copy()
    base_log=pipe.predict_log_proba(x)[0]
    for j,f in enumerate(b['specs']['full']):
        if not f.startswith(('Own_','External_')): continue
        reference=f.split('_',1)[0]+'_91'
        if f==reference: continue
        reference_index=features.index(reference)
        delta=.01*(B[:,j]-B[:,reference_index])
        changed=x.copy();changed.loc[:,f]+=.01;changed.loc[:,reference]-=.01
        actual_delta=pipe.predict_log_proba(changed)[0]-base_log
        ratios={}
        for first,second in [('Increase','Stable'),('Decrease','Stable'),('Increase','Decrease')]:
            analytic=delta[ix[first]]-delta[ix[second]]
            calculated=actual_delta[ix[first]]-actual_delta[ix[second]]
            max_or_error=max(max_or_error,float(abs(analytic-calculated)))
            ratios['OR_'+first+'_vs_'+second]=np.exp(analytic)
        ors.append({'Feature':f,'Reference_Sector':'91','Reference_Is_Omitted':False,'Reallocation_pp':1,**ratios})
    pd.DataFrame(ors).to_csv(out/'reallocation_odds_ratios.csv',index=False)
    checks.append({'Check':'Reallocation odds ratios agree with changing both included investment shares',
                   'Passed':max_or_error<1e-10,'Maximum_Error':max_or_error})
    pd.DataFrame(checks).to_csv(out/'verification_checks.csv',index=False)
    if not all(r['Passed'] for r in checks): raise AssertionError('A numerical verification check failed.')
    summary=pd.read_csv(out/'game_summary.csv');feas=pd.read_csv(out/'historical_feasibility.csv')
    starts=pd.read_csv(out/'game_multistart_allocations.csv')
    boot=pd.read_csv(out/'game_bootstrap_uncertainty.csv')
    bootstrap_summary=[]
    for p,df in boot.groupby('Province'):
        for variable in ['Fixed_Strategy_Difference_From_Projected_Historical','Reoptimized_Difference_From_Projected_Historical','Strategy_L2_From_Main']:
            z=df[variable].dropna()
            bootstrap_summary.append({'Province':p,'Quantity':variable,'N_Resamples':len(z),'Median':float(z.median()),'P025':float(z.quantile(.025)),'P975':float(z.quantile(.975))})
    pd.DataFrame(bootstrap_summary).to_csv(out/'game_bootstrap_summary.csv',index=False)
    result={'actual_input_validation_passed':True,'processed_capital_rows':len(audit),'estimated_capital_rows':int(audit.Estimated.sum()),
            'estimates_from_own_past':int(audit.Method.eq('estimated_own_last_share').sum()),
            'estimates_from_observed_peers':int(audit.Method.eq('estimated_current_observed_peer_median').sum()),
            'train_rows':len(b['train']),'test_rows':len(b['test']),'full_predictors':len(b['specs']['full']),
            'predictor_names':b['specs']['full'],'own_predictors':20,'external_predictors':20,
            'gdp_lag_predictors':['GDP_Share_Lag1','GDP_Share_Change_Lag1'],
            'omitted_reference_in_main':None,'numerical_check_count':len(checks),
            'main_annual_games':int(summary.Variant.eq('minmax_proxy').sum()),
            'main_games_passing_numerical_checks':int(summary.loc[summary.Variant.eq('minmax_proxy'),'Passed_Local_And_Sampled_Checks'].sum()),
            'historically_infeasible_2024':feas[feas.Variant.eq('minmax_proxy')&feas.Year.eq(2024)].to_dict('records'),
            'all_numerical_checks_passed':True,'global_proxy_equilibrium_certificate':False,
            'source_metadata_still_required':['Statistics Canada table identifiers','Download date and data vintage','GDP price basis/units and capital reporting category definitions'],
            'original_notebook_reproduction':json.loads((out/'original_reproduction_metrics.json').read_text()) if (out/'original_reproduction_metrics.json').exists() else None}
    (out/'findings.json').write_text(json.dumps(result,indent=2))
    return result

def figures(root):
    root=Path(root);out=root/'results';figdir=out/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    metrics=pd.read_csv(out/'all_model_metrics.csv');main=metrics[metrics.Experiment.eq('main')]
    specs=['baseline','lags','own','full']; colors=['#aab3bd','#4676a4','#58a493','#d38b42']
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
    for ax,task,col,title in [(axes[0],'trend','Log_Loss','Direction: test log loss'),(axes[1],'magnitude','RMSE','Magnitude: test RMSE (percentage points)')]:
        values=main[main.Task.eq(task)].set_index('Spec').reindex(specs)[col]
        ax.barh(np.arange(4),values,color=colors)
        ax.set_yticks(np.arange(4),[NAMES[x] for x in specs],fontsize=8)
        ax.invert_yaxis();ax.set_title(title,fontsize=11);ax.set_xlabel('Lower is better')
        ax.set_xlim(0,float(values.max())*1.17)
        for i,v in enumerate(values): ax.text(v+float(values.max())*.02,i,f'{v:.4f}',va='center',fontsize=9)
    predictors=json.loads((out/'findings.json').read_text())['full_predictors']
    fig.suptitle(f'Main model: {predictors} predictors\nActual 2021-2024 holdout: 40 province-year observations',fontsize=12)
    fig.savefig(figdir/'model_comparison.png',dpi=170);plt.close(fig)
    intervals=pd.read_csv(out/'paired_test_uncertainty.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
    for ax,task in zip(axes,['trend','magnitude']):
        d=intervals[intervals.Experiment.eq('main')&intervals.Task.eq(task)&intervals.Candidate.eq('full')&intervals.Year_Block_Length.eq(1)]
        y=np.arange(len(d));mean=d.Mean_Loss_Difference.to_numpy();lo=d.Lower_95.to_numpy();hi=d.Upper_95.to_numpy()
        ax.errorbar(mean,y,xerr=np.vstack([mean-lo,hi-mean]),fmt='o',capsize=4,color='#245d7e')
        ax.axvline(0,color='#ad6259',ls='--');ax.set_yticks(y,['Full minus '+NAMES[x] for x in d.Reference],fontsize=8)
        ax.set_title(task.capitalize());ax.set_xlabel('Mean test loss difference')
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    fig.suptitle('Conditional 95% year-cluster bootstrap intervals\nNegative favors full; only four test years',fontsize=12)
    fig.savefig(figdir/'paired_uncertainty.png',dpi=170);plt.close(fig)
    starts=pd.read_csv(out/'game_multistart_allocations.csv')
    starts=starts[starts.Variant.eq('minmax_proxy')&starts.Year.eq(2024)]
    fig,axes=plt.subplots(1,2,figsize=(10,5.8),layout='constrained')
    for ax,p in zip(axes,['Alberta','Ontario']):
        d=starts[starts.Province.eq(p)].pivot(index='Code',columns='Start',values='Share')*100
        d=d.reindex(sorted(d.index,key=lambda x:int(x.split('-')[0])))
        for start in d: ax.plot(d[start],np.arange(len(d)),marker='o',ms=3,lw=1,label=f'Start {start+1}',alpha=.8)
        ax.set_yticks(np.arange(len(d)),['NAICS '+x for x in d.index],fontsize=8);ax.invert_yaxis();ax.set_title(p);ax.set_xlabel('Investment allocation (%)');ax.legend(fontsize=8)
    fig.suptitle('2024 candidate allocations from different numerical starts\nSimilar numerical validity does not establish a unique allocation',fontsize=12)
    fig.savefig(figdir/'multistart_strategies.png',dpi=170);plt.close(fig)

