"""Consolidate existing result tables without changing the statistical analysis."""
from pathlib import Path
import hashlib,json,re,shutil
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def consolidate(source,destination):
    source=Path(source); destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    catalog={}; validations=[]
    def copied(filename,to):
        p=destination/to;p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/filename,p);catalog[filename]=str(to)
        assert digest(source/filename)==digest(p)
    def combined(pattern,to):
        files=sorted(source.glob(pattern)); assert files,pattern
        frames=[pd.read_csv(p) for p in files]
        result=pd.concat(frames,ignore_index=True)
        p=destination/to;p.parent.mkdir(parents=True,exist_ok=True)
        result.to_csv(p,index=False)
        for src in files:catalog[src.name]=str(to)
        reread=pd.read_csv(p)
        assert_frame_equal(result,reread,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-14)
        validations.append({'Check':'Merged '+pattern,'Source_Files':len(files),'Rows':len(result),'Passed':True})
    copied('all_model_metrics.csv',Path('models/metrics.csv'))
    copied('all_predictions.csv',Path('models/predictions.csv'))
    # These scenario exports repeat rows already in the all-scenario tables.
    for suffix,all_name in [('metrics','all_model_metrics.csv'),('predictions','all_predictions.csv')]:
        all_data=pd.read_csv(source/all_name)
        for f in sorted(source.glob('*_'+suffix+'.csv')):
            if f.name==all_name:continue
            scenario=f.name.removesuffix('_'+suffix+'.csv')
            part=pd.read_csv(f)
            expected=all_data[all_data.Experiment.eq(scenario)].reset_index(drop=True)[part.columns]
            assert_frame_equal(part,expected,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-14)
            catalog[f.name]='models/'+suffix+'.csv (identical scenario rows)'
        validations.append({'Check':'Deduplicated scenario '+suffix,'Source_Files':len(list(source.glob('*_'+suffix+'.csv'))),'Rows':len(all_data),'Passed':True})
    for pattern,to in [('*_tuning.csv','models/tuning.csv'),('*_stability.csv','models/temporal_selection.csv'),('*_class_report.csv','models/classification.csv')]:
        combined(pattern,Path(to))
    confusion=[]
    for f in sorted(source.glob('*_confusion.csv')):
        m=re.fullmatch(r'(.+)_(full|own|lags)_confusion.csv',f.name)
        if not m:raise ValueError('Unrecognized confusion export: '+f.name)
        d=pd.read_csv(f,index_col=0).rename_axis('Observed').reset_index().melt(id_vars='Observed',var_name='Predicted',value_name='Count')
        d.insert(0,'Experiment',m[1]);d.insert(1,'Spec',m[2]);confusion.append(d)
        catalog[f.name]='models/confusion.csv'
    pd.concat(confusion,ignore_index=True).to_csv(destination/'models/confusion.csv',index=False)
    copies={
        'paired_test_uncertainty.csv':'models/paired_uncertainty.csv',
        'bootstrap_feature_selection.csv':'models/bootstrap_selection.csv',
        'bootstrap_selection_frequency.csv':'models/bootstrap_frequency.csv',
        'main_coefficients.csv':'models/coefficients.csv',
        'reallocation_odds_ratios.csv':'models/reallocation_odds_ratios.csv',
        'main_per_province_classification.csv':'models/province_classification.csv',
        'capital_reconstruction_audit.csv':'data/reconstruction_audit.csv',
        'processed_investment_shares.csv':'data/processed_shares.csv',
        'future_invariance_checks.csv':'checks/future_information.csv',
        'verification_checks.csv':'checks/numerical_checks.csv',
        'game_allocations.csv':'game/allocations.csv',
        'game_multistart_allocations.csv':'game/multistart.csv',
        'game_iteration_traces.csv':'game/iterations.csv',
        'game_bootstrap_uncertainty.csv':'game/bootstrap.csv',
        'game_bootstrap_summary.csv':'game/bootstrap_summary.csv'}
    for name,to in copies.items():copied(name,Path(to))
    # Merge tables with the same game/province keys; duplicated columns must agree.
    keys=['Variant','Year','Province']
    merged=pd.read_csv(source/'game_comparisons.csv')
    game_sources=['game_comparisons.csv','historical_feasibility.csv','nash_validation.csv','game_summary.csv']
    for name in game_sources[1:]:
        right=pd.read_csv(source/name)
        merge_keys=keys if 'Province' in right else ['Variant','Year']
        overlap=[c for c in right if c in merged and c not in merge_keys]
        if overlap:
            comparison=merged[merge_keys+overlap].merge(right[merge_keys+overlap],on=merge_keys,suffixes=('_left','_right'))
            for col in overlap:
                assert comparison[col+'_left'].equals(comparison[col+'_right']), (name,col)
            right=right.drop(columns=overlap)
        merged=merged.merge(right,on=merge_keys,validate='one_to_one' if 'Province' in right else 'many_to_one')
    assert len(merged)==len(pd.read_csv(source/'game_comparisons.csv'))
    merged.to_csv(destination/'game/annual_results.csv',index=False)
    for name in game_sources:catalog[name]='game/annual_results.csv'
    provenance={}
    for f in sorted(source.glob('*.json')):
        provenance[f.stem]=json.loads(f.read_text());catalog[f.name]='provenance.json/'+f.stem
    provenance['actual_input_gradient_checks']=pd.read_csv(source/'actual_input_gradient_checks.csv').to_dict('records')
    catalog['actual_input_gradient_checks.csv']='provenance.json/actual_input_gradient_checks'
    provenance['organization']={'description':'Consolidated outputs of the completed actual-data rerun; computed rows and values retained without alteration.',
        'source_catalog':catalog,'source_sha256':{name:digest(source/name) for name in catalog},'consolidation_checks':validations}
    (destination/'provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    figdir=destination/'figures';figdir.mkdir(exist_ok=True)
    for p in sorted((source/'figures').glob('*.png')):
        shutil.copyfile(p,figdir/p.name);assert digest(p)==digest(figdir/p.name)
    remaining={p.name for p in source.iterdir() if p.is_file() and p.suffix in ['.csv','.json']}-set(catalog)
    if remaining:raise AssertionError('Unmapped source evidence: '+repr(remaining))
    return {'source_tables_and_metadata':len(catalog),'consolidated_tables_and_metadata':len(list(destination.rglob('*.csv')))+1,
            'checks':validations,'values_changed':False}

def read_views(root):
    root=Path(root);a=root/'appendix'
    provenance=json.loads((a/'provenance.json').read_text())
    if provenance['findings'].get('full_predictors')!=42:
        raise ValueError('Saved results are not the 42-predictor main specification. Run python run_project.py --recompute.')
    metrics=pd.read_csv(a/'models/metrics.csv'); main=metrics[metrics.Experiment.eq('main')]
    selection=pd.read_csv(a/'models/temporal_selection.csv')
    counts=selection.groupby(['Experiment','Spec']).Feature.nunique()
    names={'baseline':'Historical baseline','lags':'GDP lags only','own':'GDP lags + own investment','full':'GDP lags + own + external investment'}
    order=['baseline','lags','own','full']
    performance=main[main.Task.eq('trend')][['Spec','Log_Loss','Accuracy','Macro_F1']].merge(main[main.Task.eq('magnitude')][['Spec','RMSE']],on='Spec')
    performance=performance.set_index('Spec').reindex(order).reset_index()
    performance['Model']=performance.Spec.map(names)
    performance['Predictors']=performance.Spec.map(lambda spec:0 if spec=='baseline' else int(counts.loc[('main',spec)]))
    performance=performance[['Model','Predictors','Log_Loss','Accuracy','Macro_F1','RMSE']]
    uncertainty=pd.read_csv(a/'models/paired_uncertainty.csv')
    key_uncertainty=uncertainty[uncertainty.Experiment.eq('main')&uncertainty.Candidate.eq('full')&uncertainty.Reference.eq('lags')&uncertainty.Year_Block_Length.eq(1)]
    key_uncertainty=key_uncertainty[['Task','Mean_Loss_Difference','Lower_95','Upper_95']]
    annual=pd.read_csv(a/'game/annual_results.csv')
    game=annual[annual.Variant.eq('minmax_proxy')&annual.Year.eq(2024)][['Province','Historical_Feasible','Projected_Historical_Payoff','Candidate_Payoff','Difference_From_Feasible_Projected_Historical','Passed_Checks','Strategy_Distance_Across_Starts']]
    variants={'main':'Main: threshold 0.05 pp','epsilon_0025':'Threshold 0.025 pp','epsilon_010':'Threshold 0.10 pp','past_mean':'Past-mean reconstruction','observed_core':'Observed industry groups; no imputation','reference_public_admin':'Public administration reference (40 predictors)','reference_manufacturing':'Manufacturing reference (40 predictors)','investment_lag1':'Investment lagged one year'}
    sensitivity=metrics[metrics.Spec.eq('full')&metrics.Task.eq('trend')][['Experiment','Log_Loss','Accuracy']].merge(metrics[metrics.Spec.eq('full')&metrics.Task.eq('magnitude')][['Experiment','RMSE']],on='Experiment')
    sensitivity['Analysis']=sensitivity.Experiment.map(variants)
    if sensitivity.Analysis.isna().any():raise ValueError('Unlabeled sensitivity specification.')
    sensitivity['Predictors']=sensitivity.Experiment.map(lambda exp:int(counts.loc[(exp,'full')]))
    sensitivity=sensitivity[['Analysis','Predictors','Log_Loss','Accuracy','RMSE']]
    return {'provenance':provenance,'metrics':metrics,'performance':performance,'uncertainty':key_uncertainty,'game':game,'sensitivity':sensitivity,'annual':annual}

def verify_inputs(root):
    root=Path(root)
    meta=json.loads((root/'appendix/provenance.json').read_text())
    for record in meta['input_manifest']['inputs']:
        if digest(root/'data'/record['name'])!=record['sha256']:
            raise ValueError('Raw input has changed; rerun the analysis before reading its results: '+record['name'])
    return True
