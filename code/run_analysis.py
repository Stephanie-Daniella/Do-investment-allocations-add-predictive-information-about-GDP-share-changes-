"""Run the analysis on actual CSVs. A completed run is recorded only at the end."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('results/mplconfig').resolve()))
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import json
import pickle
import platform
import numpy as np
import pandas as pd
import scipy,sklearn,matplotlib
from analysis import (read_data,reconstruct,make_panel,fit_experiment,save_bundle_tables,
                      paired_intervals,parameter_uncertainty,future_invariance_check)

def run_models(root):
    root=Path(root); out=root/'results'; out.mkdir(exist_ok=True)
    (out/'run_status.json').write_text(json.dumps({'status':'running_models','completed':False},indent=2))
    capital,gdp,manifest=read_data(root/'data')
    manifest['environment']={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'matplotlib':matplotlib.__version__}
    manifest['design']={'train_years':'2008-2020','test_years':'2021-2024','epsilon_pp':.05,'reference_sector':None,
                        'main_predictors':'20 own investment shares + 20 external investment shares + GDP_Share_Lag1 + GDP_Share_Change_Lag1 = 42',
                        'reference_coding':'No omitted sector in the main model. Omitted public-administration/manufacturing shares are labeled sensitivity specifications.',
                        'imputation':'Past own observed shares, with same-year observed peer fallback and reported residual budget',
                        'analysis':'Retrospective contemporaneous association/prediction, not a causal policy evaluation',
                        'parameter_grid':'Original 50 log-spaced C and alpha values; exclude any candidate with a nonconverged fold',
                        'uncertainty':'Test year-block resampling conditional on fitted models; training block resampling at fixed tuned penalties',
                        'sensitivity_selection':'Report all prespecified variants. Do not choose a new headline model from test scores.'}
    (out/'input_manifest.json').write_text(json.dumps(manifest,indent=2))
    max_year=int(gdp.Year.max())
    shares,total,audit=reconstruct(capital,max_year)
    shares.to_csv(out/'processed_investment_shares.csv')
    audit.to_csv(out/'capital_reconstruction_audit.csv',index=False)
    future_invariance_check(capital,max_year).to_csv(out/'future_invariance_checks.csv',index=False)
    bundles={}; metrics=[]; preds=[]
    variants=[('main',.05,'last',False,None,0),
              ('epsilon_0025',.025,'last',False,None,0),
              ('epsilon_010',.10,'last',False,None,0),
              ('past_mean',.05,'mean',False,None,0),
              ('observed_core',.05,'last',True,'Other',0),
              ('reference_public_admin',.05,'last',False,'91',0),
              ('reference_manufacturing',.05,'last',False,'31-33',0),
              ('investment_lag1',.05,'last',False,None,1)]
    for name,epsilon,method,core,reference,lag in variants:
        ss,tt,aa=reconstruct(capital,max_year,method=method,core=core)
        panel,specs=make_panel(gdp,ss,tt,epsilon=epsilon,reference=reference,investment_lag=lag)
        if name=='main':
            expected=['Own_'+j for j in shares.columns]+['External_'+j for j in shares.columns]+['GDP_Share_Lag1','GDP_Share_Change_Lag1']
            assert set(specs['full'])==set(expected) and len(specs['full'])==42
        bundle=fit_experiment(panel,specs,name,out,only_full=name not in ['main','observed_core'],signed=name=='main')
        save_bundle_tables(bundle,out)
        metrics.append(bundle['metrics']); preds.append(bundle['predictions']); bundles[name]=bundle
        with open(out/'model_state.pkl','wb') as f: pickle.dump({'bundles':bundles,'shares':shares,'totals':total,'gdp':gdp},f)
    pd.concat(metrics,ignore_index=True).to_csv(out/'all_model_metrics.csv',index=False)
    combined=pd.concat(preds,ignore_index=True)
    combined.to_csv(out/'all_predictions.csv',index=False)
    paired_intervals(combined).to_csv(out/'paired_test_uncertainty.csv',index=False)
    selection,boot_models=parameter_uncertainty(bundles['main'],100)
    selection.to_csv(out/'bootstrap_feature_selection.csv',index=False)
    selection.groupby(['Task','Feature']).Selected.agg(['mean','count']).reset_index().to_csv(out/'bootstrap_selection_frequency.csv',index=False)
    with open(out/'bootstrap_models.pkl','wb') as f: pickle.dump(boot_models,f)
    (out/'run_status.json').write_text(json.dumps({'status':'models_complete','completed':False,'remaining':['game stage','report verification']},indent=2))
    print('Model stage finished.',flush=True)
    return bundles

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default=str(Path(__file__).resolve().parent))
    args=parser.parse_args()
    run_models(args.root)
