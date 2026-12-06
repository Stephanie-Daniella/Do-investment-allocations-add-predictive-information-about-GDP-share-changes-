"""Run the analysis and record the results and checks."""
from pathlib import Path
import time
import hashlib
import platform
import json
import numpy as np
import pandas as pd
from models import read_inputs,prepare,fit_models,save_json
from game import run_games

def execute(root):
    root=Path(root);out=root/'results';out.mkdir(exist_ok=True);start=time.perf_counter()
    status=root/'work/run_status.json';status.parent.mkdir(exist_ok=True)
    save_json(status,{'status':'running','completed':False})
    cap,gdp,inputs=read_inputs(root)
    state=prepare(cap,gdp,out);state=fit_models(state,out);games=run_games(state,out)
    s=state['summary'];budget=state['budget'];a=state['adjusted'];checks=[]
    def check(name,ok,detail):checks.append({'Check':name,'Passed':bool(ok),'Detail':str(detail)})
    check('4200 sector records, 2006–2026',len(a)==4200,len(a))
    check('538 missing entries estimated',a.Is_Imputed.sum()==538,a.Is_Imputed.sum())
    check('Initial/additional interpolation/extrapolation/zero counts', [r[1] for r in state['stages'][1:]]==[392,105,20,21],state['stages'])
    check('Original observed amounts unchanged',np.array_equal(a.loc[~a.Is_Imputed,'Capital_Expenditures_Adjusted'],a.loc[~a.Is_Imputed,'Capital_Expenditures_Million_CAD']),'No normalization of observed or complete rows')
    check('No unresolved missing or negative processed amounts',np.isfinite(a.Capital_Expenditures_Adjusted).all() and a.Capital_Expenditures_Adjusted.ge(0).all(),'Full reconstruction audit supplied')
    check('130 training and 40 testing rows',s['train_rows']==130 and s['test_rows']==40,'2008–2020 / 2021–2024')
    check('42 candidate inputs',s['predictors']==42,'20 own + 20 external + 2 GDP lags')
    check('All 17 games converged',games['annual'].groupby('Year').Converged.all().all() and games['annual'].Year.nunique()==17,'Numerical single-start criterion only')
    check('All candidate allocations feasible',games['annual'].Candidate_Feasible.all(),'Budget and training-derived bounds')
    max_error=0.
    for y in games['game'].environments:
        gg=games['game'];actual=gg.feature_frame(gg.historical('Alberta',y),gg.historical('Ontario',y),y)
        expected=state['panel'][state['panel'].Year.eq(y)].set_index('Province').loc[['Alberta','Ontario'],state['features']]
        max_error=max(max_error,float(np.abs(actual.to_numpy()-expected.to_numpy()).max()))
    check('Historical game features equal model panel',max_error<1e-12,max_error)
    targets=[('Direction C',s['C'],.0719686,5e-8),('Direction CV log loss',s['cv_log_loss'],1.074500,5e-7),('Direction test log loss',s['test_log_loss'],.999882,5e-7),('Direction accuracy',s['test_accuracy'],.40,1e-12),('Magnitude alpha',s['alpha'],.1,1e-12),('Magnitude CV MSE',s['cv_magnitude_mse'],.148620,5e-7),('GDP-lags CV MSE',s['cv_lags_mse'],.164054,5e-7),('Magnitude test MSE',s['test_magnitude_mse'],.123476,5e-7),('Magnitude test RMSE',s['test_magnitude_rmse'],.351391,5e-7),('Budget-adjusted entries',int(a.Was_Budget_Adjusted.sum()),516,0),('Mean budget error before (%)',float(budget.Error_Before.mean()*100),.987,.0005),('Mean budget error after (%)',float(budget.Error_After.mean()*100),.0005,.00005),('Direction selected features',len(s['selected_features']['trend']),5,0),('Magnitude selected features',len(s['selected_features']['magnitude']),6,0)]
    for p,pdfcount,pdfmean,pdftest in [('Alberta',7,-.000435,4),('Ontario',2,-.003152,0)]:
        row=games['summary'].set_index('Province').loc[p]
        targets.extend([(p+' years with higher payoff',int(row.Years_With_Higher_Payoff),pdfcount,0),(p+' mean payoff difference',float(row.Mean_Payoff_Difference),pdfmean,5e-7),(p+' test years with higher payoff',int(row.Test_Years_With_Higher_Payoff),pdftest,0)])
    comparison=pd.DataFrame([{'Item':name,'PDF_Reported':target,'Recomputed':actual,'Tolerance':tol,'Match':bool(abs(actual-target)<=tol)} for name,actual,target,tol in targets])
    (out/'checks').mkdir(exist_ok=True);comparison.to_csv(out/'checks/pdf_comparison.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'checks/numerical_checks.csv',index=False)
    import scipy,sklearn,matplotlib
    manifest={'analysis_version':'PDF-aligned rerun','source_pdf':{'path':'reference/report.pdf','sha256':hashlib.sha256((root/'reference/report.pdf').read_bytes()).hexdigest()},'inputs':inputs,'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__},'method':{'investment_preparation_years':'2006–2026','model_years':'2008–2024','training_years':'2008–2020','testing_years':'2021–2024','imputation':'Full-period within-province-sector interpolation, edge extrapolation and PEI mining zero assumption','budget_adjustment':'Scale imputed values only when residual >=0 and imputed total >0. Do not normalize full shares.','grid_search':'50 values each. GridSearchCV, fold means equally weighted, retain original convergence behavior.','magnitude':'Unconditional absolute change. Raw predictions in validation/test, nonnegative clipping in game only.','game':'Single fixed feasible start per response, finite-difference SLSQP, maxiter 1000, ftol 1e-12, max 100 outer iterations, gap tolerance 1e-6. Compare to raw historical allocation.','no_added_analyses':'The earlier website’s alternate imputation, own-only model, bootstrap intervals, multi-start and projected-history primary results are not used.'},'limitations':['Imputation occurs before time splitting and may use future records.','Investment is contemporaneous with GDP. This is retrospective conditional prediction, not an ex ante forecast or causal effect.','PDF does not report a held-out GDP-lags-only magnitude comparison or direction GDP-lags benchmark. These are not silently added.','Numerical local convergence does not prove a unique or global equilibrium.','Raw historical strategies can lie outside the candidate feasible set.','Statistics Canada table IDs 34-10-0035-01 and 36-10-0221-01, and units, are attributed to the supplied PDF. Data vintage and official status definitions remain unavailable.'],'summary':s,'game_summary':games['summary'].to_dict('records'),'checks_passed':all(r['Passed'] for r in checks),'pdf_numeric_comparisons_passed':bool(comparison.Match.all()),'elapsed_seconds':time.perf_counter()-start}
    save_json(out/'provenance.json',manifest)
    save_json(status,{'status':'analysis_complete','completed':False,'checks_passed':manifest['checks_passed'],'pdf_comparisons_passed':manifest['pdf_numeric_comparisons_passed'],'remaining':'Report generation and visual validation'})
    if not manifest['checks_passed']:raise AssertionError('A numerical integrity check failed. See appendix/checks.')
    print(comparison.to_string(index=False),flush=True)
    return state,games,manifest
