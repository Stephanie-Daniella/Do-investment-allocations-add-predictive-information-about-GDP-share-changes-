"""Collect related outputs and keep one copy of each result."""
from pathlib import Path
import json
import shutil
import pandas as pd

def compact(root):
    root=Path(root);r=root/'results'
    meta=json.loads((r/'provenance.json').read_text())
    meta['analysis_version']='STAT562'
    meta['source_pdf']['path']='reference/report.pdf'
    meta['method'].pop('no_added_analyses',None)
    meta['model_parameters']=json.loads((r/'models/parameters.json').read_text())
    meta['fit_warnings']=json.loads((r/'models/warnings.json').read_text())
    meta['classification']=pd.read_csv(r/'models/classification.csv').rename(columns={'Unnamed: 0':'Class'}).fillna('').to_dict('records')
    (r/'run.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tuning=[]
    for task,param in [('trend','C'),('magnitude','alpha')]:
        d=pd.read_csv(r/f'models/{task}_tuning.csv')
        t=pd.DataFrame({'Task':task,'Parameter':d['param_model__'+param],'CV_Loss':-d.mean_test_score,'Training_Loss':-d.mean_train_score,'SD_CV_Loss':d.std_test_score,'Rank':d.rank_test_score})
        for i in range(3):t['Fold_'+str(i+1)+'_Loss']=-d['split'+str(i)+'_test_score']
        tuning.append(t)
    pd.concat(tuning,ignore_index=True).to_csv(r/'models/tuning.csv',index=False)
    bounds=[]
    for p in ['Alberta','Ontario']:
        d=pd.read_csv(r/f'game/{p.lower()}_bounds.csv');d.insert(0,'Province',p);bounds.append(d)
    pd.concat(bounds,ignore_index=True).to_csv(r/'game/bounds.csv',index=False)
    checks=[]
    for row in pd.read_csv(r/'checks/numerical_checks.csv').to_dict('records'):
        checks.append({'Group':'computation','Check':row['Check'],'Passed':row['Passed'],'Value':None,'Reference':None,'Tolerance':None,'Detail':row['Detail']})
    for row in pd.read_csv(r/'checks/pdf_comparison.csv').to_dict('records'):
        checks.append({'Group':'PDF','Check':row['Item'],'Passed':row['Match'],'Value':row['Recomputed'],'Reference':row['PDF_Reported'],'Tolerance':row['Tolerance'],'Detail':''})
    pd.DataFrame(checks).to_csv(r/'checks.csv',index=False)
    odds=pd.read_csv(r/'models/odds_ratios.csv');odds[odds.Selected].to_csv(r/'models/odds_ratios.csv',index=False)
    for path in ['provenance.json','models/summary.json','models/parameters.json','models/warnings.json','models/classification.csv','models/trend_tuning.csv','models/magnitude_tuning.csv','game/alberta_bounds.csv','game/ontario_bounds.csv','game/summary.csv','data/processed_shares.csv']:
        (r/path).unlink()
    shutil.rmtree(r/'checks')
    if (r/'figures').exists():
        cache=root/'.cache/figures';cache.parent.mkdir(exist_ok=True)
        if cache.exists():shutil.rmtree(cache)
        shutil.move(str(r/'figures'),str(cache))

def save_independent_checks(root,checks):
    path=Path(root)/'results/checks.csv';d=pd.read_csv(path);d=d[~d.Group.eq('independent')]
    rows=[{'Group':'independent','Check':r['Check'],'Passed':r['Passed'],'Value':r['Maximum_Error'],'Reference':None,'Tolerance':None,'Detail':''} for r in checks.to_dict('records')]
    pd.DataFrame(d.to_dict('records')+rows).to_csv(path,index=False)
