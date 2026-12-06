"""Independent integrity check using exported parameters and saved tables.

Does not refit or alter statistical results. Run from the project folder with
python analysis/run.py --check. Returns a nonzero exit code if a check fails.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

def validate(root):
    root=Path(root);a=root/'results';provenance=json.loads((a/'run.json').read_text());params=provenance['model_parameters']
    checks=[]
    def test(name,passed,error=0.):checks.append({'Check':name,'Passed':bool(passed),'Maximum_Error':float(error)})
    for entry in provenance['inputs']:
        test('Original input SHA256: '+entry['name'],hashlib.sha256((root/'data'/entry['name']).read_bytes()).hexdigest()==entry['sha256'])
    test('Reference PDF SHA256',hashlib.sha256((root/'reference/report.pdf').read_bytes()).hexdigest()==provenance['source_pdf']['sha256'])
    panel=pd.read_csv(a/'data/model_panel.csv');pred=pd.read_csv(a/'models/predictions.csv');testpanel=panel[panel.Year.ge(2021)].reset_index(drop=True)
    assert list(zip(testpanel.Year,testpanel.Province))==list(zip(pred.Year,pred.Province))
    features=params['feature_order'];X=testpanel[features].to_numpy()
    def evaluate(X):
        p=params['trend'];z=(X-np.array(p['training_mean']))/np.array(p['training_scale']);eta=z@np.array(p['standardized_coefficients']).T+np.array(p['intercept']);eta-=eta.max(axis=1,keepdims=True);e=np.exp(eta);q=e/e.sum(axis=1,keepdims=True)
        p=params['magnitude'];z=(X-np.array(p['training_mean']))/np.array(p['training_scale']);m=z@np.array(p['standardized_coefficients'])+np.array(p['intercept'])
        return q,m
    q,m=evaluate(X);classes=params['trend']['classes'];expected=pred[['P_'+c for c in classes]].to_numpy();err=float(abs(q-expected).max())
    test('Stored parameters reproduce held-out probabilities',err<1e-12,err)
    err=float(abs(m-pred.Predicted_Magnitude.to_numpy()).max());test('Stored parameters reproduce magnitude predictions',err<1e-12,err)
    audit=pd.read_csv(a/'data/reconstruction_audit.csv');observed=audit[~audit.Is_Imputed];err=float(abs(observed.Capital_Expenditures_Adjusted-observed.Capital_Expenditures_Million_CAD).max());test('Observed amounts preserved',err==0,err)
    annual=pd.read_csv(a/'game/annual_results.csv');alloc=pd.read_csv(a/'game/allocations.csv');environment=pd.read_csv(a/'game/environment.csv').set_index('Year');sectors=[f.replace('Own_Investment_Share_','',1) for f in features if f.startswith('Own_Investment_Share_')]
    payoff_errors=[];feasibility=[]
    for year in sorted(annual.Year.unique()):
        e=environment.loc[year];remaining=audit[audit.Year.eq(year)&~audit.Province.isin(['Alberta','Ontario'])].groupby('Industry').Capital_Expenditures_Adjusted.sum().reindex(sectors).to_numpy()
        d=alloc[alloc.Year.eq(year)]
        for column,paycol in [('Historical_Share','Historical_Payoff'),('Equilibrium_Share','Equilibrium_Payoff')]:
            shares={p:d[d.Province.eq(p)].set_index('Sector').reindex(sectors)[column].to_numpy() for p in ['Alberta','Ontario']}
            for p,other,obudget in [('Alberta','Ontario',e.Ontario_Budget),('Ontario','Alberta',e.Alberta_Budget)]:
                own=shares[p];external=(obudget*shares[other]+remaining)/(obudget+e.Remaining_Budget)
                h=panel.loc[panel.Year.eq(year)&panel.Province.eq(p),['GDP_Share_Lag1','GDP_Share_Change_Lag1']].iloc[0].to_numpy()
                xx=np.concatenate([own,external,h])[None,:];qq,mm=evaluate(xx);pay=max(0,float(mm[0]))*(qq[0,classes.index('Increase')]-qq[0,classes.index('Decrease')]);saved=float(annual.loc[annual.Year.eq(year)&annual.Province.eq(p),paycol].iloc[0]);payoff_errors.append(abs(pay-saved))
                if column=='Equilibrium_Share':
                    row=d[d.Province.eq(p)].set_index('Sector').reindex(sectors);feasibility.append(abs(own.sum()-1)<=1e-8 and (own>=row.Lower.to_numpy()-1e-8).all() and (own<=row.Upper.to_numpy()+1e-8).all())
    err=max(payoff_errors);test('Independent calculation reproduces every saved game payoff',err<1e-10,err)
    test('All candidate allocations feasible',all(feasibility))
    test('All rounded PDF numeric comparisons match',pd.read_csv(a/'checks.csv').query("Group == 'PDF'").Passed.all())
    test('All computation-stage checks pass',pd.read_csv(a/'checks.csv').query("Group == 'computation'").Passed.all())
    results=pd.DataFrame(checks)
    if not results.Passed.all():raise AssertionError(results.to_string(index=False))
    return results

if __name__=='__main__':
    print(validate(Path(__file__).resolve().parents[1]).to_string(index=False))
