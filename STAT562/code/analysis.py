"""STAT562 analysis. Inputs are the two supplied CSVs; estimates are explicitly flagged.

The main analysis is retrospective, using contemporaneous investment records.
It is not a real-time forecast: the CSVs do not contain publication/revision dates.
"""
from pathlib import Path
import hashlib
import json
import warnings
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.metrics import (log_loss, accuracy_score, f1_score, cohen_kappa_score,
                             mean_squared_error, classification_report, confusion_matrix)
from sklearn.exceptions import ConvergenceWarning

PROVINCES = ['Alberta','British Columbia','Manitoba','New Brunswick',
             'Newfoundland and Labrador','Nova Scotia','Ontario',
             'Prince Edward Island','Quebec','Saskatchewan']
CODES = ['11','21','22','23','31-33','41','44-45','48-49','51','52',
         '53','54','55','56','61','62','71','72','81','91']
CLASSES = np.array(['Decrease','Increase','Stable'])
LAGS = ['GDP_Share_Lag1','GDP_Share_Change_Lag1']
C_GRID = np.logspace(-4,3,50)
ALPHA_GRID = np.logspace(-6,1,50)
SEED = 96

def read_data(data_dir):
    data_dir = Path(data_dir)
    paths = [data_dir/'Capital_Expenditures_2006_2026.csv',data_dir/'Final_Dataset.csv']
    for p in paths:
        if not p.exists(): raise FileNotFoundError(f'Required actual input is missing: {p}')
    capital, gdp = [pd.read_csv(p) for p in paths]
    for df, cols, keys in [(capital,['Year','Province','Industry','Capital_Expenditures_Million_CAD','Status'],['Year','Province','Industry']),
                           (gdp,['Province','Year','GDP','GDP_Share','Capital_Expenditures'],['Province','Year'])]:
        if not set(cols).issubset(df.columns): raise ValueError(f'Required columns: {cols}')
        if df.duplicated(keys).any(): raise ValueError(f'Duplicate keys: {keys}')
        if set(df.Province) != set(PROVINCES): raise ValueError('Expected the ten provinces in the original notebook.')
    if not np.isfinite(gdp[['GDP','GDP_Share']].to_numpy()).all(): raise ValueError('GDP or GDP share is missing.')
    recomputed = gdp.GDP/gdp.groupby('Year').GDP.transform('sum')
    share_error = float(np.max(np.abs(gdp.GDP_Share-recomputed)))
    if share_error > 1e-10: raise ValueError('GDP_Share is inconsistent with the ten-province GDP total.')
    totals = capital[capital.Industry.eq('All Industries')].set_index(['Province','Year']).Capital_Expenditures_Million_CAD
    cross = gdp.set_index(['Province','Year'])[['Capital_Expenditures']].join(totals.rename('Total'))
    investment_error = float((cross.Capital_Expenditures-cross.Total).abs().max())
    if cross.Total.isna().any() or investment_error > 1e-8: raise ValueError('Capital totals disagree between the two supplied files.')
    manifest = {'inputs':[{ 'name':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'rows':len(df)} for p,df in zip(paths,[capital,gdp])],
                'gdp_share_denominator':'Sum of GDP of the ten provinces; territories excluded',
                'gdp_share_recalculation_max_abs_error':share_error,
                'cross_file_investment_max_abs_difference_million_CAD':investment_error,
                'capital_missing_all_rows':int(capital.Capital_Expenditures_Million_CAD.isna().sum()),
                'publication_vintage':'Not supplied; no real-time data availability or revision claim is made.'}
    capital = capital.copy()
    capital['Code'] = capital.Industry.str.extract(r'\[([0-9]+(?:-[0-9]+)?)\]')
    return capital,gdp,manifest

def reconstruct(capital, max_year, method='last', core=False):
    """Chronological reconstruction. No value dated after a row's year is used.

    Keep reported values. Allocate the residual reported total to missing sectors,
    in proportion to last observed own shares (or past means in sensitivity).
    If no own history exists, use the median of currently observed peer shares.
    Never treat a suppressed/unavailable series as an observed zero.
    Normalize the final vector to sum to one, recording all adjustments.
    The core sensitivity uses two fully observed sectors and the reported residual.
    """
    c = capital[capital.Year.le(max_year)].copy()
    raw = c[c.Code.isin(CODES)].pivot(index=['Year','Province'],columns='Code',values='Capital_Expenditures_Million_CAD').reindex(columns=CODES)
    total = c[c.Industry.eq('All Industries')].set_index(['Year','Province']).Capital_Expenditures_Million_CAD.sort_index()
    if raw.shape != (len(total),20) or raw.index.difference(total.index).size: raise ValueError('Incomplete province/year/sector keys.')
    if not np.isfinite(total).all() or (total<=0).any(): raise ValueError('Invalid reported investment budget.')
    if (raw.dropna()<0).any().any(): raise ValueError('Negative observed investment.')
    if core:
        if raw[['23','91']].isna().any().any(): raise ValueError('Core sectors are not completely observed.')
        processed = raw[['23','91']].copy()
        processed['Other'] = total-processed.sum(axis=1)
        if processed.lt(0).any().any(): raise ValueError('Core residual is negative.')
        shares = processed.div(total,axis=0)
        records = [{'Year':int(y),'Province':p,'Code':j,'Original_Million_CAD':float(v),
                    'Processed_Million_CAD':float(v),'Estimated':False,'Method':'reported' if j!='Other' else 'reported_total_minus_two_reported_sectors',
                    'Latest_Source_Year':int(y),'Budget_Normalization_Factor':1.0}
                   for (y,p),r in processed.iterrows() for j,v in r.items()]
        return shares,total,pd.DataFrame(records)
    raw_share = raw.div(total,axis=0)
    history = {(p,j):[] for p in PROVINCES for j in CODES}
    result, records = [], []
    for y in sorted(raw.index.get_level_values('Year').unique()):
        annual = raw_share.loc[y]
        peer_median = annual.median(axis=0,skipna=True)
        for p in PROVINCES:
            row = raw.loc[(y,p)].to_numpy(dtype=float)
            observed = np.isfinite(row)
            budget = float(total.loc[(y,p)])
            filled = row.copy()
            labels = np.array(['reported']*20,dtype=object)
            source_years = np.full(20,int(y))
            if not observed.all():
                residual = budget-float(row[observed].sum())
                if residual < -1e-8: raise ValueError(f'Negative residual with missing sectors: {p}, {y}')
                weights = np.zeros(20)
                for k,j in enumerate(CODES):
                    if observed[k]: continue
                    old = history[p,j]
                    if old:
                        weights[k] = old[-1][1] if method=='last' else np.mean([v for _,v in old])
                        labels[k] = 'estimated_own_last_share' if method=='last' else 'estimated_own_past_mean_share'
                        source_years[k] = old[-1][0]
                    else:
                        weights[k] = peer_median[j]
                        labels[k] = 'estimated_current_observed_peer_median'
                    if not np.isfinite(weights[k]) or weights[k]<0: raise ValueError(f'No observed support for {p}, {j}, {y}')
                if weights.sum()<=0 and residual>1e-8: raise ValueError('Cannot allocate missing mass from observed data.')
                filled[~observed] = max(0.0,residual)*weights[~observed]/weights.sum() if weights.sum()>0 else 0.0
            if not np.isfinite(filled).all() or (filled<0).any() or filled.sum()<=0: raise ValueError('Invalid reconstructed capital.')
            # Original complete rows have small nonzero sector/total discrepancies.
            # Preserve the reported amounts in the audit and normalize only model inputs.
            factor = budget/filled.sum()
            filled *= factor
            shares = filled/budget
            result.append(pd.Series(shares,index=CODES,name=(int(y),p)))
            for k,j in enumerate(CODES):
                records.append({'Year':int(y),'Province':p,'Code':j,'Original_Million_CAD':row[k],
                                'Processed_Million_CAD':filled[k],'Estimated':not observed[k],
                                'Method':labels[k],'Latest_Source_Year':int(source_years[k]),
                                'Budget_Normalization_Factor':factor})
                if observed[k]: history[p,j].append((int(y),row[k]/budget))
    shares = pd.DataFrame(result)
    shares.index = pd.MultiIndex.from_tuples(shares.index,names=['Year','Province'])
    audit = pd.DataFrame(records)
    if (audit.Latest_Source_Year>audit.Year).any(): raise AssertionError('Future information in reconstruction.')
    if not np.allclose(shares.sum(axis=1),1,atol=1e-12): raise AssertionError('Shares do not add up.')
    return shares.sort_index(),total,audit

def make_panel(gdp,shares,totals,epsilon=.05,reference=None,investment_lag=0):
    """Keep all 42 original predictors by default, including both GDP lags.

    Omitting a reference share changes the L1 penalty parameterization. It is an
    explicitly labeled sensitivity, not a correction to the original 42 inputs.
    """
    sectors = list(shares.columns)
    records=[]
    for year in sorted(shares.index.get_level_values('Year').unique()):
        own = shares.loc[year].reindex(PROVINCES)
        budgets = totals.loc[year].reindex(PROVINCES)
        amounts = own.mul(budgets,axis=0)
        for p in PROVINCES:
            external=(amounts.sum(axis=0)-amounts.loc[p])/(budgets.sum()-budgets.loc[p])
            r={'Year':int(year)+investment_lag,'Province':p,'Investment_Source_Year':int(year)}
            r.update({'Own_'+j:float(own.loc[p,j]) for j in sectors})
            r.update({'External_'+j:float(external[j]) for j in sectors})
            records.append(r)
    investment=pd.DataFrame(records)
    g=gdp[['Province','Year','GDP','GDP_Share']].copy().sort_values(['Province','Year'])
    g['GDP_Share_Change']=g.groupby('Province').GDP_Share.diff()*100
    g['GDP_Share_Lag1']=g.groupby('Province').GDP_Share.shift()
    g['GDP_Share_Change_Lag1']=g.groupby('Province').GDP_Share_Change.shift()
    # A row lag is a calendar lag only on an annual panel.
    if not g.groupby('Province').Year.diff().dropna().eq(1).all(): raise ValueError('GDP calendar has gaps.')
    g['Magnitude']=g.GDP_Share_Change.abs()
    g['Trend']=np.select([g.GDP_Share_Change>epsilon,g.GDP_Share_Change < -epsilon],['Increase','Decrease'],default='Stable')
    panel=g.merge(investment,on=['Year','Province'],validate='one_to_one').dropna(subset=LAGS+['GDP_Share_Change'])
    panel=panel.sort_values(['Year','Province']).reset_index(drop=True)
    if reference is not None and reference not in sectors: raise ValueError('Reference sector missing.')
    own=['Own_'+j for j in sectors if j!=reference]
    external=['External_'+j for j in sectors if j!=reference]
    specs={'lags':LAGS,'own':LAGS+own,'full':LAGS+own+external}
    return panel,specs

def time_folds(panel,train_end=2020):
    years=np.sort(panel.loc[panel.Year.le(train_end),'Year'].unique())
    folds=[]
    for end in range(5,len(years),3):
        tr=np.flatnonzero(panel.Year.isin(years[:end]))
        va=np.flatnonzero(panel.Year.isin(years[end:end+3]))
        if len(va): folds.append((tr,va))
    if len(folds)<2: raise ValueError('Insufficient years for temporal tuning.')
    return folds

def estimator(task,param):
    if task=='trend':
        model=LogisticRegression(C=float(param),penalty='l1',solver='saga',max_iter=100000,tol=1e-4,random_state=SEED)
    else:
        model=Lasso(alpha=float(param),max_iter=200000,tol=1e-6)
    return make_pipeline(StandardScaler(),model)

def fit_checked(task,param,X,y):
    model=estimator(task,param)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(X,y)
    converged=not any(issubclass(w.category,ConvergenceWarning) for w in ws)
    return model,converged

def probabilities(model,X):
    q=model.predict_proba(X)
    return pd.DataFrame(q,columns=model.classes_).reindex(columns=CLASSES,fill_value=0).to_numpy()

def tune(panel,features,task,folds):
    target={'trend':'Trend','magnitude':'Magnitude','signed':'GDP_Share_Change'}[task]
    grid=C_GRID if task=='trend' else ALPHA_GRID
    rows=[]
    for value in grid:
        for f,(tr,va) in enumerate(folds,1):
            if task=='trend' and set(panel.iloc[tr].Trend)!=set(CLASSES): raise ValueError('A temporal training fold lacks a class.')
            model,ok=fit_checked(task,value,panel.iloc[tr][features],panel.iloc[tr][target])
            if task=='trend': loss=log_loss(panel.iloc[va][target],probabilities(model,panel.iloc[va][features]),labels=CLASSES)
            else:
                pred=model.predict(panel.iloc[va][features])
                if task=='magnitude': pred=np.maximum(pred,0)
                loss=mean_squared_error(panel.iloc[va][target],pred)
            rows.append({'Parameter':float(value),'Fold':f,'Loss':float(loss),'N':len(va),'Converged':ok})
    results=pd.DataFrame(rows)
    candidates=results.groupby('Parameter').agg(Loss=('Loss','mean'),All_Converged=('Converged','all'))
    # Equal weight per temporal fold, as in the original notebook. Export each fold.
    eligible=candidates[candidates.All_Converged]
    if eligible.empty: raise RuntimeError('No candidate converged in every temporal fold.')
    best=float(eligible.Loss.idxmin())
    return best,results,best in [float(grid[0]),float(grid[-1])]

def fit_experiment(panel,specs,name,output_dir,only_full=False,signed=True):
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    folds=time_folds(panel)
    train=panel[panel.Year.le(2020)].copy()
    test=panel[panel.Year.between(2021,2024)].copy()
    if len(train)!=130 or len(test)!=40: raise ValueError('Changed calendar/sample; review temporal design before continuing.')
    metrics=[]; predictions=[]; details=[]; stability=[]; tuning=[]; models={}; params={}
    selected_specs={'full':specs['full']} if only_full else specs
    for spec,features in selected_specs.items():
        for task in ['trend','magnitude']+(['signed'] if signed and spec=='full' else []):
            print(f'{name}: tuning {spec} {task}',flush=True)
            param,cv,boundary=tune(panel,features,task,folds)
            cv['Experiment']=name; cv['Spec']=spec; cv['Task']=task; tuning.append(cv)
            target={'trend':'Trend','magnitude':'Magnitude','signed':'GDP_Share_Change'}[task]
            model,ok=fit_checked(task,param,train[features],train[target])
            if not ok: raise RuntimeError(f'Final {name}/{spec}/{task} failed to converge.')
            models[spec,task]=model; params[spec,task]=param
            r=test[['Year','Province','Trend','Magnitude','GDP_Share_Change']].copy()
            r['Experiment']=name; r['Spec']=spec; r['Task']=task
            m={'Experiment':name,'Spec':spec,'Task':task,'Parameter':param,'Grid_Boundary':boundary,'N_Test':len(test)}
            if task=='trend':
                q=probabilities(model,test[features]); pred=CLASSES[q.argmax(axis=1)]
                r['Prediction']=pred
                for k,cl in enumerate(CLASSES): r['P_'+cl]=q[:,k]
                r['Loss']=-np.log(np.maximum(q[np.arange(len(test)),pd.Index(CLASSES).get_indexer(test.Trend)],1e-15))
                m.update(Log_Loss=float(r.Loss.mean()),Accuracy=accuracy_score(test.Trend,pred),Macro_F1=f1_score(test.Trend,pred,labels=CLASSES,average='macro',zero_division=0),
                         Weighted_Kappa=cohen_kappa_score(test.Trend,pred,labels=['Decrease','Stable','Increase'],weights='quadratic'))
                report=classification_report(test.Trend,pred,labels=CLASSES,output_dict=True,zero_division=0)
                cr=pd.DataFrame({k:v for k,v in report.items() if isinstance(v,dict)}).T.reset_index(names='Class')
                cr['Experiment']=name; cr['Spec']=spec; details.append(cr)
                cm=pd.DataFrame(confusion_matrix(test.Trend,pred,labels=['Decrease','Stable','Increase']),index=['Decrease','Stable','Increase'],columns=['Decrease','Stable','Increase'])
                cm.to_csv(output_dir/f'{name}_{spec}_confusion.csv')
            else:
                pred=model.predict(test[features])
                if task=='magnitude': pred=np.maximum(pred,0)
                r['Prediction']=pred; r['Loss']=(pred-test[target])**2
                m.update(MSE=float(r.Loss.mean()),RMSE=float(np.sqrt(r.Loss.mean())),MAE=float(np.mean(np.abs(pred-test[target]))))
            predictions.append(r); metrics.append(m)
            for f,(tr,va) in enumerate(folds,1):
                fm,fok=fit_checked(task,param,panel.iloc[tr][features],panel.iloc[tr][target])
                coef=np.atleast_2d(fm[-1].coef_)
                for j,feature in enumerate(features):
                    stability.append({'Experiment':name,'Spec':spec,'Task':task,'Fold':f,'Feature':feature,'Selected':bool(np.any(np.abs(coef[:,j])>1e-8)),'Converged':fok})
    # Baselines are fitted only on 2008-2020 and evaluated on the same 40 records.
    for task in ['trend','magnitude']+(['signed'] if signed else []):
        r=test[['Year','Province','Trend','Magnitude','GDP_Share_Change']].copy()
        r['Experiment']=name; r['Spec']='baseline'; r['Task']=task
        if task=='trend':
            prior=train.Trend.value_counts(normalize=True).reindex(CLASSES,fill_value=0).to_numpy()
            q=np.tile(prior,(len(test),1)); pred=CLASSES[q.argmax(axis=1)]; r['Prediction']=pred
            for k,cl in enumerate(CLASSES): r['P_'+cl]=q[:,k]
            r['Loss']=-np.log(q[np.arange(len(test)),pd.Index(CLASSES).get_indexer(test.Trend)])
            metrics.append({'Experiment':name,'Spec':'baseline','Task':task,'N_Test':len(test),'Log_Loss':float(r.Loss.mean()),'Accuracy':accuracy_score(test.Trend,pred),'Macro_F1':f1_score(test.Trend,pred,labels=CLASSES,average='macro',zero_division=0)})
        else:
            target='Magnitude' if task=='magnitude' else 'GDP_Share_Change'
            pred=np.repeat(train[target].mean(),len(test)); r['Prediction']=pred; r['Loss']=(pred-test[target])**2
            metrics.append({'Experiment':name,'Spec':'baseline','Task':task,'N_Test':len(test),'MSE':float(r.Loss.mean()),'RMSE':float(np.sqrt(r.Loss.mean()))})
        predictions.append(r)
    return {'name':name,'panel':panel,'specs':specs,'train':train,'test':test,'models':models,'params':params,
            'metrics':pd.DataFrame(metrics),'predictions':pd.concat(predictions,ignore_index=True),
            'class_report':pd.concat(details,ignore_index=True),'stability':pd.DataFrame(stability),'tuning':pd.concat(tuning,ignore_index=True)}

def paired_intervals(predictions,draws=5000):
    """Conditional test-error uncertainty. Resample actual complete year clusters.

    Block length 1: year-cluster bootstrap. Block length 2: circular year blocks.
    Only four test years exist: these intervals are descriptive, not strong evidence.
    No synthetic economic observations are created and models are not retuned here.
    """
    rows=[]; rng=np.random.default_rng(SEED)
    for exp in predictions.Experiment.unique():
        for task in ['trend','magnitude']:
            df=predictions[(predictions.Experiment==exp)&(predictions.Task==task)]
            loss=df.pivot(index=['Year','Province'],columns='Spec',values='Loss')
            for candidate,base in [('full','baseline'),('full','lags'),('full','own'),('own','lags')]:
                if candidate not in loss or base not in loss: continue
                delta=(loss[candidate]-loss[base]).groupby('Year').mean().sort_index().to_numpy()
                for block in [1,2]:
                    starts=rng.integers(0,len(delta),size=(draws,int(np.ceil(len(delta)/block))))
                    idx=((starts[:,:,None]+np.arange(block))%len(delta)).reshape(draws,-1)[:,:len(delta)]
                    samples=delta[idx].mean(axis=1)
                    lo,hi=np.quantile(samples,[.025,.975])
                    rows.append({'Experiment':exp,'Task':task,'Candidate':candidate,'Reference':base,'Mean_Loss_Difference':float(delta.mean()),'Lower_95':float(lo),'Upper_95':float(hi),'Year_Block_Length':block,'Test_Years':len(delta),'Bootstrap_Resamples':draws,'Interpretation':'Negative favors candidate; conditional on fitted models; four years only'})
    return pd.DataFrame(rows)

def parameter_uncertainty(bundle,resamples=100):
    """Refit on resampled actual adjacent training-year blocks, fixed tuned penalties.

    This measures conditional coefficient/feature-selection instability; it is not
    a valid post-selection confidence interval, and does not include data revisions.
    """
    rng=np.random.default_rng(SEED+1); train=bundle['train']; features=bundle['specs']['full']
    years=np.sort(train.Year.unique()); groups=[np.flatnonzero(train.Year.eq(y)) for y in years]
    records=[]; fitted=[]
    for b in range(resamples):
        starts=rng.integers(0,len(years),size=int(np.ceil(len(years)/2)))
        yr=((starts[:,None]+[0,1])%len(years)).ravel()[:len(years)]
        ix=np.concatenate([groups[i] for i in yr]); sample=train.iloc[ix]
        pair={}
        for task,target in [('trend','Trend'),('magnitude','Magnitude')]:
            if task=='trend' and set(sample.Trend)!=set(CLASSES): continue
            m,ok=fit_checked(task,bundle['params']['full',task],sample[features],sample[target])
            if not ok: continue
            pair[task]=m
            coef=np.atleast_2d(m[-1].coef_)/m[0].scale_[None,:]
            for j,f in enumerate(features): records.append({'Resample':b,'Task':task,'Feature':f,'Selected':bool(np.any(np.abs(coef[:,j])>1e-8))})
        if len(pair)==2: fitted.append((b,pair))
    return pd.DataFrame(records),fitted

def save_bundle_tables(bundle,out):
    out=Path(out)
    for k in ['metrics','predictions','class_report','stability','tuning']:
        bundle[k].to_csv(out/f'{bundle["name"]}_{k}.csv',index=False)

def future_invariance_check(capital,max_year):
    """Test with the actual later records removed: earlier reconstructions must match."""
    full,_,_=reconstruct(capital,max_year)
    checks=[]
    for cutoff in [2012,2015,2018,2020,2021,2022,2023]:
        truncated,_,_=reconstruct(capital[capital.Year.le(cutoff)],cutoff)
        early=full.loc[full.index.get_level_values('Year')<=cutoff]
        error=float(np.abs(early-truncated).to_numpy().max())
        checks.append({'Cutoff':cutoff,'Max_Share_Difference':error,'Passed':error<1e-12})
    return pd.DataFrame(checks)
