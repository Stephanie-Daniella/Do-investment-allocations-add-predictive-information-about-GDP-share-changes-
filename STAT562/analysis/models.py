"""Data preparation and predictive models.

Imputation uses the full time period. Magnitude clipping applies only to the game.
"""
from pathlib import Path
import hashlib
import json
import platform
import warnings
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Lasso, LinearRegression
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (log_loss, accuracy_score, f1_score, cohen_kappa_score,
                             mean_squared_error, confusion_matrix, classification_report)

CODES=['11','21','22','23','31-33','41','44-45','48-49','51','52','53','54','55','56','61','62','71','72','81','91']
ORDER=['Decrease','Stable','Increase']
LAGS=['GDP_Share_Lag1','GDP_Share_Change_Lag1']
AMOUNT='Capital_Expenditures_Million_CAD'
SEED=96

def save_json(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def read_inputs(root):
    root=Path(root);cap=pd.read_csv(root/'data/Capital_Expenditures_2006_2026.csv');gdp=pd.read_csv(root/'data/Final_Dataset.csv')
    if cap.duplicated(['Province','Industry','Year']).any() or gdp.duplicated(['Province','Year']).any():
        raise ValueError('Duplicate input keys')
    if set(gdp.Year)!=set(range(2006,2025)) or gdp.Province.nunique()!=10:raise ValueError('Unexpected GDP calendar')
    if set(cap.Year)!=set(range(2006,2027)) or cap.Province.nunique()!=10:raise ValueError('Unexpected investment calendar')
    denominator=gdp.groupby('Year').GDP.transform('sum')
    if not np.allclose(gdp.GDP/denominator,gdp.GDP_Share,atol=1e-12,rtol=0):raise ValueError('GDP share denominator mismatch')
    cap['NAICS']=cap.Industry.str.extract(r'\[([0-9]+(?:-[0-9]+)?)\]')
    inputs=[]
    for name,df in [('Capital_Expenditures_2006_2026.csv',cap),('Final_Dataset.csv',gdp)]:
        inputs.append({'name':name,'sha256':hashlib.sha256((root/'data'/name).read_bytes()).hexdigest(),'rows':len(df)})
    return cap,gdp,inputs

def prepare(cap,gdp,out):
    out=Path(out);(out/'data').mkdir(parents=True,exist_ok=True)
    raw=cap[cap.NAICS.isin(CODES)].copy().sort_values(['Province','Industry','Year'])
    assert len(raw)==4200 and raw[AMOUNT].isna().sum()==538
    raw['Was_Missing']=raw[AMOUNT].isna()
    initial=raw.groupby(['Province','Industry'])[AMOUNT].transform(lambda x:x.interpolate(method='linear',limit=2,limit_area='inside'))
    raw['Initial_Interpolation']=initial
    groups=[]
    for _,group in raw.groupby(['Province','Industry']):
        group=group.sort_values('Year').copy()
        series=pd.Series(group[AMOUNT].to_numpy(),index=group.Year.to_numpy())
        group['Capital_Expenditures_Interpolated']=series.interpolate(method='index',limit_area='inside').to_numpy()
        source='Capital_Expenditures_Interpolated';target='Capital_Expenditures_Completed'
        group[target]=group[source]
        available=group.dropna(subset=[source])
        if len(available)>=3:
            for edge,direction in [(available.head(3),'before'),(available.tail(3),'after')]:
                slope,intercept=np.polyfit(edge.Year,edge[source],1)
                mask=group.Year.lt(available.Year.min()) if direction=='before' else group.Year.gt(available.Year.max())
                group.loc[mask,target]=np.maximum(0,slope*group.loc[mask,'Year']+intercept)
        groups.append(group)
    adjusted=pd.concat(groups,ignore_index=True)
    empty=adjusted.groupby(['Province','Industry'])[AMOUNT].transform(lambda x:x.isna().all())
    zero=empty & adjusted.Capital_Expenditures_Completed.isna()
    if set(adjusted.loc[zero,'Province'])!={'Prince Edward Island'} or set(adjusted.loc[zero,'NAICS'])!={'21'}:
        raise ValueError('Unanticipated entirely missing series; review the PDF assumption')
    adjusted['Was_Filled_Zero']=zero
    adjusted.loc[zero,'Capital_Expenditures_Completed']=0.
    if adjusted.Capital_Expenditures_Completed.isna().any():raise ValueError('Unresolved missing entries')
    totals=cap[cap.Industry.eq('All Industries')][['Province','Year',AMOUNT]].rename(columns={AMOUNT:'Total_Investment'})
    adjusted=adjusted.merge(totals,on=['Province','Year'],how='left',validate='many_to_one')
    adjusted['Is_Imputed']=adjusted[AMOUNT].isna()
    adjusted['Observed_Investment']=adjusted[AMOUNT].fillna(0)
    adjusted['Total_Observed_Investment']=adjusted.groupby(['Province','Year']).Observed_Investment.transform('sum')
    adjusted['Residual_Investment']=adjusted.Total_Investment-adjusted.Total_Observed_Investment
    adjusted['Imputed_Investment']=np.where(adjusted.Is_Imputed,adjusted.Capital_Expenditures_Completed,0)
    adjusted['Total_Imputed_Investment']=adjusted.groupby(['Province','Year']).Imputed_Investment.transform('sum')
    valid=adjusted.Residual_Investment.ge(0)&adjusted.Total_Imputed_Investment.gt(0)
    adjusted['Adjustment_Factor']=np.nan
    adjusted.loc[valid,'Adjustment_Factor']=adjusted.loc[valid,'Residual_Investment']/adjusted.loc[valid,'Total_Imputed_Investment']
    adjusted['Capital_Expenditures_Adjusted']=np.where(adjusted.Is_Imputed,adjusted.Capital_Expenditures_Completed,adjusted[AMOUNT])
    mask=adjusted.Is_Imputed & valid
    adjusted.loc[mask,'Capital_Expenditures_Adjusted']=adjusted.loc[mask,'Capital_Expenditures_Completed']*adjusted.loc[mask,'Adjustment_Factor']
    adjusted['Was_Budget_Adjusted']=adjusted.Is_Imputed & ~np.isclose(adjusted.Capital_Expenditures_Adjusted,adjusted.Capital_Expenditures_Completed,rtol=0,atol=1e-8)
    adjusted['Method']=np.select([~adjusted.Is_Imputed,adjusted.Initial_Interpolation.notna(),adjusted.Capital_Expenditures_Interpolated.notna(),adjusted.Was_Filled_Zero],['reported','initial_interpolation','additional_interpolation','assumed_zero_PEI_mining'],default='linear_extrapolation')
    budget=adjusted.groupby(['Province','Year']).agg(Reported_Total=('Total_Investment','first'),Before_Adjustment=('Capital_Expenditures_Completed','sum'),After_Adjustment=('Capital_Expenditures_Adjusted','sum'),Imputed_Sectors=('Is_Imputed','sum'),Adjusted_Sectors=('Was_Budget_Adjusted','sum')).reset_index()
    for stage in ['Before','After']:budget['Error_'+stage]=(budget[stage+'_Adjustment']/budget.Reported_Total-1).abs()
    adjusted['Own_Investment_Share']=adjusted.Capital_Expenditures_Adjusted/adjusted.Total_Investment
    national=adjusted.groupby(['Year','Industry']).Capital_Expenditures_Adjusted.transform('sum',min_count=10)
    national_totals=totals.groupby('Year').Total_Investment.sum(min_count=10)
    adjusted['External_Investment_Share']=(national-adjusted.Capital_Expenditures_Adjusted)/(adjusted.Year.map(national_totals)-adjusted.Total_Investment)
    wide=adjusted.pivot(index=['Province','Year'],columns='Industry',values=['Own_Investment_Share','External_Investment_Share'])
    wide.columns=[f'{a}_{b}' for a,b in wide.columns];wide=wide.reset_index()
    own=[c for c in wide.columns if c.startswith('Own_Investment_Share_')]
    external=[c for c in wide.columns if c.startswith('External_Investment_Share_')]
    features=own+external+LAGS
    gg=gdp[['Province','Year','GDP','GDP_Share']].sort_values(['Province','Year']).reset_index(drop=True)
    gg['GDP_Share_Change']=gg.groupby('Province').GDP_Share.diff()*100
    gg['GDP_Share_Magnitude']=gg.GDP_Share_Change.abs()
    gg[LAGS[0]]=gg.groupby('Province').GDP_Share.shift(1)
    gg[LAGS[1]]=gg.groupby('Province').GDP_Share_Change.shift(1)
    gg['GDP_Trend']=np.select([gg.GDP_Share_Change.isna(),gg.GDP_Share_Change.gt(.05),gg.GDP_Share_Change.lt(-.05)],['Missing','Increase','Decrease'],default='Stable')
    gg=gg.dropna(subset=['GDP_Share_Change']+LAGS).reset_index(drop=True)
    panel=gg.merge(wide,on=['Province','Year'],how='inner',validate='one_to_one').sort_values(['Year','Province']).reset_index(drop=True)
    assert panel.shape[0]==170 and len(features)==42 and np.isfinite(panel[features]).all().all()
    adjusted.to_csv(out/'data/reconstruction_audit.csv',index=False)
    budget.to_csv(out/'data/budget_consistency.csv',index=False)
    adjusted[['Province','Year','Industry','NAICS','Own_Investment_Share','External_Investment_Share']].to_csv(out/'data/processed_shares.csv',index=False)
    panel.to_csv(out/'data/model_panel.csv',index=False)
    stages=[('Before imputation',0,538),('Initial interpolation',int((raw.Was_Missing&initial.notna()).sum()),int(initial.isna().sum())),('Additional interpolation',int(adjusted.Method.eq('additional_interpolation').sum()),int(adjusted.Method.isin(['linear_extrapolation','assumed_zero_PEI_mining']).sum())),('Linear extrapolation',int(adjusted.Method.eq('linear_extrapolation').sum()),int(zero.sum())),('Zero-value assumption',int(zero.sum()),0)]
    pd.DataFrame(stages,columns=['Stage','Values_Imputed','Remaining_Missing']).to_csv(out/'data/imputation_stages.csv',index=False)
    return {'adjusted':adjusted,'totals':totals,'panel':panel,'features':features,'own':own,'external':external,'budget':budget,'stages':stages}

def fit_models(state,out):
    out=Path(out);(out/'models').mkdir(exist_ok=True)
    panel=state['panel'];train=panel[panel.Year.le(2020)].copy();test=panel[panel.Year.between(2021,2024)].copy();features=state['features']
    assert len(train)==130 and len(test)==40
    years=np.sort(train.Year.unique());folds=[];fold_table=[]
    for k in range(5,len(years),3):
        tr=np.flatnonzero(train.Year.isin(years[:k]));va=np.flatnonzero(train.Year.isin(years[k:k+3]));folds.append((tr,va))
        fold_table.append({'Fold':len(folds),'Train_Start':int(years[0]),'Train_End':int(years[k-1]),'Validation_Start':int(years[k]),'Validation_End':int(years[min(k+2,len(years)-1)]),'Train_N':len(tr),'Validation_N':len(va)})
    pd.DataFrame(fold_table).to_csv(out/'models/temporal_folds.csv',index=False)
    X=train[features];Xt=test[features];yt=train.GDP_Trend;ym=train.GDP_Share_Magnitude
    trend=Pipeline([('scaler',StandardScaler()),('model',LogisticRegression(penalty='l1',solver='saga',max_iter=20000,random_state=SEED))])
    magnitude=Pipeline([('scaler',StandardScaler()),('model',Lasso(max_iter=20000,tol=1e-6))])
    grids={};warning_log=[]
    for task,pipe,grid,target,scoring in [('trend',trend,{'model__C':np.logspace(-4,3,50)},yt,'neg_log_loss'),('magnitude',magnitude,{'model__alpha':np.logspace(-6,1,50)},ym,'neg_mean_squared_error')]:
        print('Tuning PDF '+task,flush=True)
        search=GridSearchCV(pipe,grid,scoring=scoring,cv=folds,n_jobs=1,refit=True,return_train_score=True)
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter('always');search.fit(X,target)
        warning_log.extend({'Task':task,'Category':w.category.__name__,'Message':str(w.message)} for w in ws)
        grid_df=pd.DataFrame(search.cv_results_);grid_df.to_csv(out/f'models/{task}_tuning.csv',index=False);grids[task]=search
    tm=grids['trend'].best_estimator_;mm=grids['magnitude'].best_estimator_
    uniform=DummyClassifier(strategy='uniform',random_state=SEED);freq=DummyClassifier(strategy='prior');mean=DummyRegressor(strategy='mean');lag=Pipeline([('scaler',StandardScaler()),('model',LinearRegression())])
    freq.fit(X,yt);mean.fit(X,ym)
    cv_freq=-cross_val_score(freq,X,yt,cv=folds,scoring='neg_log_loss').mean()
    cv_mean=-cross_val_score(mean,X,ym,cv=folds,scoring='neg_mean_squared_error').mean()
    cv_lags=-cross_val_score(lag,X[LAGS],ym,cv=folds,scoring='neg_mean_squared_error').mean()
    q=tm.predict_proba(Xt);pred=tm.predict(Xt);mag=mm.predict(Xt)
    fq=freq.predict_proba(Xt);mp=mean.predict(Xt)
    mse=mean_squared_error(test.GDP_Share_Magnitude,mag);base_mse=mean_squared_error(test.GDP_Share_Magnitude,mp)
    metrics=[{'Task':'trend','Model':'Uniform probabilities','CV_Loss':float(np.log(3)),'Test_Loss':float(np.log(3)),'Loss':'Log loss','Test_Accuracy':None},
      {'Task':'trend','Model':'Historical frequencies','CV_Loss':float(cv_freq),'Test_Loss':float(log_loss(test.GDP_Trend,fq,labels=freq.classes_)),'Loss':'Log loss','Test_Accuracy':float(accuracy_score(test.GDP_Trend,freq.predict(Xt)))},
      {'Task':'trend','Model':'Multinomial LASSO','CV_Loss':float(-grids['trend'].best_score_),'Test_Loss':float(log_loss(test.GDP_Trend,q,labels=tm.classes_)),'Loss':'Log loss','Test_Accuracy':float(accuracy_score(test.GDP_Trend,pred))},
      {'Task':'magnitude','Model':'Historical mean','CV_Loss':float(cv_mean),'Test_Loss':float(base_mse),'Loss':'MSE','Test_RMSE':float(np.sqrt(base_mse))},
      {'Task':'magnitude','Model':'GDP lags only (OLS)','CV_Loss':float(cv_lags),'Test_Loss':None,'Loss':'MSE','Test_RMSE':None},
      {'Task':'magnitude','Model':'Linear LASSO','CV_Loss':float(-grids['magnitude'].best_score_),'Test_Loss':float(mse),'Loss':'MSE','Test_RMSE':float(np.sqrt(mse))}]
    pd.DataFrame(metrics).to_csv(out/'models/metrics.csv',index=False)
    predictions=test[['Province','Year','GDP_Trend','GDP_Share_Change','GDP_Share_Magnitude']].copy();predictions['Predicted_Trend']=pred
    for i,c in enumerate(tm.classes_):predictions['P_'+c]=q[:,i]
    predictions['Predicted_Magnitude']=mag;predictions['Historical_Mean_Prediction']=mp
    predictions.to_csv(out/'models/predictions.csv',index=False)
    cm=pd.DataFrame(confusion_matrix(test.GDP_Trend,pred,labels=ORDER),index=ORDER,columns=ORDER);cm.index.name='Observed';cm.to_csv(out/'models/confusion.csv')
    pd.DataFrame(classification_report(test.GDP_Trend,pred,labels=ORDER,output_dict=True,zero_division=0)).T.to_csv(out/'models/classification.csv')
    co=[]
    for task,pipe in [('trend',tm),('magnitude',mm)]:
        B=np.atleast_2d(pipe[-1].coef_);classes=pipe[-1].classes_ if task=='trend' else ['Magnitude']
        for k,label in enumerate(classes):
            for j,f in enumerate(features):co.append({'Task':task,'Response':str(label),'Feature':f,'Standardized_Coefficient':float(B[k,j]),'Original_Unit_Coefficient':float(B[k,j]/pipe[0].scale_[j]),'Selected':bool(abs(B[k,j])>1e-8)})
    co=pd.DataFrame(co);co.to_csv(out/'models/coefficients.csv',index=False)
    B=pd.DataFrame(tm[-1].coef_.T,index=features,columns=tm[-1].classes_)
    ors=pd.DataFrame({'Feature':features})
    for a,b in [('Increase','Stable'),('Decrease','Stable'),('Increase','Decrease')]:ors[a+'_vs_'+b]=np.exp(B[a]-B[b]).to_numpy()
    ors['Selected']=(B.abs()>1e-8).any(axis=1).to_numpy();ors.to_csv(out/'models/odds_ratios.csv',index=False)
    selected={task:sorted(co.loc[co.Task.eq(task)&co.Selected,'Feature'].unique().tolist()) for task in ['trend','magnitude']}
    parameters={'feature_order':features}
    for task,pipe in [('trend',tm),('magnitude',mm)]:
        parameters[task]={'classes':pipe[-1].classes_.tolist() if task=='trend' else None,'training_mean':pipe[0].mean_.tolist(),'training_scale':pipe[0].scale_.tolist(),'standardized_coefficients':pipe[-1].coef_.tolist(),'intercept':np.asarray(pipe[-1].intercept_).tolist()}
    save_json(out/'models/parameters.json',parameters)
    summary={'C':float(grids['trend'].best_params_['model__C']),'alpha':float(grids['magnitude'].best_params_['model__alpha']),
      'cv_log_loss':float(-grids['trend'].best_score_),'test_log_loss':float(log_loss(test.GDP_Trend,q,labels=tm.classes_)),
      'test_accuracy':float(accuracy_score(test.GDP_Trend,pred)),'weighted_kappa':float(cohen_kappa_score(test.GDP_Trend,pred,labels=ORDER,weights='quadratic')),
      'test_macro_f1':float(f1_score(test.GDP_Trend,pred,labels=ORDER,average='macro',zero_division=0)),
      'cv_magnitude_mse':float(-grids['magnitude'].best_score_),'cv_lags_mse':float(cv_lags),'cv_mean_mse':float(cv_mean),
      'cv_incremental_mse_reduction':float(1-(-grids['magnitude'].best_score_)/cv_lags),
      'test_magnitude_mse':float(mse),'test_magnitude_rmse':float(np.sqrt(mse)),'baseline_test_mse':float(base_mse),'test_skill':float(1-mse/base_mse),
      'selected_features':selected,'train_rows':len(train),'test_rows':len(test),'predictors':len(features),'test_magnitude_predictions_clipped':False,'warnings':len(warning_log)}
    save_json(out/'models/summary.json',summary);save_json(out/'models/warnings.json',warning_log)
    state.update(train=train,test=test,trend_model=tm,magnitude_model=mm,grids=grids,summary=summary,metrics=metrics)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return state
