"""Two-province investment game using SLSQP best responses."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

PLAYERS=['Alberta','Ontario']

class AllocationGame:
    def __init__(self,state):
        self.state=state;self.features=state['features'];self.own=state['own']
        self.sectors=[s.replace('Own_Investment_Share_','',1) for s in self.own]
        self.lags=['GDP_Share_Lag1','GDP_Share_Change_Lag1']
        self.bounds={}
        for p in PLAYERS:
            x=state['train'].loc[state['train'].Province.eq(p),self.own]
            self.bounds[p]=pd.DataFrame({'Lower_Bound':x.min(),'Upper_Bound':x.max(),'Historical_Mean':x.mean()})
        self.environments={}
        for year in sorted(state['panel'].Year.unique()):
            budgets=state['totals'][state['totals'].Year.eq(year)].set_index('Province').Total_Investment
            remaining=state['adjusted'][state['adjusted'].Year.eq(year)&~state['adjusted'].Province.isin(PLAYERS)]
            R=remaining.groupby('Industry').Capital_Expenditures_Adjusted.sum().reindex(self.sectors).to_numpy()
            h={p:state['panel'].loc[state['panel'].Year.eq(year)&state['panel'].Province.eq(p),self.lags].iloc[0].to_numpy(dtype=float) for p in PLAYERS}
            self.environments[int(year)]={'B_AB':budgets.loc['Alberta'],'B_ON':budgets.loc['Ontario'],'B_R':budgets.drop(PLAYERS).sum(),'R':R,'h':h}

    def initial(self,p):
        b=self.bounds[p];lo=b.Lower_Bound.to_numpy();hi=b.Upper_Bound.to_numpy();den=hi.sum()-lo.sum()
        return lo.copy() if den<=1e-12 else lo+(1-lo.sum())/den*(hi-lo)

    def historical(self,p,year):
        return self.state['panel'].loc[self.state['panel'].Province.eq(p)&self.state['panel'].Year.eq(year),self.own].iloc[0].to_numpy(dtype=float)

    def feature_frame(self,a,o,year):
        e=self.environments[int(year)]
        xa=(e['B_ON']*o+e['R'])/(e['B_ON']+e['B_R'])
        xo=(e['B_AB']*a+e['R'])/(e['B_AB']+e['B_R'])
        rows=[np.concatenate([a,xa,e['h']['Alberta']]),np.concatenate([o,xo,e['h']['Ontario']])]
        columns=self.own+['External_Investment_Share_'+s for s in self.sectors]+self.lags
        return pd.DataFrame(rows,columns=columns,index=PLAYERS)[self.features]

    def payoffs(self,a,o,year):
        x=self.feature_frame(a,o,year);tm=self.state['trend_model'];mm=self.state['magnitude_model']
        q=pd.DataFrame(tm.predict_proba(x),columns=tm[-1].classes_,index=PLAYERS)
        m=pd.Series(np.maximum(mm.predict(x),0),index=PLAYERS)
        return m*(q.Increase-q.Decrease)

    def feasible(self,p,w,tol=1e-8):
        b=self.bounds[p]
        return bool(np.isfinite(w).all() and abs(w.sum()-1)<=tol and (w>=b.Lower_Bound.to_numpy()-tol).all() and (w<=b.Upper_Bound.to_numpy()+tol).all())

    def best_response(self,p,other,year):
        b=self.bounds[p]
        def objective(w):
            v=self.payoffs(w,other,year) if p=='Alberta' else self.payoffs(other,w,year)
            return -float(v.loc[p])
        return minimize(objective,x0=self.initial(p),method='SLSQP',bounds=list(zip(b.Lower_Bound,b.Upper_Bound)),constraints={'type':'eq','fun':lambda w:np.sum(w)-1},options={'maxiter':1000,'ftol':1e-12})

    def gaps(self,a,o,year):
        current=self.payoffs(a,o,year);ba=self.best_response('Alberta',o,year);bo=self.best_response('Ontario',a,year)
        if not(ba.success and bo.success and self.feasible('Alberta',ba.x) and self.feasible('Ontario',bo.x)):
            raise RuntimeError(f'Best-response validation failed for {year}')
        return max(0.,-ba.fun-current.loc['Alberta']),max(0.,-bo.fun-current.loc['Ontario'])

    def solve(self,year):
        a=self.initial('Alberta');o=self.initial('Ontario');history=[];converged=False
        for iteration in range(1,101):
            ba=self.best_response('Alberta',o,year)
            if not(ba.success and self.feasible('Alberta',ba.x)):raise RuntimeError(f'Alberta optimization failed, {year}: {ba.message}')
            a=ba.x.copy();bo=self.best_response('Ontario',a,year)
            if not(bo.success and self.feasible('Ontario',bo.x)):raise RuntimeError(f'Ontario optimization failed, {year}: {bo.message}')
            o=bo.x.copy();pay=self.payoffs(a,o,year);ga,go=self.gaps(a,o,year)
            history.append({'Year':int(year),'Iteration':iteration,'Alberta_Payoff':float(pay.loc['Alberta']),'Ontario_Payoff':float(pay.loc['Ontario']),'Alberta_Gap':float(ga),'Ontario_Gap':float(go),'Max_Gap':float(max(ga,go))})
            if max(ga,go)<=1e-6:converged=True;break
        return {'Year':int(year),'Converged':converged,'Iterations':iteration,'a':a,'o':o,'history':history,**history[-1]}

def run_games(state,out):
    out=Path(out);(out/'game').mkdir(exist_ok=True);g=AllocationGame(state)
    annual=[];alloc=[];iterations=[];environment=[];solutions={}
    for year,e in g.environments.items():
        print('Solving PDF annual game',year,flush=True)
        result=g.solve(year);solutions[year]=result;iterations.extend(result['history'])
        ha=g.historical('Alberta',year);ho=g.historical('Ontario',year);historical=g.payoffs(ha,ho,year)
        environment.append({'Year':year,'Alberta_Budget':float(e['B_AB']),'Ontario_Budget':float(e['B_ON']),'Remaining_Budget':float(e['B_R']),'Remaining_Budget_Relative_Error':float(abs(e['R'].sum()/e['B_R']-1))})
        for p,w,h in [('Alberta',result['a'],ha),('Ontario',result['o'],ho)]:
            b=g.bounds[p];lower=b.Lower_Bound.to_numpy();upper=b.Upper_Bound.to_numpy()
            annual.append({'Year':year,'Province':p,'Period':'Training' if year<=2020 else 'Testing','Historical_Payoff':float(historical.loc[p]),'Equilibrium_Payoff':float(result[p+'_Payoff']),'Payoff_Difference':float(result[p+'_Payoff']-historical.loc[p]),'Converged':result['Converged'],'Iterations':result['Iterations'],'Estimated_Gap':float(result[p+'_Gap']),'Max_Gap':float(result['Max_Gap']),'Candidate_Feasible':g.feasible(p,w),'Historical_Feasible':g.feasible(p,h),'Historical_Bound_Violations':int(((h<lower-1e-8)|(h>upper+1e-8)).sum()),'Historical_Sum_Error':float(abs(h.sum()-1)),'Global_Certificate':False})
            for j,sector in enumerate(g.sectors):alloc.append({'Year':year,'Province':p,'Sector':sector,'Code':str(state['adjusted'].loc[state['adjusted'].Industry.eq(sector),'NAICS'].iloc[0]),'Lower':float(lower[j]),'Upper':float(upper[j]),'Historical_Share':float(h[j]),'Equilibrium_Share':float(w[j]),'Difference_pp':float(100*(w[j]-h[j]))})
    annual=pd.DataFrame(annual);alloc=pd.DataFrame(alloc);annual.to_csv(out/'game/annual_results.csv',index=False);alloc.to_csv(out/'game/allocations.csv',index=False)
    pd.DataFrame(iterations).to_csv(out/'game/iterations.csv',index=False);pd.DataFrame(environment).to_csv(out/'game/environment.csv',index=False)
    for p,b in g.bounds.items():b.rename_axis('Feature').to_csv(out/f'game/{p.lower()}_bounds.csv')
    summary=[]
    for p,df in annual.groupby('Province'):
        test=df[df.Period.eq('Testing')]
        summary.append({'Province':p,'Years_With_Higher_Payoff':int(df.Payoff_Difference.gt(0).sum()),'Total_Years':len(df),'Mean_Payoff_Difference':float(df.Payoff_Difference.mean()),'Test_Years_With_Higher_Payoff':int(test.Payoff_Difference.gt(0).sum()),'Test_Years':len(test)})
    summary=pd.DataFrame(summary);summary.to_csv(out/'game/summary.csv',index=False)
    print(summary.to_string(index=False),flush=True)
    return {'game':g,'annual':annual,'allocations':alloc,'iterations':pd.DataFrame(iterations),'summary':summary,'solutions':solutions}
