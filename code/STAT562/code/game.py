"""Constrained strategy search with independent multistart deviation checks.

Random feasible strategies are numerical starting points, not economic data.
Proxy-payoff checks are numerical evidence only; no global Nash certificate.
"""
from pathlib import Path
import json,pickle
import numpy as np
import pandas as pd
from scipy.optimize import minimize,linprog
from scipy.special import softmax
from analysis import LAGS,CLASSES,SEED

PLAYERS=['Alberta','Ontario']

def project(v,lower,upper):
    """Euclidean projection onto a bounded simplex, without external data."""
    v=np.asarray(v,dtype=float)
    if lower.sum()>1+1e-10 or upper.sum()<1-1e-10 or np.any(lower>upper): raise ValueError('Infeasible bounds.')
    left=float(np.min(v-upper))-1; right=float(np.max(v-lower))+1
    for _ in range(100):
        middle=(left+right)/2
        if np.clip(v-middle,lower,upper).sum()>1: left=middle
        else: right=middle
    w=np.clip(v-(left+right)/2,lower,upper)
    if abs(w.sum()-1)>1e-10: raise RuntimeError('Projection failed.')
    return w

class Game:
    def __init__(self,bundle,shares,totals,bounds_method='minmax',payoff='proxy',models=None):
        self.bundle=bundle; self.shares=shares; self.totals=totals; self.sectors=list(shares.columns)
        self.features=bundle['specs']['full']; self.payoff_kind=payoff; self.bound_kind=bounds_method
        self.models=models or {t:bundle['models']['full',t] for t in ['trend','magnitude','signed']}
        self.bounds={}; self.histories={}; self.affine={}; self.cache={}
        for p in PLAYERS:
            history=bundle['train'].loc[bundle['train'].Province.eq(p),['Own_'+j for j in self.sectors]].to_numpy()
            self.histories[p]=history
            if bounds_method=='minmax': lo,hi=history.min(axis=0),history.max(axis=0)
            elif bounds_method=='quantile': lo,hi=np.quantile(history,[.1,.9],axis=0)
            else: raise ValueError('Unknown bound definition.')
            self.bounds[p]=(lo,hi)
            project(history.mean(axis=0),lo,hi)
        for year in sorted(bundle['panel'].Year.unique()):
            annual=shares.loc[year].reindex(sorted(shares.loc[year].index))
            budgets=totals.loc[year].reindex(annual.index)
            rest=annual.drop(PLAYERS).mul(budgets.drop(PLAYERS),axis=0).sum(axis=0).to_numpy()
            for p,op in [('Alberta','Ontario'),('Ontario','Alberta')]:
                denom=float(budgets.drop(p).sum())
                c=np.zeros(len(self.features)); A=np.zeros((len(self.features),len(self.sectors))); D=A.copy()
                row=bundle['panel'].loc[(bundle['panel'].Year.eq(year))&bundle['panel'].Province.eq(p)].iloc[0]
                for k,f in enumerate(self.features):
                    if f.startswith('Own_'): A[k,self.sectors.index(f[4:])]=1
                    elif f.startswith('External_'):
                        j=self.sectors.index(f[9:]); D[k,j]=budgets[op]/denom; c[k]=rest[j]/denom
                    else: c[k]=row[f]
                self.affine[int(year),p]=(c,A,D)
        self._make_coefficients()

    def _make_coefficients(self):
        self.coef={}
        for task,pipe in self.models.items():
            B=np.atleast_2d(pipe[-1].coef_)/pipe[0].scale_[None,:]
            intercept=np.atleast_1d(pipe[-1].intercept_)-B@pipe[0].mean_
            self.coef[task]=(B,intercept)
        self.class_index={s:i for i,s in enumerate(self.models['trend'][-1].classes_)}

    def value_gradient(self,w,v,year,p):
        c,A,D=self.affine[int(year),p]; x=c+A@w+D@v
        if self.payoff_kind=='signed':
            B,b=self.coef['signed']
            return float((B@x+b)[0]),(B@A)[0]
        B,b=self.coef['trend']; q=softmax(B@x+b)
        inc=self.class_index['Increase']; dec=self.class_index['Decrease']
        M,a=self.coef['magnitude']; raw=float((M@x+a)[0])
        if raw<=0: return 0.0,np.zeros(len(w))
        J=B@A; average=q@J
        d=q[inc]*(J[inc]-average)-q[dec]*(J[dec]-average)
        contrast=q[inc]-q[dec]
        return float(raw*contrast), raw*d+contrast*(M@A)[0]

    def value(self,w,v,year,p): return self.value_gradient(w,v,year,p)[0]

    def feasible(self,w,p,tol=1e-8):
        lo,hi=self.bounds[p]
        return bool(np.isfinite(w).all() and abs(w.sum()-1)<=tol and np.all(w>=lo-tol) and np.all(w<=hi+tol))

    def initial_pool(self,p,year,seed,count=12):
        lo,hi=self.bounds[p]; rng=np.random.default_rng(seed)
        history=self.histories[p]
        raw=self.shares.loc[(year,p)].to_numpy()
        pool=[project(history.mean(axis=0),lo,hi),project(raw,lo,hi)]
        pool.extend(project(v,lo,hi) for v in history)
        for _ in range(count):
            objective=rng.normal(size=len(lo))
            r=linprog(objective,A_eq=np.ones((1,len(lo))),b_eq=[1.0],bounds=list(zip(lo,hi)),method='highs')
            if not r.success: raise RuntimeError('Could not obtain a feasible optimization start.')
            pool.append(r.x)
        pool=np.unique(np.round(np.array(pool),13),axis=0)
        return pool

    def best_response(self,p,opponent,year,incumbent=None,seed=SEED,starts=8):
        lo,hi=self.bounds[p]
        if self.payoff_kind=='signed':
            _,A,_=self.affine[int(year),p]; gradient=(self.coef['signed'][0]@A)[0]
            r=linprog(-gradient,A_eq=np.ones((1,len(lo))),b_eq=[1.0],bounds=list(zip(lo,hi)),method='highs')
            if not r.success: raise RuntimeError('Global linear best response failed.')
            return r.x,self.value(r.x,opponent,year,p),0
        pool=self.initial_pool(p,year,seed,count=starts)
        if incumbent is not None: pool=np.vstack([incumbent,pool])
        values=np.array([self.value(w,opponent,year,p) for w in pool])
        best=int(values.argmax()); w=pool[best].copy(); val=float(values[best])
        # Use high-valued and spatially different starts, always including incumbent.
        order=list(np.argsort(values)[::-1][:max(2,starts//2)])
        order+=list(np.linspace(0,len(pool)-1,starts,dtype=int))
        if incumbent is not None: order=[0]+order
        failed=0; successful=0
        for i in dict.fromkeys(order):
            def obj(x):
                value,grad=self.value_gradient(x,opponent,year,p)
                return -value,-grad
            r=minimize(obj,pool[i],jac=True,method='SLSQP',bounds=list(zip(lo,hi)),
                       constraints={'type':'eq','fun':lambda x:x.sum()-1,'jac':lambda x:np.ones(len(x))},
                       options={'maxiter':1000,'ftol':1e-12})
            if r.success and self.feasible(r.x,p):
                successful+=1; rv=self.value(r.x,opponent,year,p)
                if rv>val: w,val=r.x.copy(),float(rv)
            else: failed+=1
        if successful==0: raise RuntimeError('All multistart local optimizations failed.')
        return w,val,failed

    def verify(self,w_AB,w_ON,year,seed=SEED+10000):
        checks=[]
        for i,(p,w,v) in enumerate([('Alberta',w_AB,w_ON),('Ontario',w_ON,w_AB)]):
            now=self.value(w,v,year,p)
            br,best,fail=self.best_response(p,v,year,incumbent=w,seed=seed+i,starts=16)
            vertices=self.initial_pool(p,year,seed+100+i,count=24)
            rng=np.random.default_rng(seed+200+i)
            weights=rng.dirichlet(np.ones(len(vertices)),size=500)
            samples=np.vstack([vertices,weights@vertices])
            sample_vals=np.array([self.value(z,v,year,p) for z in samples])
            # Retain the incumbent explicitly so an inferior optimizer return cannot
            # be silently converted to a reassuring zero gap.
            best=max(now,best,float(sample_vals.max()))
            checks.append({'Year':int(year),'Province':p,'Payoff':now,'Best_Found_Deviation_Payoff':best,
                           'Estimated_Gap':best-now,'Sampled_Gap':max(0.0,float(sample_vals.max())-now),
                           'Sampled_Payoff_Range':float(sample_vals.max()-sample_vals.min()),
                           'Feasible':self.feasible(w,p),'Failed_Local_Starts':fail,'Sampled_Deviations':len(samples)})
        return checks

    def search(self,year,outer_starts=3,max_iter=60,tolerance=1e-6):
        candidates=[]; traces=[]
        pools={p:self.initial_pool(p,year,SEED+year+i,count=outer_starts) for i,p in enumerate(PLAYERS)}
        for s in range(outer_starts):
            a=pools['Alberta'][int(s*len(pools['Alberta'])/outer_starts)].copy()
            o=pools['Ontario'][int(s*len(pools['Ontario'])/outer_starts)].copy()
            for it in range(1,max_iter+1):
                a,_,_=self.best_response('Alberta',o,year,incumbent=a,seed=SEED+s,starts=6)
                o,_,_=self.best_response('Ontario',a,year,incumbent=o,seed=SEED+100+s,starts=6)
                _,va,_=self.best_response('Alberta',o,year,incumbent=a,seed=SEED+200+s,starts=6)
                _,vo,_=self.best_response('Ontario',a,year,incumbent=o,seed=SEED+300+s,starts=6)
                gap=max(va-self.value(a,o,year,'Alberta'),vo-self.value(o,a,year,'Ontario'))
                traces.append({'Year':int(year),'Start':s,'Iteration':it,'Estimated_Gap':gap})
                if gap<=tolerance: break
            independent=self.verify(a,o,year,seed=SEED+year*10+s*1000)
            maxgap=max(r['Estimated_Gap'] for r in independent)
            candidates.append({'a':a,'o':o,'checks':independent,'gap':maxgap,'iterations':it,'start':s})
        best=min(candidates,key=lambda c:c['gap'])
        best['candidate_count']=len(candidates)
        best['max_strategy_distance_across_starts']=float(max(np.linalg.norm(np.r_[x['a']-best['a'],x['o']-best['o']]) for x in candidates))
        best['passes_checks']=best['gap']<=tolerance and all(r['Feasible'] for r in best['checks'])
        best['all_candidates']=[{'Start':x['start'],'Iterations':x['iterations'],'Max_Estimated_Gap':x['gap'],
                                 'Passed_Checks':x['gap']<=tolerance and all(r['Feasible'] for r in x['checks']),
                                 'Alberta_Payoff':self.value(x['a'],x['o'],year,'Alberta'),
                                 'Ontario_Payoff':self.value(x['o'],x['a'],year,'Ontario'),
                                 'Alberta_Strategy':x['a'].tolist(),'Ontario_Strategy':x['o'].tolist()} for x in candidates]
        return best,traces

def run_games(root):
    root=Path(root); out=root/'results'
    (out/'run_status.json').write_text(json.dumps({'status':'running_games','completed':False},indent=2))
    with open(out/'model_state.pkl','rb') as f: state=pickle.load(f)
    bundle=state['bundles']['main']; shares=state['shares']; total=state['totals']
    checks=[]; comparisons=[]; allocations=[]; traces=[]; summaries=[]; feasibility=[]; start_records=[]
    main_candidates={}
    for bound,payoff in [('minmax','proxy'),('quantile','proxy'),('minmax','signed')]:
        game=Game(bundle,shares,total,bounds_method=bound,payoff=payoff)
        variant=bound+'_'+payoff
        years=sorted(bundle['panel'].Year.unique()) if variant=='minmax_proxy' else [2024]
        for year in years:
            print(f'Game {variant} {year}',flush=True)
            candidate,trace=game.search(int(year),outer_starts=3)
            for start in candidate['all_candidates']:
                for p in PLAYERS:
                    for j,sector in enumerate(game.sectors):
                        start_records.append({'Variant':variant,'Year':int(year),'Province':p,'Code':sector,
                                              'Start':start['Start'],'Share':start[p+'_Strategy'][j],
                                              'Payoff':start[p+'_Payoff'],'Passed_Checks':start['Passed_Checks'],
                                              'Max_Estimated_Gap':start['Max_Estimated_Gap']})
            if variant=='minmax_proxy': main_candidates[int(year)]=candidate
            for r in trace: r['Variant']=variant
            traces.extend(trace)
            for r in candidate['checks']: r['Variant']=variant
            checks.extend(candidate['checks'])
            summaries.append({'Variant':variant,'Year':int(year),'Passed_Local_And_Sampled_Checks':candidate['passes_checks'],
                              'Max_Estimated_Gap':candidate['gap'],'Iterations_Selected_Start':candidate['iterations'],
                              'Outer_Starts':candidate['candidate_count'],'Strategy_Distance_Across_Starts':candidate['max_strategy_distance_across_starts'],
                              'Global_Certificate':payoff=='signed'})
            hist={p:shares.loc[(year,p)].to_numpy() for p in PLAYERS}
            projected={p:project(hist[p],*game.bounds[p]) for p in PLAYERS}
            chosen={'Alberta':candidate['a'],'Ontario':candidate['o']}
            for p in PLAYERS:
                op='Ontario' if p=='Alberta' else 'Alberta'
                lo,hi=game.bounds[p]
                hist_ok=game.feasible(hist[p],p)
                feasibility.append({'Variant':variant,'Year':int(year),'Province':p,'Historical_Feasible':hist_ok,
                                    'Violations':int(np.sum((hist[p]<lo-1e-8)|(hist[p]>hi+1e-8))),
                                    'Projection_L2_Distance':float(np.linalg.norm(hist[p]-projected[p]))})
                raw=game.value(hist[p],hist[op],year,p)
                proj=game.value(projected[p],projected[op],year,p)
                equilibrium=game.value(chosen[p],chosen[op],year,p)
                comparisons.append({'Variant':variant,'Year':int(year),'Province':p,'Historical_Feasible':hist_ok,
                                    'Historical_Proxy_Or_Signed_Payoff':raw,'Projected_Historical_Payoff':proj,
                                    'Candidate_Payoff':equilibrium,'Difference_From_Raw_Historical':equilibrium-raw,
                                    'Difference_From_Feasible_Projected_Historical':equilibrium-proj,
                                    'Passed_Checks':candidate['passes_checks'],'Period':'Test' if year>=2021 else 'Training_retrospective'})
                for j,sector in enumerate(game.sectors):
                    allocations.append({'Variant':variant,'Year':int(year),'Province':p,'Code':sector,
                                        'Lower':lo[j],'Upper':hi[j],'Historical':hist[p][j],
                                        'Projected_Historical':projected[p][j],'Candidate':chosen[p][j],
                                        'Difference_pp':100*(chosen[p][j]-hist[p][j])})
        # Compare analytical derivatives to symmetric finite differences on actual
        # 2024 model inputs. Perturbation checks are numerical, not economic records.
        if variant=='minmax_proxy':
            grad_checks=[]
            for p in PLAYERS:
                op='Ontario' if p=='Alberta' else 'Alberta'; w=project(shares.loc[(2024,p)].to_numpy(),*game.bounds[p]); v=shares.loc[(2024,op)].to_numpy()
                _,gradient=game.value_gradient(w,v,2024,p); step=1e-6
                fd=np.array([(game.value(w+np.eye(len(w))[j]*step,v,2024,p)-game.value(w-np.eye(len(w))[j]*step,v,2024,p))/(2*step) for j in range(len(w))])
                grad_checks.append({'Province':p,'Max_Absolute_Gradient_Error':float(np.max(np.abs(gradient-fd)))})
            pd.DataFrame(grad_checks).to_csv(out/'actual_input_gradient_checks.csv',index=False)
    for name,rows in [('nash_validation',checks),('game_comparisons',comparisons),('game_allocations',allocations),('game_iteration_traces',traces),('game_summary',summaries),('historical_feasibility',feasibility),('game_multistart_allocations',start_records)]: pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    with open(out/'bootstrap_models.pkl','rb') as f: boot=pickle.load(f)
    bootstrap=[]; baseline=main_candidates[2024]
    # Conditional payoff variation at fixed estimated strategies for every valid
    # bootstrap fit, plus full re-optimization for 20 actual training resamples.
    for k,(b,pair) in enumerate(boot):
        game=Game(bundle,shares,total,models=pair)
        if k<20:
            candidate,_=game.search(2024,outer_starts=2)
        else: candidate=None
        hist={p:shares.loc[(2024,p)].to_numpy() for p in PLAYERS}
        projected={p:project(hist[p],*game.bounds[p]) for p in PLAYERS}
        for p in PLAYERS:
            op='Ontario' if p=='Alberta' else 'Alberta'; w=baseline['a'] if p=='Alberta' else baseline['o']; v=baseline['o'] if p=='Alberta' else baseline['a']
            fixed=game.value(w,v,2024,p)-game.value(hist[p],hist[op],2024,p)
            r={'Resample':b,'Province':p,'Fixed_Strategy_Payoff_Difference':fixed,
               'Fixed_Strategy_Difference_From_Projected_Historical':game.value(w,v,2024,p)-game.value(projected[p],projected[op],2024,p),
               'Raw_Historical_Feasible':game.feasible(hist[p],p),'Reoptimized':candidate is not None}
            if candidate is not None:
                bw=candidate['a'] if p=='Alberta' else candidate['o']; bv=candidate['o'] if p=='Alberta' else candidate['a']
                r.update(Reoptimized_Payoff_Difference=game.value(bw,bv,2024,p)-game.value(hist[p],hist[op],2024,p),
                         Reoptimized_Difference_From_Projected_Historical=game.value(bw,bv,2024,p)-game.value(projected[p],projected[op],2024,p),
                         Passed_Checks=candidate['passes_checks'],Strategy_L2_From_Main=float(np.linalg.norm(bw-w)))
                for j,sector in enumerate(game.sectors): r['Share_'+sector]=bw[j]
            bootstrap.append(r)
        if k<20: print(f'Bootstrap equilibrium {k+1}/20',flush=True)
    pd.DataFrame(bootstrap).to_csv(out/'game_bootstrap_uncertainty.csv',index=False)
    (out/'run_status.json').write_text(json.dumps({'status':'games_complete','completed':False,'remaining':['report verification']},indent=2))
    print('Game stage finished.',flush=True)

if __name__=='__main__': run_games(Path(__file__).resolve().parent)
