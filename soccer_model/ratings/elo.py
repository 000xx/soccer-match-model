"""Elo ratings across many leagues in one pool, updated one match day at a time.

Every rating returned for a match is the value BEFORE that day's results. Input: one row per played match, sorted by date, with
columns date, home_team_id, away_team_id, hg, ag, home_league, away_league, competition. A club's league is the league of its latest
earlier league match; labels starting with "X_" mean the league is unknown."""
import numpy as np, pandas as pd
from scipy.optimize import minimize

# chosen on training matches only
TUNED = dict(K=10., H=80., pw=1.25, lam=0.15)

def prep_arrays(p):
    d=(p.date-pd.Timestamp('1990-01-01')).dt.days.values
    return dict(d=d,h=p.home_team_id.values,a=p.away_team_id.values,hg=p.hg.values,ag=p.ag.values,
                hl=p.home_league.values,al=p.away_league.values,comp=p.competition.values)

def run_elo(A,K=20.,H=60.,pw=0.5,lam=0.3,gap=75,knew=1.0,kx=1.0,full=False):
    d=A['d'];N=len(d)
    r={};last={};nm={};lg={};members={};base0={};grp={}
    offs={};offc={}; osum=[0.0,0]
    pre_h=np.zeros(N);pre_a=np.zeros(N)
    fl=np.zeros((N,2),dtype=np.int8)   # new flag home/away
    fp=np.zeros((N,2),dtype=np.int8)   # promoted/moved flag
    dsl=np.full((N,2),np.nan); nmp=np.zeros((N,2),dtype=np.int32)
    cache={}
    def lmean(l,day):
        if l in cache: return cache[l]
        s=members.get(l); v=None
        if s:
            vals=[];dead=[]
            for t in s:
                if day-last[t]>500: dead.append(t)
                else: vals.append(r[t])
            for t in dead: s.discard(t)
            if len(vals)>=5: v=sum(vals)/len(vals)
        cache[l]=v; return v
    def offset(g):
        n=osum[1]; gm=(osum[0]/(n+10.0)) if n>0 else 0.0   # shrunk global mean
        c=offc.get(g,0)
        if c==0: return gm
        return (offs[g]+10.0*gm)/(c+10.0)
    bounds=np.flatnonzero(np.r_[True,d[1:]!=d[:-1],True])
    for bi in range(len(bounds)-1):
        s,e=bounds[bi],bounds[bi+1]; day=int(d[s]); cache.clear()
        for i in range(s,e):
            for side,(t,l) in enumerate(((A['h'][i],A['hl'][i]),(A['a'][i],A['al'][i]))):
                if t not in r:
                    lm=lmean(l,day); b=1500.0 if lm is None else lm
                    g='new:'+A['comp'][i]; r[t]=b+offset(g); base0[t]=b; grp[t]=g; nm[t]=0; last[t]=day-10**6
                    lg[t]=None; fl[i,side]=1
                if lg[t]!=l:
                    if lg[t] is not None:
                        members[lg[t]].discard(t)
                        if not str(lg[t]).startswith('X_') and not str(l).startswith('X_'): fp[i,side]=1
                    members.setdefault(l,set()).add(t); lg[t]=l
                gp=day-last[t]
                if nm[t]>0 and gp>gap and lam>0:
                    lm=lmean(l,day)
                    if lm is not None: r[t]+=lam*(lm-r[t])
                if nm[t]>0: dsl[i,side]=gp
                nmp[i,side]=nm[t]
            pre_h[i]=r[A['h'][i]];pre_a[i]=r[A['a'][i]]
        for i in range(s,e):
            th,ta=A['h'][i],A['a'][i]; gd=A['hg'][i]-A['ag'][i]
            ex=1.0/(1.0+10.0**(-(pre_h[i]+H-pre_a[i])/400.0))
            sc=1.0 if gd>0 else (0.5 if gd==0 else 0.0)
            m=(1.0+abs(gd))**pw
            kh=K*(knew if nm[th]<10 else 1.0); ka=K*(knew if nm[ta]<10 else 1.0)
            dl=m*(sc-ex)
            if kx!=1.0 and A['hl'][i]!=A['al'][i] and not str(A['hl'][i]).startswith('X_') and not str(A['al'][i]).startswith('X_'): dl*=kx
            r[th]+=kh*dl; r[ta]-=ka*dl
            for t in (th,ta):
                nm[t]+=1; last[t]=day
                if nm[t]==10:
                    obs=r[t]-base0[t]; g=grp[t]
                    offs[g]=offs.get(g,0.0)+obs; offc[g]=offc.get(g,0)+1; osum[0]+=obs; osum[1]+=1
    out=dict(pre_h=pre_h,pre_a=pre_a)
    if full: out.update(fl=fl,fp=fp,dsl=dsl,nmp=nmp)
    return out

def outcome(hg,ag): return np.where(hg>ag,0,np.where(hg==ag,1,2))

def olp(par,dr):
    a,b,th=par
    z=b*dr/400.0+a
    ph=1/(1+np.exp(-(z-th))); pa=1/(1+np.exp(-(-z-th)))
    return np.clip(np.c_[ph,1-ph-pa,pa],1e-9,1)
def fit_map(dr,y):
    def f(par):
        P=olp(par,dr); return -np.mean(np.log(P[np.arange(len(y)),y]))
    res=minimize(f,[0.3,1.0,0.6],method='Nelder-Mead',options=dict(xatol=1e-4,fatol=1e-8,maxiter=400))
    return res.x,res.fun
