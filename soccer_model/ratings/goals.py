"""Dixon-Coles style goals model: time-decayed Poisson attack and defence ratings, refitted on a rolling window.

Teams are shrunk towards their league, and leagues are linked by cup and continental matches. Each refit sees only matches
dated before the day it predicts from. Input columns are the same as in elo.py."""
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

class DC:
    def __init__(self,p,yh=None,ya=None):
        self.p=p
        teams=pd.Index(pd.concat([p.home_team_id,p.away_team_id]).unique()); self.T=len(teams)
        leagues=pd.Index(pd.concat([p.home_league,p.away_league]).unique()); self.L=len(leagues)
        comps=pd.Index(p.competition.unique()); self.C=len(comps)
        self.teams,self.leagues,self.comps=teams,leagues,comps
        self.ih=teams.get_indexer(p.home_team_id);self.ia=teams.get_indexer(p.away_team_id)
        self.lh=leagues.get_indexer(p.home_league);self.la=leagues.get_indexer(p.away_league)
        self.ci=comps.get_indexer(p.competition)
        self.yh=(p.hg.values if yh is None else yh).astype(float); self.ya=(p.ag.values if ya is None else ya).astype(float)
        self.day=(p.date-pd.Timestamp('1990-01-01')).dt.days.values
        C,L,T=self.C,self.L,self.T
        self.n=2*C+1+2*L+2*T
        self.o=dict(mu=0,h=C,h0=2*C,A=2*C+1,D=2*C+1+L,al=2*C+1+2*L,de=2*C+1+2*L+T)
    def lam(self,th,ix):
        o=self.o;C,L,T=self.C,self.L,self.T
        mu=th[o['mu']:o['mu']+C];h=th[o['h']:o['h']+C];h0=th[o['h0']]
        A=th[o['A']:o['A']+L];D=th[o['D']:o['D']+L];al=th[o['al']:o['al']+T];de=th[o['de']:o['de']+T]
        c=self.ci[ix]
        eh=mu[c]+h[c]+h0+A[self.lh[ix]]+al[self.ih[ix]]-D[self.la[ix]]-de[self.ia[ix]]
        ea=mu[c]+A[self.la[ix]]+al[self.ia[ix]]-D[self.lh[ix]]-de[self.ih[ix]]
        return eh,ea
    def fit(self,ix,w,th0,lamT,lamL=2.0,lamH=20.0,maxiter=80):
        o=self.o;C,L,T=self.C,self.L,self.T
        c=self.ci[ix];lh=self.lh[ix];la=self.la[ix];ih=self.ih[ix];ia=self.ia[ix]
        yh=self.yh[ix];ya=self.ya[ix]
        def f(th):
            eh,ea=self.lam(th,ix); eh=np.clip(eh,-6,3);ea=np.clip(ea,-6,3)
            lh_=np.exp(eh);la_=np.exp(ea)
            loss=np.sum(w*(lh_-yh*eh))+np.sum(w*(la_-ya*ea))
            gh=w*(lh_-yh);ga=w*(la_-ya)
            g=np.zeros(self.n)
            g[o['mu']:o['mu']+C]=np.bincount(c,gh+ga,C)
            g[o['h']:o['h']+C]=np.bincount(c,gh,C)
            g[o['h0']]=gh.sum()
            g[o['A']:o['A']+L]=np.bincount(lh,gh,L)+np.bincount(la,ga,L)
            g[o['D']:o['D']+L]=-np.bincount(la,gh,L)-np.bincount(lh,ga,L)
            g[o['al']:o['al']+T]=np.bincount(ih,gh,T)+np.bincount(ia,ga,T)
            g[o['de']:o['de']+T]=-np.bincount(ia,gh,T)-np.bincount(ih,ga,T)
            mu=th[o['mu']:o['mu']+C]
            loss+=0.5*0.01*np.sum(mu**2); g[o['mu']:o['mu']+C]+=0.01*mu
            hh=th[o['h']:o['h']+C]; loss+=0.5*lamH*np.sum(hh**2); g[o['h']:o['h']+C]+=lamH*hh
            s=slice(o['A'],o['A']+2*L); loss+=0.5*lamL*np.sum(th[s]**2); g[s]+=lamL*th[s]
            s=slice(o['al'],o['al']+2*T); loss+=0.5*lamT*np.sum(th[s]**2); g[s]+=lamT*th[s]
            return loss,g
        r=minimize(f,th0,jac=True,method='L-BFGS-B',options=dict(maxiter=maxiter,maxcor=15))
        return r.x

def run(p,hl=1.2,lamT=6.0,step=7,start='2010-07-01',end='2100-01-01',window_years=4.0,lamL=2.0):
    """Walk forward: refit every `step` days on the previous `window_years` years, then predict the next `step` days.
    Returns one row per predicted match: match index, home and away goal rates, home attack/defence, away attack/defence."""
    m=DC(p);day=m.day;base=pd.Timestamp('1990-01-01');th=np.zeros(m.n);rows=[]
    D=(pd.Timestamp(start)-base).days;endd=min((pd.Timestamp(end)-base).days,int(day.max())+1);nfit=0
    while D<endd:
        a=np.searchsorted(day,D-int(window_years*365.25));b=np.searchsorted(day,D)       # matches strictly before D
        ix=np.arange(a,b);jx=np.arange(b,np.searchsorted(day,D+step))
        if len(ix) and len(jx):
            assert day[ix].max()<D<=day[jx].min()
            w=np.exp(-np.log(2)*(D-day[ix])/365.25/hl)
            th=m.fit(ix,w,th,lamT,lamL=lamL,maxiter=(300 if nfit==0 else 60));nfit+=1
            eh,ea=m.lam(th,jx);o=m.o
            ah=th[o['A']+m.lh[jx]]+th[o['al']+m.ih[jx]];dh=th[o['D']+m.lh[jx]]+th[o['de']+m.ih[jx]]
            aa=th[o['A']+m.la[jx]]+th[o['al']+m.ia[jx]];da=th[o['D']+m.la[jx]]+th[o['de']+m.ia[jx]]
            rows.append(np.c_[jx,np.exp(eh),np.exp(ea),ah,dh,aa,da])
        D+=step
    return np.vstack(rows) if rows else np.zeros((0,7))

def probs(lh,la,rho,maxg=10):
    """Home win, draw, away win and over-2.5-goals probabilities."""
    g=np.arange(maxg+1)
    ph=poisson.pmf(g[None,:],lh[:,None]);pa=poisson.pmf(g[None,:],la[:,None])
    M=ph[:,:,None]*pa[:,None,:]
    M[:,0,0]*=1-lh*la*rho;M[:,0,1]*=1+lh*rho;M[:,1,0]*=1+la*rho;M[:,1,1]*=1-rho
    M=np.clip(M,0,None);M/=M.sum((1,2),keepdims=True)
    i=np.arange(maxg+1)
    gt=(i[:,None]>i[None,:]);eq=(i[:,None]==i[None,:]);tot=(i[:,None]+i[None,:])
    return M[:,gt].sum(1),M[:,eq].sum(1),M[:,~gt&~eq].sum(1),M[:,tot>2].sum(1)
def fit_rho(lh,la,hg,ag):
    best=None
    for rho in np.linspace(-0.25,0.1,36):
        t=np.ones(len(lh))
        t=np.where((hg==0)&(ag==0),1-lh*la*rho,t);t=np.where((hg==0)&(ag==1),1+lh*rho,t)
        t=np.where((hg==1)&(ag==0),1+la*rho,t);t=np.where((hg==1)&(ag==1),1-rho,t)
        ll=np.sum(np.log(np.clip(t,1e-9,None)))
        if best is None or ll>best[0]: best=(ll,rho)
    return best[1]
