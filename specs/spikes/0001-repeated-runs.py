"""SPIKE for spec 0001. Reference only: it never ships, and nothing imports it.

Question: can repeated runs reach a verdict at realistic suite sizes?
Answer: yes, with about 100 cases at 5 runs, or 50 cases at 10 runs, and a
tolerance of 0.05. The v0.1 tolerance of 0.02 needs about 400 cases.

PROVES THE APPROACH: sim() takes one difference per case, then a t interval
over cases. Runs of one case are not independent, so they are never pooled.
SHORTCUTS: numpy, pass/fail scores only, a table of t values, and an invented
mix of case pass rates (70% of cases pass 98% of the time, and the rest 30-95%).
Real suites will differ, so treat the numbers as a guide to size.

Run: pip install numpy && python specs/spikes/0001-repeated-runs.py
"""
import numpy as np
rng=np.random.default_rng(0)
T={10:2.262,20:2.093,50:2.010,100:1.984,200:1.972,400:1.966}
def sim(n,R,drop,S=1500,boot=False):
    # case pass probabilities: mostly solid, a tail of flaky ones
    p=np.where(rng.random((S,n))<.7,.98,rng.uniform(.3,.95,(S,n)))
    q=np.clip(p-drop*rng.exponential(1,(S,n)),0,1)   # uneven drop
    true=(q-p).mean(1)
    d=rng.binomial(R,q)/R-rng.binomial(R,p)/R
    m=d.mean(1)
    if boot:
        b=np.stack([d[np.arange(S)[:,None],rng.integers(0,n,(S,n))].mean(1) for _ in range(600)])
        lo,hi=np.percentile(b,[2.5,97.5],axis=0)
    else:
        h=T[n]*d.std(1,ddof=1)/n**.5; lo,hi=m-h,m+h
    return lo,hi,true,d
print("coverage of the true drop (target .95), R=5, drop=.05")
for n in (10,20,50,100):
    r=[]
    for b in(False,True):
        lo,hi,t,_=sim(n,5,.05,boot=b); r.append(((lo<=t)&(t<=hi)).mean())
    print(n,"t %.3f  bootstrap %.3f"%tuple(r))
print("\nverdicts pass/inconclusive/fail  by tolerance")
for tol in(.02,.05):
  for drop in(0,.15):
    for n in(20,50,100,200,400):
      out=[]
      for R in(1,5,10):
        lo,hi,_,_=sim(n,R,drop); P=(lo>-tol).mean();F=(hi<-tol).mean(); out.append("R=%d %3.0f/%3.0f/%3.0f"%(R,P*100,(1-P-F)*100,F*100))
      print(f"tol={tol} drop={drop} n={n:3d}  ","   ".join(out))
print("\nv0.1 rule, identical agent: % of runs blocked by a single pass->fail flip")
for n in(20,50,100):
    p=np.where(rng.random((4000,n))<.7,.98,rng.uniform(.3,.95,(4000,n)))
    a=rng.random(p.shape)<p;b=rng.random(p.shape)<p
    print(n,"%.0f%%"%(100*(a&~b).any(1).mean()))
    for R in(5,10):
        a=rng.binomial(R,p);b=rng.binomial(R,p)
        print("   all-pass -> mostly-fail, R=%d: %.1f%%"%(R,100*((a==R)&(b<R/2)).any(1).mean()))
        print("   all-pass -> all-fail,    R=%d: %.2f%%"%(R,100*((a==R)&(b==0)).any(1).mean()))
