"""GPS-free at inference. All radio readings and device labels are simulated."""
import numpy as np
import csv,json
from pathlib import Path

def anchors():
    import openpyxl
    wb=openpyxl.load_workbook('CellDataSet.xlsx',read_only=True,data_only=True)
    best={}
    for r in wb['510'].iter_rows(min_row=2,values_only=True):
        if r[:3]!=('LTE',510,10): continue
        x,y=r[6:8]
        if not (1068000<=x<=1068400 and -62000<=y<=-61600): continue
        # Hypothesis for fixed digit subset only. Check against raw CSV before field use.
        q=int(x>=1068200)+2*int(y>=-61800)
        if r[9]>=5 and (q not in best or r[9]>best[q][0]):
            best[q]=(r[9],x,y)
    wb.close()
    if len(best)!=4: raise ValueError('Need four eligible quadrants')
    coords=np.array([best[i][1:] for i in range(4)])/10000
    local=(coords-[106.80,-6.20])*[111195*np.cos(np.deg2rad(6.18)),111195]
    return local.round(2)

def simulate(a, noise=3):
    rng=np.random.default_rng(42)
    p=rng.uniform(0,4400,(5000,2))
    d=np.linalg.norm(p[:,None,:]-a,axis=2)
    s=-25-25*np.log10(d.clip(min=1))+rng.normal(0,noise,d.shape)
    i,j=(p//880).astype(int).T
    return s,p,(i+2*j)%5

def fit(s,p):
    mu,sd=s.mean(0),s.std(0)
    x,y=(s-mu)/sd,p/2200
    rng=np.random.default_rng(7)
    w=rng.normal(0,.4,(s.shape[1],16))
    v=rng.normal(0,.2,(16,2))
    b,c=np.zeros(16),np.zeros(2)
    for epoch in range(500):
        h=np.tanh(x@w+b)
        g=2*(h@v+c-y)/y.size
        dh=(g@v.T)*(1-h*h)
        v-=.05*(h.T@g)
        c-=.05*g.sum(0)
        w-=.05*(x.T@dh)
        b-=.05*dh.sum(0)
    return dict(mu=mu,sd=sd,w=w,b=b,v=v,c=c)

def predict(s,mu,sd,w,b,v,c):
    return 2200*(np.tanh((s-mu)/sd@w+b)@v+c)


A=np.loadtxt(Path(__file__).with_name('anchors_m.csv'),delimiter=',')
NAMES=['Strongest','Weighted','Absolute','Control','Relative']

def inputs(s):
    ref=A[s.argmax(axis=1)]
    enriched=np.column_stack((s,ref))
    return [(s,2200),(enriched,2200),(enriched,ref)]

def train(s,p):
    return [fit(x,p-origin) for x,origin in inputs(s)]

def estimate(s,models):
    power=10**(s/10)
    out=[A[s.argmax(1)],power@A/power.sum(1,keepdims=True)]
    for (x,origin),model in zip(inputs(s),models):
        out.append(origin+predict(x,**model))
    return np.stack(out,axis=1)

def benchmark():
    s,p,f=simulate(A)
    levels=[0,2,3,4,6,10]
    readings={n:simulate(A,n)[0] for n in levels}
    errors={n:np.zeros((len(p),len(NAMES))) for n in levels}
    for k in range(5):
        t=f==k
        models=train(s[~t],p[~t])
        for n in levels:
            errors[n][t]=np.linalg.norm(estimate(readings[n][t],models)-p[t,None],axis=2)
        if k==0:
            for i,m in enumerate(models):
                np.savez(f'model{i}.npz',**m)
    with open('metrics.csv','w',newline='') as file:
        out=csv.writer(file)
        out.writerow(['noise','method','mean','median','p90'])
        for n,e in errors.items():
            for name,col in zip(NAMES,e.T):
                row=[n,name,*np.round([col.mean(),*np.percentile(col,[50,90])],1)]
                out.writerow(row)
                if n==3: print(*row)

if __name__=='__main__':
    benchmark()
