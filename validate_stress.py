import json, math, statistics as st
from pathlib import Path
import numpy as np
import stress as d

q=json.loads(Path('stress.json').read_text())
seeds=[101,102,103,104,105]; arms=['correlated','randomized','centered','centered_aug']; conditions=['id','shift','random','contrast','noise','combined']
rows=q['runs']; assert len(rows)==20 and {(r['seed'],r['arm']) for r in rows}=={(s,a) for s in seeds for a in arms}
for s in seeds:
    assert len({r['init_sha256'] for r in rows if r['seed']==s})==1
for r in rows:
    assert len(r['loss'])==8 and all(math.isfinite(x) for x in r['loss'])
    for k,m in r['metrics'].items():
        c=np.array(m['confusion']); assert c.shape==(4,4) and (c>=0).all() and (c.sum(1)==200).all()
        assert abs(np.trace(c)/800-m['accuracy'])<1e-12
        assert abs(np.mean(2*np.diag(c)/(c.sum(0)+c.sum(1)))-m['macro_f1'])<1e-12
    assert set(r['metrics'])==set(conditions)
    assert [r['background_only'][k]['accuracy'] for k in ['id','shift','random']]==[1.,0.,.25]
a,y=d.shapes(160,909090)
i=d.view(a,y,'id',777)[:,0]; r=d.view(a,y,'random',777)[:,0]
f=lambda x:(x-a)[:,d.MASK==1].mean(1)
assert np.allclose(np.sort(f(i)),np.sort(f(r)),atol=1e-6)
b=abs(f(r)[:,None]-d.OFF).argmin(1)
c=np.zeros((4,4),int);np.add.at(c,(y,b),1);assert (c==10).all()
assert np.all(i[:,d.MASK==0]==0) and np.all(r[:,d.MASK==0]==0)
summary={}
for arm in arms:
    subset=[r for r in rows if r['arm']==arm]
    summary[arm]={k:dict(mean=st.mean(r['metrics'][k]['accuracy'] for r in subset),sd=st.stdev(r['metrics'][k]['accuracy'] for r in subset),macro_f1=st.mean(r['metrics'][k]['macro_f1'] for r in subset)) for k in conditions}
    summary[arm]['agreement']=st.mean(r['shift_prediction_agreement'] for r in subset)
Path('stress-summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print('Validated 20 runs, 120 matrices, init hash, exact offset marginals, defect-free reference.')
for arm in arms:print(arm,{k:round(summary[arm][k]['mean']*100,2) for k in conditions})
lines=['| Training | Matched | Class-shift | Random | Low contrast | Noise | Combined |','|---|---:|---:|---:|---:|---:|---:|']
for a in arms:lines.append('| '+a+' | '+' | '.join(f"{summary[a][k]['mean']*100:.2f} ± {summary[a][k]['sd']*100:.2f}" for k in conditions)+' |')
Path('stress-table.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
