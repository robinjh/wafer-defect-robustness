"""Validate result files independently, regenerate a compact summary and figure."""
import json, math, statistics as st
from pathlib import Path
import numpy as np
import confirm as d

def verify(name,seeds,arms):
    obj=json.loads(Path(name).read_text(encoding='utf-8'))
    assert {(r['seed'],r['arm']) for r in obj['runs']} == {(s,a) for s in seeds for a in arms}
    assert len(obj['runs']) == len(seeds)*len(arms)
    for r in obj['runs']:
        assert len(r['loss'])==obj['protocol']['epochs'] and all(math.isfinite(x) and x>=0 for x in r['loss'])
        for m in r['metrics'].values():
            c=m['confusion']; assert len(c)==4 and all(len(x)==4 and sum(x)==200 and all(isinstance(v,int) and v>=0 for v in x) for x in c)
            acc=sum(c[i][i] for i in range(4))/800
            f1=sum(2*c[i][i]/(sum(c[i])+sum(c[j][i] for j in range(4))) for i in range(4))/4
            assert abs(acc-m['accuracy'])<1e-12 and abs(f1-m['macro_f1'])<1e-12
    # Regenerate a separate unseen small set; inspect paired transformations.
    a,y=d.shapes(160,999999)
    assert np.bincount(y).tolist()==[40]*4
    v={k:d.view(a,y,k,12345) for k in ['id','shift','random']}
    delta=(v['shift']-v['id'])[:,0]
    assert np.allclose(delta[:,d.MASK==1],(d.OFF[(y+2)%4]-d.OFF[y])[:,None],atol=1e-6)
    offsets=(v['random'][:,0]-a)[:,d.MASK==1].mean(1)
    bins=abs(offsets[:,None]-d.OFF).argmin(1)
    counts=np.zeros((4,4),int); np.add.at(counts,(y,bins),1);assert (counts==10).all()
    def center(x): return x-x[:,0,d.MASK==1].mean(1)[:,None,None,None]*d.MASK[None,None]
    assert np.max(abs(center(v['id'])-center(v['shift'])))<1e-6
    assert np.max(abs(center(v['id'])-center(v['random'])))<1e-6
    out={}
    for arm in arms:
        rows=[r for r in obj['runs'] if r['arm']==arm]
        out[arm]={k:{'mean':st.mean(r['metrics'][k]['accuracy'] for r in rows),'sd':st.stdev(r['metrics'][k]['accuracy'] for r in rows),'macro_f1':st.mean(r['metrics'][k]['macro_f1'] for r in rows)} for k in ['id','shift','random']}
        out[arm]['agreement']=st.mean(r['shift_prediction_agreement'] for r in rows)
    return out

pilot=verify('results.json',[11,22,33],['correlated','randomized'])
hold=verify('confirmation.json',[44,55,66,77,88],['correlated','randomized','centered'])
summary={'pilot':pilot,'confirmation':hold,'validation':'21 run records; all confusion matrices independently recomputed; balanced randomization and centering invariance checked on a separate synthetic fixture'}
Path('summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
colors=['#d97706','#2563eb','#059669']
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="420" viewBox="0 0 760 420">','<rect width="760" height="420" fill="white"/>','<g font-family="Arial, sans-serif" fill="#1f2937">','<text x="26" y="30" font-size="20" font-weight="bold">Synthetic wafer shortcut experiment</text>','<text x="26" y="54" font-size="13">Confirmation: mean accuracy, five seeds (error bars: seed SD)</text>']
for t in range(0,101,20):
    y=320-2.4*t
    svg.extend([f'<line x1="80" y1="{y}" x2="724" y2="{y}" stroke="#e5e7eb"/>',f'<text x="68" y="{y+4}" font-size="12" text-anchor="end">{t}%</text>'])
for i,k in enumerate(['id','shift','random']):
    for j,arm in enumerate(['correlated','randomized','centered']):
        x=123+208*i+50*j; a=hold[arm][k]['mean']; sd=hold[arm][k]['sd']; y=320-240*a
        svg.append(f'<rect x="{x}" y="{y:.2f}" width="40" height="{240*a:.2f}" fill="{colors[j]}"/>')
        top=320-240*min(1,a+sd);bottom=320-240*max(0,a-sd)
        svg.extend([f'<path d="M {x+20} {top:.2f} V {bottom:.2f} M {x+14} {top:.2f} H {x+26} M {x+14} {bottom:.2f} H {x+26}" stroke="#111827" fill="none"/>',f'<text x="{x+20}" y="{max(70,top-5):.2f}" text-anchor="middle" font-size="11">{a*100:.1f}</text>'])
    svg.append(f'<text x="{193+208*i}" y="340" text-anchor="middle" font-size="13">{["Matched","Permuted","Random independent"][i]}</text>')
for j,arm in enumerate(['Correlated','Randomized','Mean-centered']):
    x=110+205*j;svg.extend([f'<rect x="{x}" y="365" width="14" height="14" fill="{colors[j]}"/>',f'<text x="{x+21}" y="377" font-size="13">{arm}</text>'])
svg.append('<text x="26" y="407" font-size="12">Synthetic additive nuisance only; not real fab accuracy.</text></g></svg>')
Path('accuracy.svg').write_text('\n'.join(svg),encoding='utf-8')
