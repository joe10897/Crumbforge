import json, re, time
from pathlib import Path
import numpy as np
from crumbforge import emit, search
HERE=Path('experiments')
z=np.load(HERE/'cache_mnist_grad2_150.npz')
F_fit,y_fit=z['F_fit'][:,:57],z['y_fit']; F_val,y_val=z['F_val'][:,:57],z['y_val']
def key_of(p): return np.array([*re.search(r'b"(.*)"',p).group(1).encode()])
pool=json.loads((HERE/'multiseed3_pool.json').read_text())
parents=[key_of(r['program']) for r in sorted(pool,key=lambda r:-r['val_acc'])[:4]]
diff=json.loads((HERE/'diffrelax_pool.json').read_text())
parents+=[key_of(r['program']) for r in sorted(diff,key=lambda r:-r['val_acc'])[:4]]
print('parent vals',[round(search.key_acc('pow',k,F_val,y_val),2) for k in parents],flush=True)
results=[]
for run in range(4):
    t0=time.time(); rng=np.random.default_rng(300+run); children=[]
    for i in range(len(parents)):
        for j in range(i+1,len(parents)):
            for rep in range(2):
                c=np.where(rng.random(57)<0.5,parents[i],parents[j])
                m=rng.random(57)<0.02; c[m]=rng.choice(search.CHARS,size=int(m.sum()))
                children.append(c)
    sub=rng.choice(len(F_fit),size=3000,replace=False)
    k=search.evolve('pow',F_fit[sub],y_fit[sub],pop_size=160,generations=150,
                    mutation=0.02,seed=run,seed_pop=children+parents)
    k=search.hill_climb('pow',k,F_fit[:10000],y_fit[:10000])
    val=round(search.key_acc('pow',k,F_val,y_val),2)
    results.append({'run':run,'val_acc':val,'program':emit.program('pow','grad2',bytes(k.tolist()))})
    print(f'diffcross run{run}: val {val} ({time.time()-t0:.0f}s)',flush=True)
(HERE/'diffcross_pool.json').write_text(json.dumps(results,indent=2))
print('BEST',max(r['val_acc'] for r in results))
