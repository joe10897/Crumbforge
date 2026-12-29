import json, re, time
from pathlib import Path
import numpy as np
from crumbforge import emit, search
from crumbforge.generators import CHARS, codebook, weights
HERE=Path('experiments')
z=np.load(HERE/'cache_mnist_grad2_150.npz')
F_fit,y_fit=z['F_fit'][:,:57],z['y_fit']
F_val,y_val=z['F_val'][:,:57],z['y_val']
best=json.loads((HERE/'multiseed3_result.json').read_text())
key0=np.array([*re.search(r'b"(.*)"',best['program']).group(1).encode()])
print('start val',round(search.key_acc('pow',key0,F_val,y_val),2),flush=True)

# --- pair mutation: stochastic 2-byte moves, accept on fit10k improvement,
#     occasional sideways moves; score updates incremental via full recompute
#     on 10k (fast enough: matmul 10x57 @ 57x10k)
def pair_search(key, F, y, steps=30000, seed=0):
    rng=np.random.default_rng(seed); key=key.copy()
    cur=search.key_acc('pow',key,F,y); bestk,best=key.copy(),cur
    for t in range(steps):
        j1,j2=rng.choice(len(key),size=2,replace=False)
        old1,old2=int(key[j1]),int(key[j2])
        key[j1]=int(CHARS[rng.integers(len(CHARS))])
        key[j2]=int(CHARS[rng.integers(len(CHARS))])
        a=search.key_acc('pow',key,F,y)
        temp=0.05*(1-t/steps)
        if a>=cur or rng.random()<np.exp((a-cur)/max(temp,1e-4)):
            cur=a
            if a>best: best,bestk=a,key.copy()
        else:
            key[j1],key[j2]=old1,old2
    return bestk,best

results=[]
for seed in range(3):
    t0=time.time()
    k,fit=pair_search(key0,F_fit[:10000],y_fit[:10000],steps=20000,seed=seed)
    k=search.hill_climb('pow',k,F_fit[:10000],y_fit[:10000])
    val=round(search.key_acc('pow',k,F_val,y_val),2)
    results.append({'method':'pair','seed':seed,'val_acc':val,'program':emit.program('pow','grad2',bytes(k.tolist()))})
    print(f'pair seed{seed}: fit10k {fit:.2f} val {val} ({time.time()-t0:.0f}s)',flush=True)

# --- island model: 4 islands, different snap seeds, migration every 50 gens
W,b,mu,sd=search.train_softmax(F_fit,y_fit)
island_seeds=[search.snap('pow',W,sd,mode='magnitude'),
              search.snap('pow',W,sd,mode='direction'),key0]
rng=np.random.default_rng(5)
mut=key0.copy(); m=rng.random(57)<0.3; mut[m]=rng.choice(CHARS,size=int(m.sum()))
island_seeds.append(mut)
for run in range(2):
    t0=time.time(); rng=np.random.default_rng(50+run)
    islands=[]
    for isl,sk in enumerate(island_seeds):
        sub=rng.choice(len(F_fit),size=3000,replace=False)
        k=search.evolve('pow',F_fit[sub],y_fit[sub],pop_size=96,generations=100,
                        seed_key=sk,mutation=0.02+0.01*isl,seed=run*10+isl)
        islands.append(k)
    # migration: crossover all island winners, evolve seeded
    children=[]
    for i in range(4):
        for j in range(i+1,4):
            for rep in range(4):
                c=np.where(rng.random(57)<0.5,islands[i],islands[j])
                mm=rng.random(57)<0.02; c[mm]=rng.choice(CHARS,size=int(mm.sum()))
                children.append(c)
    sub=rng.choice(len(F_fit),size=3000,replace=False)
    k=search.evolve('pow',F_fit[sub],y_fit[sub],pop_size=160,generations=150,
                    mutation=0.02,seed=run,seed_pop=children+islands)
    k=search.hill_climb('pow',k,F_fit[:10000],y_fit[:10000])
    val=round(search.key_acc('pow',k,F_val,y_val),2)
    results.append({'method':'island','seed':run,'val_acc':val,'program':emit.program('pow','grad2',bytes(k.tolist()))})
    print(f'island run{run}: val {val} ({time.time()-t0:.0f}s)',flush=True)
    (HERE/'pair_island_pool.json').write_text(json.dumps(results,indent=2))
print('BEST',max(results,key=lambda r:r['val_acc'])['method'],max(r['val_acc'] for r in results))
