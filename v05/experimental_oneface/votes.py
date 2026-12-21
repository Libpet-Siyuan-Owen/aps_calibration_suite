"""Single-face seed identity and fixed-patch repeatability."""
from itertools import combinations, permutations
from types import SimpleNamespace
import numpy as np
from ..v03_axis_planes import propose_faces

def anchors(p,n,d):
    u=np.cross(n,np.eye(3)[np.argmin(abs(n))]);u/=np.linalg.norm(u)
    uv=p@np.stack([u,np.cross(n,u)]).T
    _,inv=np.unique(np.floor((uv-uv.min(0))/.04).astype(int),axis=0,return_inverse=True)
    pts=[]
    for k in range(inv.max()+1):
        cell=p[inv==k]
        pts.append(cell[np.linalg.norm(cell-np.median(cell,axis=0),axis=1).argmin()])
    return np.array(pts)

def score(seedpools,n,d,support):
    anchor=anchors(support,n,d)
    def comparison(x,y):
        # Fixed support, measuring signed plane-height difference along reference normal.
        def height(p):
            a,b=p
            return -(anchor@a+b)/(a@n)
        v=height(x)-height(y)
        return float(np.rad2deg(np.arccos(np.clip(abs(x[0]@y[0]),0,1)))),float(np.quantile(abs(v)*1000,.75)),v*1000
    def plane(item):
        q=item.plane;return (q.normal,q.offset)
    ds=[];failures=[];wins=[];competing=[];runners=[]
    for k,pool in enumerate(seedpools):
        if not pool:failures.append({'seed':k,'reason':'no_supported_face'});continue
        best=pool[0];p=plane(best);a,x,v=comparison(p,(n,d))
        alternatives=[]
        for other in pool[1:]:
            if other.score < .95*best.score:break
            b,y,_=comparison(p,plane(other))
            if b>5 or y>25:
                alternatives.append(dict(score_ratio=float(other.score/best.score),angle_deg=b,anchor_mm=y))
        if alternatives:runners.append(dict(seed=k,alternates=alternatives))
        if a<=5 and x<=25:
            wins.append(k);ds.append(v)
        else:
            failures.append(dict(seed=k,reason='winner_different',angle_deg=a,anchor_mm=x))
            competing.append((k,p))
    def p75(arr):return float(np.quantile(arr,.75))
    conflicts=set()
    for (i,a),(j,b) in combinations(competing,2):
        ang,dist,_=comparison(a,b)
        if ang>5 or dist>25:conflicts.add((i,j))
    keys=[k for k,_ in competing];modes=[]
    for size in range(len(keys),0,-1):
        for comb in combinations(keys,size):
            if any(pair in conflicts for pair in combinations(comb,2)):continue
            if not any(set(comb)<=set(m) for m in modes):modes.append(list(comb))
    runner=max((len(m) for m in modes),default=0)
    return dict(votes=len(wins),total=10,winning_seeds=wins,anchor_count=len(anchor),missing=sum(f['reason']=='no_supported_face' for f in failures),
                u_seed_mm=p75(abs(ds-np.median(ds,axis=0))) if len(ds)>=2 else None,
                u_ref_mm=p75(np.abs(ds)) if ds else None,
                anchors_xyz=anchor.tolist(),anchor_rule='one measured filtered inlier nearest 3D cell median per occupied 4 cm tangent cell, fixed across seeds',
                runnerup_votes=runner,confirmed=len(wins)>=2 and len(wins)>runner,
                ambiguous=runner>0 and runner>=len(wins),
                losing_seeds=failures,competing_modes=modes,close_alternatives=runners)

def face_votes(p,nr,ds,support,fc,context):
    _,inv=np.unique(np.floor(p/.04).astype(int),axis=0,return_inverse=True)
    nb=int(inv.max())+1;by=[[] for _ in range(3)]
    for seed in range(10):
        if seed in context:
            h=context[seed]
            N=np.array(h['normals']);corner=np.array(h['c']);dots=abs(nr@N.T)
            perm=max(permutations(range(3)),key=lambda p:min(dots[i,j] for i,j in enumerate(p)))
            for i,j in enumerate(perm):
                q=SimpleNamespace(normal=N[j],offset=float(-N[j]@corner))
                by[i].append([SimpleNamespace(score=1.,plane=q)])
            continue
        rng=np.random.default_rng(seed+19003)
        take=np.zeros(nb,dtype=bool);take[rng.choice(nb,max(1,int(np.ceil(.85*nb))),replace=False)]=True
        subset=p[take[inv]]
        pools=propose_faces(subset,fc.voxel_size,seed,SimpleNamespace(normals=nr),[SimpleNamespace(supported=False)]*3,use_score=False)
        if not pools:pools=[[],[],[]]
        for j in range(3):by[j].append(pools[j])
    result=[]
    for k in range(3):
        item=score(by[k],nr[k],ds[k],support[k])
        item['context_seed_ids']=sorted(context)
        item['independent_seed_ids']=sorted(set(range(10))-context.keys())
        result.append(item)
    return result
