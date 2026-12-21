"""Rank each RANSAC plane on fixed occupied cells before keeping per-axis proposals."""
from dataclasses import dataclass

import numpy as np

from .v03_consensus import Target,proc
from .v03_planes import ANGLES, sample_budget, support_width


class Evidence:
    def __init__(self, checks):
        self.cells=[r.cells if r.supported else [] for r in checks]

    def weight(self, axis, normals, offsets):
        cells=self.cells[axis]
        if not cells:
            return np.ones(len(normals))
        cell_errors=[np.median(np.abs(cell@normals.T+offsets),axis=0) for cell in cells]
        typical=np.median(cell_errors,axis=0)
        return 1/(1+(typical/.020)**2)


@dataclass
class Face:
    plane:object
    score:float
    threshold:float


def add(pool, item, origin):
    # For nearly identical planes keep the one with the better individual score.
    n,d=item.plane.normal,item.plane.offset
    for i,other in enumerate(pool):
        q=other.plane
        dot=n@q.normal
        if abs(dot)>np.cos(np.deg2rad(2)) and abs((origin@n+d)-np.sign(dot)*(origin@q.normal+q.offset))<.01:
            if item.score>other.score:pool[i]=item
            break
    else:
        pool.append(item)
    pool.sort(key=lambda f:-f.score)
    del pool[12:]


def propose_faces(points, voxel, seed, anchor, checks, use_score=True, active_axes=(0,1,2)):
    """Produce independent directional face pools before triple selection."""
    x=np.asarray(points,dtype=float)
    minimum=max(20,int(np.ceil(.03*len(x))))
    if len(x)<minimum or not active_axes:return [[],[],[]]
    evidence=Evidence(checks);rng=np.random.default_rng(seed);origin=x.mean(0)
    pools=[[],[],[]]; draws=0; budget=5000
    while draws<budget:
        batch=min(64,budget-draws)
        ids=rng.integers(len(x),size=(batch,3))
        invalid=lambda ar:(ar[:,0]==ar[:,1])|(ar[:,1]==ar[:,2])|(ar[:,0]==ar[:,2])
        bad=invalid(ids)
        while bad.any():
            ids[bad]=rng.integers(len(x),size=(bad.sum(),3));bad=invalid(ids)
        a,b,c=x[ids].transpose(1,0,2);draws+=batch
        ns=np.cross(b-a,c-a);norm=np.linalg.norm(ns,axis=1);ok=norm>1e-8
        ns=ns[ok]/norm[ok,None];ds=-np.einsum('ij,ij->i',ns,a[ok])
        if not len(ns):continue
        dots=abs(ns@anchor.normals.T);axes=dots.argmax(1)
        for axis in active_axes:
            pool=pools[axis]
            mask=(axes==axis)&(dots[:,axis]>=np.cos(np.deg2rad(25)))
            n,d=ns[mask],ds[mask]
            if not len(n):continue
            err=np.abs(x@n.T+d)
            scores=np.maximum(0,1-(err/.018)**2).sum(0)
            if use_score:scores*=evidence.weight(axis,n,d)
            for j in np.argsort(scores)[-3:][::-1]:
                pilot=x[err[:,j]<=.025]
                if len(pilot)<minimum:continue
                f=proc.fit_plane(pilot,.018)
                signed=pilot@f.normal+f.offset
                _,_,basis=np.linalg.svd(pilot-pilot.mean(0),full_matrices=False)
                xy=pilot@basis[:2].T;lo,hi=np.quantile(xy,[.1,.9],axis=0)
                core=signed[np.all((xy>=lo)&(xy<=hi),axis=1)]
                if len(core)<20:core=signed
                tau=float(np.clip(2.5*1.4826*np.median(abs(core-np.median(core))),.01,.025))
                support=x[np.abs(x@f.normal+f.offset)<=tau]
                if len(support)<minimum:continue
                f=proc.fit_plane(support,tau)
                if abs(f.normal@anchor.normals[axis])<np.cos(np.deg2rad(25)):continue
                r=np.abs(x@f.normal+f.offset); inside=r<=tau
                if inside.sum()<minimum:continue
                value=np.maximum(0,1-(r/.018)**2).sum()
                if use_score:value*=evidence.weight(axis,f.normal[None,:],np.array([f.offset]))[0]
                if len(pool)==12 and value<=pool[-1].score:continue
                q=x[inside]
                if max(proc.plane_spans(q))>1 or support_width(q,f.normal)<.08:continue
                add(pool,Face(proc.PlaneResult(f.normal,f.offset,inside,r,q),float(value),tau),origin)
        if all(pools[k] for k in active_axes):
            budget=max(sample_budget(len(pools[k][0].plane.points),len(x),floor=128,cap=5000) for k in active_axes)
    return pools


def propose(points, voxel, seed, anchor, checks, use_score=True):
    x=np.asarray(points,dtype=float)
    minimum=max(20,int(np.ceil(.03*len(x))))
    pools=propose_faces(x,voxel,seed,anchor,checks,use_score)
    if not all(pools):return []
    # Precompute pair angles once. Keep alternatives until complete combinations are scored.
    normals=[np.array([m.plane.normal for m in pool]) for pool in pools]
    cosines=[abs(normals[a]@normals[b].T) for a,b in [(0,1),(0,2),(1,2)]]
    worst=np.maximum(np.maximum(cosines[0][:,:,None],cosines[1][:,None,:]),cosines[2][None,:,:])
    # Use a common per-axis normalization so dense faces cannot dominate a triple.
    scores=[np.array([f.score/pool[0].score for f in pool]) for pool in pools]
    quality=scores[0][:,None,None]+scores[1][None,:,None]+scores[2][None,None,:]
    for angle in ANGLES:
        available=np.where(worst<np.cos(np.deg2rad(angle)),quality,-np.inf)
        found=[]
        for index in np.argsort(available,axis=None)[::-1]:
            ixs=np.unravel_index(index,available.shape)
            if not np.isfinite(available[ixs]):break
            group=[pool[i] for pool,i in zip(pools,ixs)]
            ns=np.array([f.plane.normal for f in group]);ds=np.array([f.plane.offset for f in group])
            corner=np.linalg.solve(ns,-ds)
            if any(np.linalg.norm(corner-t.corner)<.012 and
                   np.min(abs(np.einsum('ij,ij->i',ns,t.normals)))>np.cos(np.deg2rad(2)) for t in found):continue
            residuals=np.stack([f.plane.residuals for f in group],axis=1)
            scaled=residuals/np.array([f.threshold for f in group]); owner=scaled.argmin(1)
            planes=[]
            for k,item in enumerate(group):
                mask=(owner==k)&(scaled[:,k]<=1);support=x[mask]
                if len(support)<minimum or support_width(support,ns[k])<.08:break
                planes.append(proc.PlaneResult(ns[k],ds[k],mask,residuals[:,k],support,
                                               distance_threshold=item.threshold))
            if len(planes)!=3:continue
            gap=max(np.min(np.linalg.norm(p.points-corner,axis=1)) for p in planes)
            if gap>.40*np.sqrt(2)+.025:continue
            signs=[]
            for j,n in enumerate(ns):
                lo,hi=np.quantile(np.concatenate([(p.points-corner)@n for k,p in enumerate(planes) if k!=j]),[.15,.85])
                signs.append(1 if lo>-.02 and hi>.08 else -1 if hi<.02 and lo<-.08 else 0)
            found.append(Target(planes,corner,available[ixs]/3,angle,ns,np.array(signs), nearest_assignment=True))
            if len(found)==4:return found
        if found:return found
    return []
