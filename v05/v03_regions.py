"""Equal-area evidence for competing 40 cm target faces. All distances in metres."""
from dataclasses import dataclass,replace
import numpy as np
from .v03_consensus import face_distance, PERMS


def shared_anchor(top_proposals):
    # One vote per seed for a reference trihedron. Sign/order of normals is arbitrary.
    anchors=[(s,h) for s,candidates in enumerate(top_proposals) for h in candidates]
    ranks=[]
    for s,h in anchors:
        nearest=[min((face_distance(h,b) for b in candidates),default=np.inf)
                 for candidates in top_proposals]
        support=sum(d<=1 for d in nearest)
        if support>=3:
            ranks.append(((-support,np.median(nearest),-h.score),h))
    if not ranks:
        return None
    return min(ranks,key=lambda x:x[0])[1]


@dataclass
class Region:
    cells:list
    supported:bool


def regions(points,top,anchor):
    normals=anchor.normals.copy()
    normals*=np.where(np.median((top-anchor.corner)@normals.T,axis=0)>=0,1.,-1.)[:,None]
    uv=(points-anchor.corner)@normals.T
    # Estimate three coarse shifts using the modal band in each face interior.
    # Each LiDAR gets one translation for all hypotheses, never one per seed.
    shift=np.zeros(3)
    for k in range(3):
        other=[j for j in range(3) if j!=k]
        use=np.all((uv[:,other]>=.08)&(uv[:,other]<.32),axis=1)&(np.abs(uv[:,k])<.20)
        x=uv[use,k]
        if len(x)<12:continue
        bins=np.arange(-.20,.2001,.01)
        counts=np.array([np.sum(abs(x-b)<=.02) for b in bins])
        peak=bins[np.argmax(counts)]
        if np.any((abs(bins-peak)>.06)&(counts>=.9*counts.max())):continue
        shift[k]=np.median(x[abs(x-peak)<=.02])
    aligned=uv-shift
    checks=[]
    for k in range(3):
        other=[j for j in range(3) if j!=k]
        xy=aligned[:,other]
        use=np.all((xy>=.08)&(xy<.32),axis=1)&(abs(aligned[:,k])<=.12)
        ids=np.floor((xy[use]-.08)/.06).astype(int)
        cells=[]; labels=[]
        for pos in np.unique(ids,axis=0):
            block=points[use][(ids==pos).all(axis=1)]
            if len(block)>=3:
                cells.append(block);labels.append(pos)
        enough=bool(len(cells)>=4 and min(np.ptp(labels,axis=0))>=1)
        checks.append(Region(cells,enough))
    return checks,shift


def measure(h,anchor,checks):
    dots=abs(anchor.normals @ h.normals.T)[np.arange(3),PERMS]
    order=PERMS[np.argmax(dots.sum(axis=1))]
    result=[]
    for j,region in zip(order,checks):
        if not region.supported:
            result.append(None);continue
        plane=h.planes[j]
        signed=[cell@plane.normal+plane.offset for cell in region.cells]
        typical=float(np.median([np.median(abs(r)) for r in signed]))
        loc=np.array([np.median(r) for r in signed])
        coherence=float(max(np.mean(loc>.025),np.mean(loc<-.025)))
        result.append((typical,coherence))
    return result


def score_pool(candidates,measurements,veto_enabled=True):
    # The same eligible competing pool defines the floor for every seed.
    best=[min((row[k][0] for row in measurements if row[k] is not None),default=None)
          for k in range(3)]
    scored=[]
    for h,row in zip(candidates,measurements):
        veto=[]; excess=[]
        for k,item in enumerate(row):
            if item is None:continue
            residual,coherence=item
            excess.append(residual-best[k])
            if residual>.035 and residual-best[k]>.020 and coherence>=2/3:
                veto.append(k)
        # Equal test regions and reference alignment for all candidates. Penalize
        # the worst supported face; missing evidence gives no positive score.
        penalty=min(.85,max(excess,default=0.)/.045)
        scored.append((None if veto and veto_enabled else replace(h,score=h.score*(1-penalty)),veto))
    return scored
