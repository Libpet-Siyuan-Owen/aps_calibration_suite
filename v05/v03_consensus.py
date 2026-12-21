"""Select supported trihedral faces using simultaneous views and repeated poses.

Inputs and outputs use the common front coordinate system. All tuning constants
are experimental. Translation from the original installation is never scored.
"""
from dataclasses import dataclass
from itertools import combinations, permutations, product

import numpy as np
from scipy.spatial.transform import Rotation

from .v03_planes import ANGLES, make_extractor, proc


@dataclass
class Target:
    planes: list
    corner: np.ndarray
    score: float
    angle: int
    normals: np.ndarray
    interior_sign: np.ndarray
    nearest_assignment: bool = False


def hypotheses(points, voxel, seed):
    options = []
    def collect(angle, ranked):
        for score, corner, faces, _ in ranked:
            planes = [f[1] for f in faces]
            normals = np.array([p.normal for p in planes])
            signs = []
            for j, n in enumerate(normals):
                distances = np.concatenate([(p.points-corner) @ n for i,p in enumerate(planes) if i!=j])
                low,high = np.quantile(distances,[.15,.85])
                signs.append(1 if low > -.02 and high > .08 else -1 if high < .02 and low < -.08 else 0)
            options.append(Target(planes, corner, score/ranked[0][0],angle,normals,np.array(signs)))
    make_extractor(seed,voxel,[],ANGLES,soft_corner=True,offer=collect)(points)
    return options


PERMS = np.array(list(permutations(range(3))))
def relation(a,b):
    dots = a.normals @ b.normals.T
    possibilities = dots[np.arange(3), PERMS]
    permitted = np.min(abs(possibilities),axis=1) >= np.cos(np.deg2rad(25))
    if permitted.sum()!=1:
        return None
    order = PERMS[permitted][0]
    signs = np.sign(dots[np.arange(3),order])
    signed_normals = b.normals[order]*signs[:,None]
    rot,_ = Rotation.align_vectors(a.normals, signed_normals)
    residual = np.linalg.norm(a.normals - rot.apply(signed_normals),axis=1).mean()
    orientation_conflicts = np.sum(a.interior_sign*b.interior_sign[order]*signs < 0)
    return order,rot.as_matrix(),a.corner-rot.apply(b.corner),residual,orientation_conflicts


@dataclass
class Option:
    ids: tuple
    cost: float
    transforms: dict
    corners: np.ndarray


def options_for_slot(choices):
    names=list(choices)
    pair_maps={}
    for a,b in combinations(names,2):
        pair_maps[a,b] = {(i,j):relation(h,k) for i,h in enumerate(choices[a])
                          for j,k in enumerate(choices[b])}
    options=[]
    for ids in product(*(range(len(choices[s])) for s in names)):
        matched=[pair_maps[a,b][ids[i],ids[j]] for i,j in combinations(range(3),2)
                 for a,b in [(names[i],names[j])]]
        if any(m is None for m in matched):
            continue
        ab,ac,bc=matched
        if not np.array_equal(bc[0][ab[0]],ac[0]):
            continue
        chosen=[choices[s][i] for s,i in zip(names,ids)]
        cost=.08*sum(1-h.score for h in chosen)+sum(.25*m[3]+.07*m[4] for m in matched)
        options.append(Option(ids,float(cost),{names[1]:ab[1:3], names[2]:ac[1:3]},
                              np.array([h.corner for h in chosen])))
    if not options:
        raise ValueError('三雷达没有满足逐面 25° 上限且编号闭合的候选组合')
    return sorted(options,key=lambda o:o.cost)


def compatibility(left,right):
    # Compare the corrections on two observed locations and on normals. The
    # same nonzero rigid motion scores zero, regardless of distance to identity.
    result=np.zeros((len(left),len(right)))
    for sensor in left[0].transforms.keys() & right[0].transforms.keys():
        r,t=zip(*(o.transforms[sensor] for o in left))
        s,u=zip(*(o.transforms[sensor] for o in right))
        dr=np.array(r)[:,None]-np.array(s)[None,:]
        dt=np.array(t)[:,None]-np.array(u)[None,:]
        lp=np.array([o.corners[0] for o in left])
        rp=np.array([o.corners[0] for o in right])
        first=np.linalg.norm(np.einsum('ijab,ib->ija',dr,lp)+dt,axis=-1)
        second=np.linalg.norm(np.einsum('ijab,jb->ija',dr,rp)+dt,axis=-1)
        result+=(first+second)/2 + .20*np.linalg.norm(dr,axis=(2,3))/np.sqrt(2)
    return result


def select_shared(slots):
    # FLT and FRT each have three placements. Enumerate all combinations within
    # each group; then join two shortlists through the common top correction.
    pairs={(i,j):compatibility(slots[i],slots[j]) for i,j in combinations(range(6),2)}
    def shortlist(a,b,c):
        local=[np.array([o.cost for o in slots[i]]) for i in (a,b,c)]
        # Tied pluralities can retain several modes per LiDAR. Search the same
        # combinations in bounded slices when a dense cost cube would be large.
        shape=tuple(len(x) for x in local)
        if np.prod(shape)>2_000_000:
            candidates=[]
            for i,cost in enumerate(local[0]):
                block=(cost+local[1][:,None]+local[2][None,:]+pairs[a,b][i,:,None]
                       +pairs[a,c][i,None,:]+pairs[b,c])
                flat=block.ravel()
                idx=np.argpartition(flat,127)[:128] if len(flat)>128 else np.arange(len(flat))
                candidates.extend((float(flat[j]),i,*np.unravel_index(j,block.shape)) for j in idx)
            best=sorted(candidates)[:128]
            return np.array([r[1:] for r in best]),np.array([r[0] for r in best])
        costs=(local[0][:,None,None]+local[1][None,:,None]+local[2][None,None,:]
               +pairs[a,b][:,:,None]+pairs[a,c][:,None,:]+pairs[b,c][None,:,:])
        ordered=np.argsort(costs,axis=None)[:128]
        return np.array(np.unravel_index(ordered,costs.shape)).T,costs.ravel()[ordered]
    l,cl=shortlist(0,1,2)
    r,cr=shortlist(3,4,5)
    scores=cl[:,None]+cr[None,:]
    for i,j in product(range(3),range(3)):
        scores+=pairs[i,3+j][l[:,i,None], r[None,:,j]]/3
    chosen=None
    for ix in np.argsort(scores,axis=None):
        a,b=np.unravel_index(ix,scores.shape)
        options=[s[k] for s,k in zip(slots,[*l[a],*r[b]])]
        if chosen is None:
            chosen,best_cost=options,scores[a,b]
        elif scores[a,b]>best_cost+.012:
            break
        elif any(np.linalg.norm(x.corners-y.corners,axis=1).max()>.10 for x,y in zip(options,chosen)):
            raise ValueError('共享安装修正后仍有近等价解，物理角点相距超过 10 cm')
    return chosen,float(best_cost)


def face_distance(a,b):
    dots=np.clip(np.abs(a.normals@b.normals.T),0,1)
    min_dot=dots[np.arange(3),PERMS].min(axis=1).max()
    return max(np.linalg.norm(a.corner-b.corner)/.05,np.degrees(np.arccos(min_dot))/5)
