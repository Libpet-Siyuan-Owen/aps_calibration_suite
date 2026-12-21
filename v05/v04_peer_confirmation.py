"""Use two other views to distinguish competing measured surfaces during replay."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .lidar_cube_processing import match_plane_directions
from .v03_consensus import face_distance
from .v03_regions import shared_anchor


def ordered(reference, target):
    pairs, reason = match_plane_directions(reference.normals, target.normals)
    return None if reason else [target.planes[j] for _,j in pairs]


def samples(face):
    pts = face.points
    n = face.normal
    u = np.cross(n, np.eye(3)[np.argmin(abs(n))])
    u /= np.linalg.norm(u)
    uv = pts @ np.stack((u, np.cross(n,u))).T
    _, cells = np.unique(np.floor(uv/.04).astype(int),axis=0,return_inverse=True)
    return np.array([np.median(pts[cells==i],axis=0) for i in range(cells.max()+1)])


def peer_board(front, peer):
    planes = ordered(front, peer)
    if planes is None:return None
    patches = [[samples(a),samples(b)] for a,b in zip(front.planes,planes)]
    u,_,vt = np.linalg.svd(front.normals)
    axes = u@vt
    def residual(x):
        ns = Rotation.from_rotvec(x[:3]).apply(axes)
        c = front.corner+x[3:]
        return np.concatenate([((p-c)@n)/np.sqrt(len(p)) for n,group in zip(ns,patches) for p in group])
    fit = least_squares(residual,np.zeros(6),max_nfev=40)
    if not fit.success or np.linalg.matrix_rank(fit.jac)<6:return None
    return patches,Rotation.from_rotvec(fit.x[:3]).apply(axes),front.corner+fit.x[3:]


def evidence(a,b,model):
    """Evaluate both candidates on identical occupied regions of both peer views."""
    patches,ns,c = model
    loss = [[],[],[]]
    for i,(pa,pb) in enumerate(zip(a,b)):
        # An unrelated, poorly sampled face cannot distinguish these two choices.
        sign=1 if pa.normal@pb.normal>=0 else -1
        ref_points=np.vstack(patches[i])
        gap=np.quantile(abs(ref_points@(pa.normal-sign*pb.normal)+pa.offset-sign*pb.offset),.75)
        if abs(pa.normal@pb.normal)>=np.cos(np.deg2rad(5)) and gap<=.020:
            continue
        n = ns[i]
        # Project onto the peer board to check tangential overlap independently of depth.
        def flatten(p):return p-np.outer(p@n,n)
        trees = [cKDTree(flatten(f.points)) for f in (pa,pb)]
        face_loss=[]
        for points in patches[i]:
            xy=flatten(points)
            keep=np.logical_and.reduce([tree.query(xy)[0]<=.07 for tree in trees])
            if keep.sum()<4 or np.linalg.svd(xy[keep]-xy[keep].mean(0),compute_uv=False)[1]/np.sqrt(keep.sum())<.025:
                break
            p=points[keep]
            board_points=p-np.outer((p-c)@n,n)
            face_loss.append([[np.median(abs(q@f.normal+f.offset)) for f in (pa,pb)] for q in (p,board_points)])
        if len(face_loss)!=2:return None
        for j in range(2):loss[j].append(face_loss[j][0])
        loss[2].append(np.mean([v[1] for v in face_loss],axis=0))
    return np.max(loss,axis=1) if loss[0] else None


def compare_group(group,front,model):
    losers=set()
    events=[]
    for i,a in enumerate(group):
        for j in range(i+1,len(group)):
            b=group[j]
            if abs(a.score-b.score)>.05 or face_distance(a,b)<=1:continue
            fa,fb=ordered(front,a),ordered(front,b)
            loss=evidence(fa,fb,model) if model is not None and fa is not None and fb is not None else None
            event=dict(candidates=[i,j],decision='ambiguous')
            if model is None:event['reason']='另一视角缺少稳定参考三面'
            elif fa is None or fb is None:event['reason']='无法唯一对应前雷达三面'
            elif loss is None:event['reason']='差异面缺少足够的共同面内采样'
            if loss is not None:
                event['reason']='其他视角未一致超过确认余量'
                event['residuals_mm']=(loss*1000).round(3).tolist()
                delta=loss[:,1]-loss[:,0]
                if np.all(delta>.005) or np.all(delta<-.005):
                    loser=j if delta[0]>0 else i
                    losers.add(loser)
                    event.update(decision='peer_agreement',discard=loser)
                    del event['reason']
            events.append(event)
    return ([h for i,h in enumerate(group) if i not in losers] or group),events


def confirm_competitors(pools, independent, front, models):
    side_sensor,top=[s for s in pools if s!='front']
    audit={}
    for side,other in ((side_sensor,top),(top,side_sensor)):
        groups=pools[side]
        events=[]
        peer=shared_anchor(independent[other])
        model=peer_board(front,peer) if peer is not None else None
        models[side]=model
        for seed,group in enumerate(groups):
            groups[seed],comparisons=compare_group(group,front,model)
            events.extend(dict(seed=seed,**e) for e in comparisons)
        audit[side]=events
    return audit
