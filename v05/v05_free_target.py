"""V05 free-normal target optimizer. The default target has nine DOF.

Both parameterizations share the exact point-plane pseudo-Huber objective,
existing face weights, lambda=1 corner term, front lock and position prior.
Each free target has 3 unit normals (2 DOF each) and one common corner (3 DOF).
No per-sensor/per-face nuisance offsets or channel compensation are added.
"""
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation

from .lidar_cube_core import Transform
from .lidar_cube_joint import seed_board
from .v05_corner_constraints import prepare as prepare_corners, residual_jacobian

def skew(p):
    a,b,c=p
    return np.array([[0.,-c,b],[c,0.,-a],[-b,a,0.]])

def right_jacobian(w):
    angle=np.linalg.norm(w);k=skew(w)
    if angle<1e-5:return np.eye(3)-.5*k+k@k/6.
    return np.eye(3)-(1-np.cos(angle))/angle**2*k+(angle-np.sin(angle))/angle**3*(k@k)

def tangent(n):
    u=np.cross(n,np.eye(3)[np.argmin(abs(n))]);u/=np.linalg.norm(u)
    return np.column_stack((u,np.cross(n,u)))

def scalar_kernel(e,scale=.015):
    b=np.sqrt(1+(e/scale)**2);a=np.sqrt(2/(b+1))
    return a*e,1/(a*b)

def vector_kernel(r,scale=.015):
    squared=float(r@r);b=float(np.sqrt(1+squared/scale**2));a=float(np.sqrt(2/(b+1)))
    derivative=a*np.eye(3)-a*np.outer(r,r)/(2*b*(b+1)*scale**2)
    return a*r,derivative

class Problem:
    def __init__(self,data,model='free',corner_lambda=1.,position_penalty=.02):
        self.data=data;self.model=model;self.corner_lambda=corner_lambda;self.position_penalty=position_penalty
        self.cancelled=data.get('cancelled',lambda:False)
        self.sides=data['sides'];self.mount_cols=6*(len(self.sides)-1)
        self.width=6 if model=='orthogonal' else 9
        self.count=self.mount_cols+self.width*len(data['caps']);self.sigma=.01
        self.weights=[[data['snapshots'][v.slot]['by_sensor'][s] for s in cap.sides] for cap,v in zip(data['caps'],data['previews'])]
        self.corner_audit={};self.corners=prepare_corners(data['caps'],self.weights,corner_lambda,self.corner_audit)
        old={s:t for cap in data['caps'] for s,t in cap.baseline.items()};front=old['front']
        self.origins={s:(front.inverse()@old[s]).translation for s in self.sides}
        self.seeds=[]
        for cap in data['caps']:
            if all(len(p)>=3 for p in cap.surfaces[0]):axes,center=seed_board(cap.surfaces[0])
            else:
                axes,center=cap.metadata['board_seed'];u,_,vt=np.linalg.svd(axes);axes=u@vt
            self.seeds.append((np.asarray(axes),np.asarray(center),[tangent(n) for n in axes]))

    def mount(self,x,side):
        if side=='front':return Transform.identity(),np.eye(3),None
        offset=6*(self.sides.index(side)-1);w=x[offset:offset+3];delta=x[offset+3:offset+6]
        rot=Rotation.from_rotvec(w);origin=self.origins[side]
        return Transform(rot,origin+delta-rot.apply(origin)),right_jacobian(w),offset

    def target(self,x,k):
        offset=self.mount_cols+self.width*k;axes,center,bases=self.seeds[k]
        if self.model=='orthogonal':
            w=x[offset:offset+3];r=Rotation.from_rotvec(w)
            return r.apply(axes),center+x[offset+3:offset+6],None,r.as_matrix(),right_jacobian(w),offset
        normals=[];derivatives=[]
        for i,(n,basis) in enumerate(zip(axes,bases)):
            value=n+basis@x[offset+2*i:offset+2*i+2];length=np.linalg.norm(value);value/=length
            normals.append(value);derivatives.append((np.eye(3)-np.outer(value,value))@basis/length)
        return np.asarray(normals),center+x[offset+6:offset+9],derivatives,None,None,offset

    def evaluate(self,x,jacobian=False,priors=True):
        if self.cancelled():raise InterruptedError('联合拟合已停止')
        residuals=[];ii=[];jj=[];vv=[];row_offset=0
        def append(value,blocks):
            nonlocal row_offset
            value=np.atleast_1d(value);residuals.append(value)
            if jacobian:
                for columns,array in blocks:
                    array=np.asarray(array);columns=np.atleast_1d(columns)
                    if array.ndim==1:array=array[:,None]
                    ii.extend(np.repeat(np.arange(row_offset,row_offset+len(value)),len(columns)).tolist())
                    jj.extend(np.tile(columns,len(value)).tolist());vv.extend(array.ravel().tolist())
            row_offset+=len(value)
        for k,cap in enumerate(self.data['caps']):
            normals,center,dn,rb,jrb,bo=self.target(x,k)
            ci=bo+(3 if self.model=='orthogonal' else 6)
            for side,faces,ws in zip(cap.sides,cap.surfaces,self.weights[k]):
                pose,jr,mi=self.mount(x,side);rot=pose.rotation.as_matrix()
                for axis,(n,p,w) in enumerate(zip(normals,faces,ws)):
                    if w<=0:continue
                    q=pose.apply(p);e=(q-center)@n;z,derivative=scalar_kernel(e)
                    scale=np.sqrt(w/len(p))/self.sigma;blocks=[]
                    if jacobian:
                        if mi is not None:
                            v=p-self.origins[side]
                            jrot=np.cross(v,rot.T@n)@jr
                            jm=np.column_stack((jrot,np.broadcast_to(n,q.shape)))
                            blocks.append((np.arange(mi,mi+6),jm*(derivative*scale)[:,None]))
                        if self.model=='orthogonal':
                            n0=self.seeds[k][0][axis]
                            jb=np.cross(np.broadcast_to(n0,q.shape),(q-center)@rb)@jrb
                            blocks.append((np.arange(bo,bo+3),jb*(derivative*scale)[:,None]))
                        else:
                            blocks.append((np.arange(bo+2*axis,bo+2*axis+2),((q-center)@dn[axis])*(derivative*scale)[:,None]))
                        blocks.append((np.arange(ci,ci+3),-np.broadcast_to(n,q.shape)*(derivative*scale)[:,None]))
                    append(z*scale,blocks)
                observation=self.corners.get((k,side))
                if observation is not None and self.corner_lambda:
                    raw,js,jc=residual_jacobian(pose,center,observation)
                    z,derivative=vector_kernel(raw);scale=np.sqrt(self.corner_lambda)/self.sigma;blocks=[]
                    if jacobian:
                        if mi is not None:
                            # Map sensor-origin/rotation-vector coordinates to
                            # the production left-SE(3) Jacobian coordinates.
                            g=np.zeros((6,6));a=rot@jr
                            g[:3,:3]=a;g[3:,:3]=skew(self.origins[side]+x[mi+3:mi+6])@a;g[3:,3:]=np.eye(3)
                            blocks.append((np.arange(mi,mi+6),scale*derivative@js@g))
                        blocks.append((np.arange(ci,ci+3),scale*derivative@jc[:,3:]))
                    append(z*scale,blocks)
        if priors and self.position_penalty:
            scale=np.sqrt(self.position_penalty)/self.sigma
            for s in self.sides[1:]:
                _,_,mi=self.mount(x,s)
                append(x[mi+3:mi+6]*scale,[(np.arange(mi+3,mi+6),np.eye(3)*scale)])
        if jacobian:return coo_matrix((vv,(ii,jj)),shape=(row_offset,self.count)).tocsr()
        return np.concatenate(residuals)

    def diagnostics(self,x):
        jac=self.evaluate(x,True,priors=False);h=(jac.T@jac).toarray();m=self.mount_cols
        singular=np.linalg.svd(h,compute_uv=False);tol=singular[0]*self.count*np.finfo(float).eps
        rank=int(np.count_nonzero(singular>tol));target_rank=int(np.linalg.matrix_rank(h[m:,m:],tol=tol))
        targets=[]
        for k,view in enumerate(self.data['previews']):
            n,c,*_=self.target(x,k)
            angles=[float(np.degrees(np.arccos(np.clip(n[i]@n[j],-1,1)))) for i,j in ((0,1),(0,2),(1,2))]
            targets.append(dict(slot=view.slot,angles_deg=angles,max_right_angle_error_deg=max(abs(a-90) for a in angles),
                                normal_condition=float(np.linalg.cond(n)),corner=c.tolist()))
        return dict(measurement_rank=rank,target_rank=target_rank,mount_rank=rank-target_rank,required_mount_rank=m,
                    common_targets=targets,max_target_right_angle_error_deg=max(t['max_right_angle_error_deg'] for t in targets),
                    corner_constraint=self.corner_audit['corner_constraint'])

def fit(data,model='free',corner_lambda=1.,position_penalty=.02):
    p=Problem(data,model,corner_lambda,position_penalty);start=time.monotonic();x=np.zeros(p.count)
    result=least_squares(p.evaluate,x,jac=lambda x:p.evaluate(x,True),method='trf',tr_solver='lsmr',
         tr_options=dict(atol=1e-12,btol=1e-12,maxiter=1000),x_scale='jac',max_nfev=300,
         ftol=1e-11,xtol=1e-11,gtol=1e-10)
    if not result.success or not np.isfinite(result.x).all() or not np.isfinite(result.fun).all():
        raise ValueError('自由三面联合求解未收敛：'+str(result.message))
    poses=[p.mount(result.x,s)[0] for s in p.sides]
    diagnostics=p.diagnostics(result.x)
    j=p.evaluate(result.x,True);h=(j.T@j).toarray();g=np.asarray(j.T@result.fun).ravel()
    remaining=np.linalg.lstsq(h,-g,rcond=None)[0][:p.mount_cols].reshape(-1,6)
    diagnostics.update(success=bool(result.success),message=result.message,nfev=int(result.nfev),
                       optimality=float(result.optimality),cost_initial=float(p.evaluate(x)@p.evaluate(x)),
                       cost_final=float(result.fun@result.fun),elapsed_s=time.monotonic()-start,
                       remaining_mount_translation_step_mm=float(1000*np.linalg.norm(remaining[:,3:],axis=1).max()),
                       remaining_mount_rotation_step_deg=float(np.degrees(np.linalg.norm(remaining[:,:3],axis=1).max())))
    if diagnostics['mount_rank']!=p.mount_cols:raise ValueError(f"有效面仅约束外参 {diagnostics['mount_rank']}/{p.mount_cols} 个自由度")
    if any(t['normal_condition']>100 for t in diagnostics['common_targets']):raise ValueError('公共三面法向近线性相关，无法可靠确定交点')
    return poses,diagnostics


def fit_free(captures, cancelled, sides, face_weights, position_penalty, corner_lambda, geometry=None):
    """Adapt the public joint API while preserving frozen per-face weights."""
    from types import SimpleNamespace
    if cancelled():
        raise InterruptedError('联合拟合已停止')
    views = [SimpleNamespace(slot=f'{i}:{cap.bag.name}') for i, cap in enumerate(captures)]
    snapshots = {view.slot: {'by_sensor': {s: w for s, w in zip(cap.sides, weights)}}
                 for view, cap, weights in zip(views, captures, face_weights)}
    data = dict(caps=captures, sides=tuple(sides), previews=views,
                snapshots=snapshots, cancelled=cancelled)
    poses, diagnostics = fit(data, model='free', corner_lambda=corner_lambda,
                             position_penalty=position_penalty)
    if geometry is not None:
        geometry.update(diagnostics)
        geometry.update(target_model='free_normals', target_dof_per_capture=9,
                        shared_corner=True, required=diagnostics['required_mount_rank'])
    return poses
