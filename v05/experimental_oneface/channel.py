"""Held-out channel-pattern diagnostics and leave-one-channel plane sensitivity."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.stats import spearmanr
from ..lidar_cube_core import Bag, POINT_TYPES, stamp_ns

def plane(points):
    c=points.mean(0)
    _,_,vt=np.linalg.svd(points-c,full_matrices=False)
    return vt[-1],-vt[-1]@c,vt[:2]
def beam_check(pts,ring,anchors,detailed=False):
    """Measure plane sensitivity when one scan line drops out.

    The original three-value return is kept for callers that only need the
    scalar uncertainty.  With ``detailed=True`` a fourth value contains one
    record per dropped scan line, including normal and anchored offset change.
    """
    n,d,axes=plane(pts)
    xy=pts@axes.T
    keys=np.floor((xy-xy.min(0))/.03).astype(int)
    _,inv=np.unique(keys,axis=0,return_inverse=True)
    def cells(mask):
        return np.array([np.median(pts[(inv==k)&mask],axis=0) for k in np.unique(inv[mask])])
    mask=np.ones(len(pts),bool);q=cells(mask)
    ref,off,_=plane(q)
    anc=np.asarray(anchors);shifts=[];changes=[]
    unique,counts=np.unique(ring,return_counts=True)
    for k in unique[counts>=5]:
        left=cells(ring!=k)
        if len(np.unique(ring[ring!=k]))<2 or len(left)<6:continue
        if np.linalg.svd(left-left.mean(0),compute_uv=False)[1]/np.sqrt(len(left))<.025:continue
        nn,dd,_=plane(left)
        if nn@ref<0:nn,dd=-nn,-dd
        angle=float(np.degrees(np.arccos(np.clip(nn@ref,-1.,1.))))
        anchored=np.asarray(anc@(nn-ref)+dd-off,float)
        shift=float(1000*np.quantile(abs(anchored),.75))
        shifts.append(shift)
        changes.append(dict(channel=int(k),normal_change_deg=angle,
                            offset_change_mm=shift,offset_median_mm=float(1000*np.median(anchored)),
                            support_cells=int(len(left))))
    scalar=float(np.quantile(shifts,.75)) if len(shifts)>=2 else None
    if not detailed:
        return scalar,len(shifts),len(q)
    if changes:
        normal=np.asarray([x['normal_change_deg'] for x in changes],float)
        offset=np.asarray([x['offset_change_mm'] for x in changes],float)
        summary=dict(normal_std_deg=float(np.std(normal,ddof=1)) if len(normal)>=2 else 0.,
                     normal_p95_deg=float(np.percentile(normal,95)),
                     offset_std_mm=float(np.std(offset,ddof=1)) if len(offset)>=2 else 0.,
                     offset_p95_mm=float(np.percentile(offset,95)),
                     changes=changes)
    else:
        summary=dict(normal_std_deg=None,normal_p95_deg=None,
                     offset_std_mm=None,offset_p95_mm=None,changes=[])
    return scalar,len(changes),len(q),summary

def fetch(bag,side,tf,bounds):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    parts=[]; rr=[]; ff=[]; ts=[]
    b=Bag(bag);topic=b.lidar_topics()[side]
    for j,data in enumerate(b.records(topic)):
        m=deserialize_message(data,PointCloud2)
        if not j:
            fields={f.name:f for f in m.fields};rc='channel' if 'channel' in fields else 'ring'
            names=['x','y','z',rc]; dt=np.dtype(dict(names=names,
                formats=[('>' if m.is_bigendian else '<')+POINT_TYPES[fields[k].datatype] for k in names],
                offsets=[fields[k].offset for k in names],itemsize=m.point_step))
        z=np.ndarray((m.height,m.width),dtype=dt,buffer=m.data,strides=(m.row_step,m.point_step)).ravel()
        p=tf.apply(np.stack([z[k] for k in 'xyz'],axis=1))
        inside=((p>=bounds[:,0])&(p<=bounds[:,1])).all(1)
        parts.append(p[inside]);rr.append(z[rc][inside]);ff.append(np.full(inside.sum(),j));ts.append(stamp_ns(m.header.stamp))
    return np.vstack(parts),np.concatenate(rr),np.concatenate(ff),np.array(ts)

def analyze(p,ring,fr,ts,origin,patches):
    norms=np.array([np.linalg.svd(x-x.mean(0),full_matrices=False)[2][-1] for x in patches])
    # Positive distances are on the side of the plane further from the sensor.
    norms*=np.array([1 if n@(x.mean(0)-origin)>0 else -1 for n,x in zip(norms,patches)])[:,None]
    ds=np.array([-n@x.mean(0) for n,x in zip(norms,patches)])
    residual=p@norms.T+ds;own=abs(residual).argmin(1)
    for k,(n,x) in enumerate(zip(norms,patches)):
        u=np.cross(n,np.eye(3)[np.argmin(abs(n))]);u/=np.linalg.norm(u);basis=np.c_[u,np.cross(n,u)]
        poly=ConvexHull(x@basis).equations
        possible=(own==k)&(abs(residual[:,k])<=.05)
        xy=p[possible]@basis
        inner=(xy@poly[:,:2].T+poly[:,2]).max(1)<=-.02
        xy=xy[inner];e=residual[possible,k][inner];r=ring[possible][inner];f=fr[possible][inner]
        a=ts[f] <= (ts.min()+ts.max())//2;b=~a
        rec=dict(measurable=False,persistent_amplitude_mm=None,stable_channel_pattern=False,
                 retained_raw=int(len(e)),rings=[],channel_plane_diffs=[],
                 channel_plane_tilt_p95_deg=None,channel_plane_offset_std_mm=None,
                 channel_plane_rms_median_mm=None,reason='',correlation=None)
        if min(a.sum(),b.sum())<50:
            rec['reason']='insufficient board interior returns';yield rec;continue
        xy-=xy.mean(0);X=np.c_[np.ones(len(e)),xy]
        _,cell=np.unique(np.floor(xy/.035).astype(int),axis=0,return_inverse=True)
        # Fit offset and both slopes on the first half only. Equal occupied-cell
        # contributions prevent an individual dense stripe from tilting the plane.
        basisrows=[];obs=[]
        for cellno in np.unique(cell[a]):
            subset=(cell==cellno)&a
            if subset.sum()>=3:
                basisrows.append(np.median(X[subset],axis=0));obs.append(np.median(e[subset]))
        if len(obs)<6 or np.linalg.matrix_rank(basisrows)<3:
            rec['reason']='insufficient two-dimensional occupied area';yield rec;continue
        B=np.array(basisrows);y=np.array(obs);beta=np.linalg.lstsq(B,y,rcond=None)[0]
        for _ in range(4):
            w=1/np.hypot(1,(y-B@beta)/.008)
            beta=np.linalg.lstsq(B*np.sqrt(w[:,None]),y*np.sqrt(w),rcond=None)[0]
        e=1000*(e-X@beta)/np.sqrt(1+sum(beta[1:]**2))
        m1=[];m2=[]
        for ringid in np.unique(r):
            aa=a&(r==ringid);bb=b&(r==ringid)
            if min(aa.sum(),bb.sum())<10 or min(len(np.unique(f[aa])),len(np.unique(f[bb])))<3 or min(len(np.unique(cell[aa])),len(np.unique(cell[bb])))<2:continue
            m1.append(float(np.median(e[aa])));m2.append(float(np.median(e[bb])))
            rec['rings'].append(dict(channel=int(ringid),a_mm=m1[-1],b_mm=m2[-1],samples=[int(aa.sum()),int(bb.sum())]))
            both=r==ringid
            if both.sum()>=20:
                Br=X[both];yr=e[both]
                beta_r=np.linalg.lstsq(Br,yr,rcond=None)[0]
                residual_r=yr-Br@beta_r
                rec['channel_plane_diffs'].append(dict(
                    channel=int(ringid),
                    tilt_deg=float(np.degrees(np.arctan(np.linalg.norm(beta_r[1:])/1000.))),
                    offset_mm=float(beta_r[0]),
                    rms_mm=float(np.sqrt(np.mean(residual_r**2))),
                    samples=int(both.sum())))
        rec['channel_count']=len(m1)
        if len(m1)<4:
            rec['reason']='fewer than four supported channels';yield rec;continue
        aa=np.array(m1)-np.median(m1);bb=np.array(m2)-np.median(m2)
        pattern=np.where(aa*bb>0,np.sign(aa)*np.minimum(abs(aa),abs(bb)),0)
        amp=float(np.ptp(np.quantile(pattern,[.1,.9])))
        rho=float(spearmanr(aa,bb)[0]) if np.ptp(aa) and np.ptp(bb) else 0.
        err=float(np.quantile(abs(aa-bb),.75))
        diffs=rec['channel_plane_diffs']
        if diffs:
            tilts=np.asarray([x['tilt_deg'] for x in diffs],float)
            offsets=np.asarray([x['offset_mm'] for x in diffs],float)
            rms=np.asarray([x['rms_mm'] for x in diffs],float)
            rec.update(channel_plane_tilt_p95_deg=float(np.percentile(tilts,95)),
                       channel_plane_offset_std_mm=float(np.std(offsets,ddof=1)) if len(offsets)>=2 else 0.,
                       channel_plane_rms_median_mm=float(np.median(rms)))
        rec.update(measurable=True,persistent_amplitude_mm=amp,correlation=rho,half_disagreement_mm=err,
                   stable_channel_pattern=bool(amp>=5 and rho>=.70 and err<=.35*amp),
                   plane_tilt_deg=float(np.degrees(np.arctan(np.linalg.norm(beta[1:])/1000.))))
        yield rec
