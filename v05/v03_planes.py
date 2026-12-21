"""Adaptive RANSAC proposals and robust support width."""
import math
import numpy as np
from . import lidar_cube_processing as proc

def sample_budget(inliers, size, confidence=.99, floor=100, cap=5000):
    probability = math.comb(inliers, 3) / math.comb(size, 3)
    if probability == 1:
        return floor
    if probability == 0:
        return cap
    required = math.ceil(math.log1p(-confidence) / math.log1p(-probability))
    return min(cap, max(floor, required))


FRACTION =.70
WIDTH_ANGLES=np.deg2rad(np.arange(0,180,3))
DIRECTIONS=np.stack((np.cos(WIDTH_ANGLES),np.sin(WIDTH_ANGLES)))

def support_width(points,normal):
    normal=np.asarray(normal)/np.linalg.norm(normal)
    tangent=np.cross(normal,np.eye(3)[np.argmin(abs(normal))])
    tangent/=np.linalg.norm(tangent)
    axes=np.stack((tangent,np.cross(normal,tangent)))
    xy=(points-points.mean(0))@axes.T
    projections=np.sort(xy@DIRECTIONS,axis=0)
    k=math.ceil(FRACTION*len(points))
    return float(np.min(projections[k-1:]-projections[:len(points)-k+1]))

ANGLES = (85, 84, 83, 82, 80)
MIN_POINTS = 20


def candidates(points, previous, angle, rng, voxel):
    """Score hypotheses with a common pilot bandwidth; estimate final distance per face."""
    size = len(points)
    minimum = max(MIN_POINTS, math.ceil(.03 * size))
    if size < minimum:
        return [], False
    limit = np.cos(np.deg2rad(angle))
    prior = np.asarray(previous).reshape(-1, 3)
    best = []
    used, budget = 0, 5000
    angle_rejected = False
    anchor = points.mean(0)
    while used < budget:
        batch = min(64, budget - used)
        ids = rng.integers(size, size=(batch, 3))
        invalid = (ids[:, 0] == ids[:, 1]) | (ids[:, 0] == ids[:, 2]) | (ids[:, 1] == ids[:, 2])
        while invalid.any():
            ids[invalid] = rng.integers(size, size=(invalid.sum(), 3))
            invalid = (ids[:, 0] == ids[:, 1]) | (ids[:, 0] == ids[:, 2]) | (ids[:, 1] == ids[:, 2])
        used += batch
        a, b, c = points[ids].transpose(1, 0, 2)
        normals = np.cross(b-a, c-a)
        norm = np.linalg.norm(normals, axis=1)
        valid = norm > 1e-8
        normals = normals[valid] / norm[valid, None]
        offsets = -np.einsum('ij,ij->i', normals, a[valid])
        admissible = np.all(np.abs(normals @ prior.T) < limit, axis=1)
        if not admissible.any():
            continue
        normals, offsets = normals[admissible], offsets[admissible]
        err = np.abs(points @ normals.T + offsets)
        ranks = np.maximum(0., 1 - (err / .018)**2).sum(0)
        for j in np.argsort(ranks)[-3:][::-1]:
            pilot = points[err[:, j] <= .025]
            if len(pilot) < minimum:
                continue
            fit = proc.fit_plane(pilot, .018)
            signed = pilot @ fit.normal + fit.offset
            # Exclude the outer footprint for the scale estimate when sufficiently populated.
            _, _, basis = np.linalg.svd(pilot - pilot.mean(0), full_matrices=False)
            xy = pilot @ basis[:2].T
            lo, hi = np.quantile(xy, [.10, .90], axis=0)
            interior = signed[np.all((xy >= lo) & (xy <= hi), axis=1)]
            residual = interior if len(interior) >= MIN_POINTS else signed
            mad = np.median(np.abs(residual - np.median(residual)))
            tau = float(np.clip(2.5 * 1.4826 * mad, .01, .025))
            mask = np.abs(points @ fit.normal + fit.offset) <= tau
            if mask.sum() < minimum:
                continue
            fit = proc.fit_plane(points[mask], tau)
            err_fit = np.abs(points @ fit.normal + fit.offset)
            mask = err_fit <= tau
            support = points[mask]
            if len(support) < minimum:
                continue
            widths = np.linalg.svd(support-support.mean(0), compute_uv=False) / math.sqrt(len(support))
            if widths[1] < max(.025, voxel) or max(proc.plane_spans(support)) > 1.0:
                continue
            if np.any(np.abs(prior @ fit.normal) >= limit):
                angle_rejected = True
                continue
            result = proc.PlaneResult(fit.normal,fit.offset,mask,err_fit,support, distance_threshold=tau)
            score = float(np.maximum(0., 1 - (err_fit/.018)**2).sum())
            item = (score, result, tau, minimum)
            distinct = []
            for old in best:
                plane = old[1]
                dot = plane.normal @ fit.normal
                separation = abs((fit.normal @ anchor + fit.offset) - np.sign(dot)*(plane.normal @ anchor + plane.offset))
                if abs(dot) > .9986 and separation < .02:
                    item = max((item,old),key=lambda x:x[0])
                else:
                    distinct.append(old)
            best = sorted(distinct+[item],key=lambda x:-x[0])[:3]
        if best:
            budget = sample_budget(len(best[0][1].points), size, floor=128,cap=5000)
    return best, angle_rejected


def make_extractor(seed, voxel, log, angles, soft_corner=False, offer=None):
    def extract(points, diagnostics=None, **unused):
        points = np.asarray(points, dtype=float)
        last = []
        # Reuse first-face proposals across angle levels. Subsequent stages use a fixed
        # random stream for each branch to avoid re-rolling solely to obtain a PASS.
        first, _ = candidates(points, [], angles[0], np.random.default_rng(seed), voxel)
        for angle in angles:
            branches = [([f], points[~f[1].inlier_mask], f[0]) for f in first]
            for depth in (1, 2):
                expanded = []
                for idx,(faces,remaining,score) in enumerate(branches):
                    rng = np.random.default_rng(seed+173*depth+idx)
                    options,_ = candidates(remaining,[f[1].normal for f in faces],angle,rng,voxel)
                    for f in options:
                        expanded.append((faces+[f],remaining[~f[1].inlier_mask],score+f[0]))
                branches = sorted(expanded,key=lambda x:-x[2])[:4]
                if not branches:
                    break
            ranked = []
            for faces, remaining, score in branches:
                if len(faces)!=3:
                    continue
                corner=proc.trihedral_corner([f[1] for f in faces])
                if corner is None:
                    continue
                # Visible faces share the same corner. Reject extrapolation well
                # outside the measured patches of this 40 cm target.
                gap = max(np.min(np.linalg.norm(f[1].points-corner,axis=1)) for f in faces)
                # Sparse scan lines may miss a real corner. Optionally veto only
                # beyond a 40 cm face diagonal plus measurement tolerance.
                if gap > (.40 * np.sqrt(2) + .025 if soft_corner else .18):
                    continue
                ranked.append((score/(1+gap),corner,faces,remaining))
            ranked.sort(key=lambda x:-x[0])
            if ranked:
                score,corner,faces,remaining = ranked[0]
                if offer is not None:
                    offer(angle, ranked)
                    return [f[1] for f in faces], remaining
                if any(s>.97*score and np.linalg.norm(c-corner)>.10 for s,c,_,_ in ranked[1:]):
                    last = ['ambiguous corners more than 10 cm apart']
                    break
                log.append(dict(angle=angle, thresholds=[f[2] for f in faces], minimum=[f[3] for f in faces]))
                return [f[1] for f in faces],remaining
            if not first:
                break
        if diagnostics is not None:
            diagnostics.extend(last or ['insufficient supported three-face combinations'])
        log.append(dict(angle=None))
        return [],points
    return extract
