"""Coverage and equal-weight target metrics in the locked front LiDAR frame."""
from statistics import mean

CAPACITY = {'top':6, 'left':3, 'right':3}

def _mean(values):
    return mean(values) if values else None

def summarize(rows, initial=()):
    before = {row['slot']:row['pairs'] for row in initial}
    samples = {s:[] for s in CAPACITY}
    normal_samples = {s:[] for s in CAPACITY}
    expected = dict.fromkeys(CAPACITY,0)
    for row in rows:
        for s in CAPACITY:
            key = 'front-'+s
            m = row['pairs'].get(key)
            if m is None:
                continue
            if m.get('expected_faces',3)==3:
                expected[s]+=1
            if m.get('matched_planes',0)>0 and m.get('normal_error_deg') is not None:
                normal_samples[s].append((m['normal_error_deg'], before.get(row['slot'],{}).get(key,{})))
            if m.get('expected_faces',3)!=3:
                continue
            if (m.get('matched_planes')!=3 or m.get('corner_distance_m') is None or
                    m.get('normal_error_deg') is None or not m.get('solve_weighted',{}).get('available',True)):
                continue
            orig=before.get(row['slot'],{}).get(key,{})
            samples[s].append((100*m['corner_distance_m'],m['normal_error_deg'],orig))
    def group(items,n,total,normals):
        paired=[(cm,deg,orig) for cm,deg,orig in items if orig.get('matched_planes')==3 and
                orig.get('corner_distance_m') is not None and orig.get('normal_error_deg') is not None]
        paired_normals=[(value,orig) for value,orig in normals
                        if orig.get('normal_error_deg') is not None]
        return dict(possible=total,expected=n,measured=len(items),corner_cm=_mean([x for x,_,_ in items]),
                    normal_deg=_mean([x for x,_ in normals]),normal_measured=len(normals),paired=len(paired),
                    initial_corner_cm=_mean([100*p['corner_distance_m'] for _,_,p in paired]),
                    initial_normal_deg=_mean([p['normal_error_deg'] for _,p in paired_normals]),
                    paired_corner_cm=_mean([x for x,_,_ in paired]),paired_normal_deg=_mean([x for _,x,_ in paired]))
    return dict(reference='front',unverified_sensors=[s for s in CAPACITY if not samples[s]],
                by_sensor={s:group(samples[s],expected[s],cap,normal_samples[s]) for s,cap in CAPACITY.items()},
                total=group([x for obs in samples.values() for x in obs],sum(expected.values()),sum(CAPACITY.values()),
                            [x for obs in normal_samples.values() for x in obs]))
