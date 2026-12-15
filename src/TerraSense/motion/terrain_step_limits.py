"""Project heel advances onto the finite bearing regions of successive contact windows."""
from dataclasses import replace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from .gait import _DWELL_S
from .sole_patch import clip_tread, get_sole_outline
from .walk_errors import WalkFootprintError


def uses_terrain_step_limits(rows):
    return rows is not None and 'requested_cadence_spm' in rows[0]


def get_foothold_interval(problem,hold,side):
    """Admissible nominal shoe-center X, including collision at a higher neighbor."""
    s=hold.surface
    bounds=problem.geometry.support_interval(s,side,hold.rotation,hold.center_m[1])
    if bounds is None:
        raise WalkFootprintError('鞋宽与后跟落点超出踏面 · '+s.shape.name,kind='shoe_lateral_fit')
    lo,hi=bounds
    if s.is_tread and uses_terrain_step_limits(problem.segment_targets):
        # Protect higher faces even when a long shoe spans more than two treads.
        # A shoe can overhang a free edge as long as a finite bearing patch remains.
        corners=problem.geometry.feet_corners_m[side]@hold.rotation.T
        xmin,xmax=corners[:,0].min(),corners[:,0].max()
        for obstacle in problem.geometry.surfaces:
            shape=obstacle.shape
            if shape.end_x_m<lo+xmin or shape.start_x_m>hi+xmax or obstacle is s:
                continue
            z=s.shape.start_z_m
            if max(shape.start_z_m,shape.end_z_m)<=z+1e-9:
                continue
            left,right=shape.start_x_m,shape.end_x_m
            if obstacle.slope>0:
                left=max(left,(z-obstacle.offset_z_m)/obstacle.slope)
            elif obstacle.slope<0:
                right=min(right,(z-obstacle.offset_z_m)/obstacle.slope)
            if right<=s.shape.start_x_m+1e-9:
                lo=max(lo,right-xmin)
            elif left>=s.shape.end_x_m-1e-9:
                hi=min(hi,left-xmax)
    if lo>hi:
        raise WalkFootprintError('鞋底承重点与可落踏面没有交集 · '+s.shape.name,
                                 kind='bearing_interval',surface_id=s.shape.name,low_m=lo,high_m=hi)
    return lo,hi


def _heel_offset(problem,hold,side):
    return float((hold.rotation@problem.heel_offsets_m[side])[0])


def _set_stair_targets(steps,indices,preferred,bounds,requests):
    """Distribute the reachable change in tread-relative heel position across a full flight."""
    for run in np.split(indices, np.flatnonzero(np.diff(indices)!=1)+1):
        if not len(run):
            continue
        cuts=np.flatnonzero([steps[a].end.surface.segment.index!=steps[b].end.surface.segment.index
                             for a,b in zip(run,run[1:])])+1
        for flight in np.split(run,cuts):
            if len(flight)<2:
                continue
            # Across the flight keep a common tread-relative advancement;
            # local toe-out, tread depth and the side-specific heel add their real offsets.
            j=flight
            offsets=np.arange(len(j))-.5*(len(j)-1)
            bias=float(np.mean(requests[j[1:]]-np.diff(preferred[j])))
            relative=bounds[j]-preferred[j,None]
            lo=-np.inf
            hi=np.inf
            for i in range(len(j)-1):
                count=np.arange(1,len(j)-i)
                lo=max(lo,float(np.max((relative[i+1:,0]-relative[i,1])/count)))
                hi=min(hi,float(np.min((relative[i+1:,1]-relative[i,0])/count)))
            correction=np.clip(bias,lo,hi)*offsets
            shift=np.clip(0.,(relative[:,0]-correction).max(),(relative[:,1]-correction).min())
            preferred[j]+=correction+shift


def fit_terrain_footsteps(problem):
    steps=problem.steps
    moving=steps[:-1]
    n=len(moving)
    if not n:
        raise WalkFootprintError('路线只容纳同一对站立足印，缺少下一次前进落足区。',kind='no_forward_foothold')
    rows=problem.segment_targets
    sides=[s.side_index for s in moving]
    initial_side=1-sides[0]
    first=problem.initial[initial_side]
    first_x=first.center_m[0]+_heel_offset(problem,first,initial_side)
    offsets=np.array([_heel_offset(problem,s.end,s.side_index) for s in moving])
    bounds=np.array([get_foothold_interval(problem,s.end,s.side_index) for s in moving])+offsets[:,None]
    requested=np.array([rows[s.end.surface.segment.index]['step_length_m'] for s in moving])
    desired=requested.copy()
    preferred=np.array([s.end_m[0] for s in moving])+offsets
    stairs=np.array([s.end.surface.is_tread for s in moving])
    seed_bounds=bounds.copy()
    for i in np.flatnonzero(stairs):
        hold=moving[i].end
        shape=hold.surface.shape
        outline=get_sole_outline(problem.geometry.feet_corners_m[sides[i]])@hold.rotation.T
        center_x=float(outline[:,0].mean())-offsets[i]
        # Construct the nominal tread-relative offset around a distributed sole load.
        # This preference only seeds the linear fit. Both the fit and subsequent
        # physical window use the full feasible material-contact domain above.
        seed_lo=max(bounds[i,0],shape.start_x_m-center_x)
        seed_hi=min(bounds[i,1],shape.end_x_m-center_x)
        if seed_lo<=seed_hi:
            seed_bounds[i]=[seed_lo,seed_hi]
        preferred[i]=np.clip((shape.start_x_m+shape.end_x_m)*.5+offsets[i],*bounds[i])
        preferred[i]=np.clip(preferred[i],*seed_bounds[i])
    _set_stair_targets(moving,np.flatnonzero(stairs),preferred,seed_bounds,requested)
    desired[0]*=.5
    if n>1:
        desired[-1]*=.5
    changes=np.diff(np.r_[first_x,preferred])
    stair_pairs=stairs&np.r_[first.surface.is_tread,stairs[:-1]]
    desired[stair_pairs]=changes[stair_pairs]
    # A transition includes both real surfaces. The landing window supplies a
    # feasible interval, with reach evaluated between the opposite feet in 3-D.
    previous=[first]+[s.end for s in moving[:-1]]
    lateral=np.array([s.end_m[1]-hold.center_m[1] for s,hold in zip(moving,previous)])
    vertical=np.array([s.end_m[2]-hold.center_m[2] for s,hold in zip(moving,previous)])
    reach2=(1.05*problem.leg_length_m.sum(axis=1).min())**2-lateral**2-vertical**2
    if (reach2<=0).any():
        idx=int(np.argmin(reach2))
        raise WalkFootprintError('相邻两落足区的侧向及垂向距离超出既有人模跨距 · '+moving[idx].end.surface.shape.name,
                                 kind='terrain_step_reach',step_index=idx)
    reach=np.sqrt(reach2)+np.diff(np.r_[_heel_offset(problem,first,initial_side),offsets])
    last_anchor=float(np.clip(preferred[-1],*bounds[-1]))
    bounds[-1]=last_anchor
    delta=np.eye(n)-np.eye(n,k=-1)
    origin=np.r_[first_x,np.zeros(n-1)]
    # Intersect preceding and following reachability before solving. Empty domains
    # identify the first incompatible terrain pair without allocating a pose trajectory.
    for indexes,backward in [(range(n),False),(range(n-2,-1,-1),True)]:
        for i in indexes:
            if backward:
                low,high=bounds[i+1,0]-reach[i+1],bounds[i+1,1]
            else:
                prior=bounds[i-1] if i else (first_x,first_x)
                low,high=prior[0],prior[1]+reach[i]
            bounds[i]=[max(bounds[i,0],low),min(bounds[i,1],high)]
            if bounds[i,1]<bounds[i,0]-1e-9:
                raise WalkFootprintError('相邻踏面可落足区与人体前向跨距没有交集 · '+moving[i].end.surface.shape.name,
                                         kind='terrain_step_reach',step_index=i,heel_x_bounds_m=bounds[i].tolist())
            bounds[i,1]=max(bounds[i])
    stair_matrix=np.eye(n)[stairs]
    rows_x=[delta,stair_matrix]
    targets_x=[desired+origin,preferred[stairs]]
    segment_ids=np.array([step.end.surface.segment.index for step in moving])
    for segment in np.unique(segment_ids):
        steady=(segment_ids==segment)&np.r_[False,segment_ids[:-1]==segment]
        steady[-1]=False
        if steady.any():
            rows_x.append(12*delta[steady].mean(axis=0,keepdims=True))
            targets_x.append([12*float(desired[steady].mean())])
    matrix=np.vstack(rows_x)
    target=np.concatenate(targets_x)
    seed=np.clip(preferred,*bounds.T)
    opt=minimize(lambda x:.5*np.sum((matrix@x-target)**2),seed,jac=lambda x:matrix.T@(matrix@x-target),
                 method='SLSQP',bounds=Bounds(*bounds.T),constraints=LinearConstraint(delta,origin,origin+reach),
                 options={'ftol':1.e-12,'maxiter':150})
    if not opt.success:
        raise WalkFootprintError('整程后跟落点与人体跨距联合求解失败 · '+str(opt.message),kind='terrain_step_reach')
    placements=np.r_[opt.x-offsets,opt.x[-1]-offsets[-1]]
    planted=list(problem.initial)
    previous_start=first
    previous_side=initial_side
    output=[]
    targets=[]
    touch=_DWELL_S
    for i,(s,x) in enumerate(zip(steps,placements)):
        side=s.side_index
        pos=s.end_m.copy()
        pos[0]=x
        pos[2]=s.end.surface.shape.height_at(x)
        hold=replace(s.end,center_m=pos)
        source_row=rows[previous_start.surface.segment.index]
        row=rows[hold.surface.segment.index]
        prior=previous_start.center_m[0]+_heel_offset(problem,previous_start,previous_side)
        heel=x+_heel_offset(problem,hold,side)
        interval=(np.array(get_foothold_interval(problem,hold,side))+_heel_offset(problem,hold,side)).tolist()
        period=.5*(60/source_row['cadence_spm']+60/row['cadence_spm'])
        phase=('closing' if s.final else 'entry' if i==0 else 'stop_approach' if i==n-1
               else 'transition' if previous_start.surface.segment.index!=hold.surface.segment.index else 'steady')
        length=heel-prior
        bounded=[max(0.,interval[0]-prior),min(float(reach[i]),interval[1]-prior)] if i<n else [length,length]
        request=row['step_length_m']
        if phase!='steady':
            reason=phase
        elif abs(length-request)<=1e-6:
            reason='requested_within_region'
        elif request>reach[i]:
            reason='human_reach'
        elif request<bounded[0] or request>bounded[1]:
            reason='next_heel_region'
        elif hold.surface.is_tread:
            reason='shared_tread_offsets'
        else:
            reason='remaining_segment_extent'
        targets.append(dict(step_index=i,side=side,segment_index=hold.surface.segment.index,
                surface=hold.surface.shape.name,source_surface=previous_start.surface.shape.name,phase=phase,
                requested_step_length_m=request,requested_cadence_spm=row['cadence_spm'],
                terrain_limited_step_length_m=float(length),step_time_s=period,requested_step_time_s=60/row['cadence_spm'],
                seed_step_length_bounds_m=bounded,neutral_heel_x_bounds_m=interval,reason=reason,
                previous_seed_heel_x_m=float(prior),max_reachable_heel_advance_m=float(reach[i]) if i<n else None,
                preferred_heel_x_m=float(preferred[i]) if i<n and stairs[i] else None,
                preferred_heel_seed_interval_m=seed_bounds[i].tolist() if i<n and stairs[i] else None))
        obstacle,peak=problem.geometry.get_step_obstacles(planted[side],hold)
        output.append(replace(s,start=planted[side],end=hold,step_over=obstacle,peak_surface_m=peak,
                              liftoff_s=touch+.24*period,touchdown_s=touch+period))
        touch+=period
        planted[side]=hold
        previous_start,previous_side=hold,side
    return replace(problem,steps=output,step_targets=tuple(targets))


def stair_transition_indices(problem):
    """Indices of inserted approach steps before a stair climb, in touchdown order."""
    return {i for surface in (getattr(problem, 'footstep_plan', None) or {}).get('surface_plans', [])
            for i in surface.get('stair_entry', {}).get('transition_step_indices', [])}


def describe_step_execution(problem,feet=None):
    rows=[dict(row) for row in problem.segment_targets or ()]
    event_rows=[]
    if not problem.step_targets:
        def heel_world(hold,side,frame_index=None):
            offset = (problem.heel_offsets_m[side] if problem.heel_offsets_m is not None
                      else problem.foot_offsets_m[side,1])
            if feet is not None and frame_index is not None:
                return feet.centers[frame_index,side] + feet.rotations[frame_index,side] @ offset
            return hold.center_m + hold.rotation @ offset

        heel_by_side={side:heel_world(hold,side) for side,hold in enumerate(problem.initial)}
        previous_touchdown_s=None
        previous_segment_index=None
        transitions=stair_transition_indices(problem)
        for index,step in enumerate(problem.steps):
            side=int(step.side_index)
            segment_index=int(step.end.surface.segment.index)
            row=(problem.segment_targets[segment_index]
                 if problem.segment_targets is not None else {})
            requested_cadence=float(row.get('cadence_spm',problem.parameters['cadence_spm']))
            requested_length=float(row.get(
                'step_length_m',problem.parameters['speed_mps']*60/problem.parameters['cadence_spm']))
            target_heel=heel_world(step.end,side)
            previous_heel=np.asarray(heel_by_side[1-side],dtype=float)
            length_m=float(target_heel[0]-previous_heel[0])
            requested_time_s=60/requested_cadence
            planned_interval_s=(None if previous_touchdown_s is None
                                else float(step.touchdown_s-previous_touchdown_s))
            planned_cadence=(None if planned_interval_s is None or planned_interval_s<=0
                             else 60/planned_interval_s)
            phase=('entry' if index==0 else 'closing' if step.final else
                   'transition' if segment_index!=previous_segment_index or index in transitions else 'steady')
            support_bounds=problem.geometry.support_interval(
                step.end.surface,side,step.end.rotation,step.end.center_m[1])
            heel_offset=target_heel-step.end.center_m
            heel_advance_bounds=(None if support_bounds is None else [
                float(support_bounds[0]+heel_offset[0]-previous_heel[0]),
                float(support_bounds[1]+heel_offset[0]-previous_heel[0]),
            ])
            if phase!='steady':
                reason=phase
            elif abs(length_m-requested_length)<=1e-6:
                reason='requested_within_support_region'
            elif heel_advance_bounds is not None and requested_length>heel_advance_bounds[1]:
                reason='finite_sole_region_or_route_extent'
            elif heel_advance_bounds is not None and requested_length<heel_advance_bounds[0]:
                reason='route_progress_lower_bound'
            else:
                reason='finite_route_step_count_distribution'
            event_rows.append({
                'step_index':index,'side':('left','right')[side],
                'segment_index':segment_index,
                'segment_id':row.get('segment_id',step.end.surface.segment.terrain),
                'terrain':step.end.surface.segment.terrain,
                'surface':step.end.surface.shape.name,'phase':phase,
                'requested_step_length_m':requested_length,
                'planned_step_length_m':length_m,
                'step_length_delta_m':length_m-requested_length,
                'requested_cadence_spm':requested_cadence,
                'requested_step_time_s':requested_time_s,
                'planned_step_interval_s':planned_interval_s,
                'planned_cadence_spm':planned_cadence,
                'liftoff_s':float(step.liftoff_s),'touchdown_s':float(step.touchdown_s),
                'previous_heel_world_m':previous_heel.tolist(),
                'target_heel_world_m':np.asarray(target_heel).tolist(),
                'heel_advance_bounds_m':heel_advance_bounds,
                'reason':reason,'included_in_steady_average':phase=='steady',
            })
            heel_by_side[side]=np.asarray(target_heel,dtype=float)
            previous_touchdown_s=float(step.touchdown_s)
            previous_segment_index=segment_index

        if not rows:
            rows=[{'segment_index':int(segment.index),
                   'segment_id':f'segment_{segment.index}',
                   'terrain':segment.terrain}
                  for segment in problem.geometry.layout]
        for row in rows:
            selected=[event for event in event_rows
                      if event['segment_index']==row['segment_index']
                      and event['included_in_steady_average']]
            changed=[event for event in selected
                     if abs(event['step_length_delta_m'])>1e-6]
            timed=[event for event in selected
                   if event['planned_step_interval_s'] is not None
                   and event['planned_step_interval_s']>0]
            step_intervals=[event['planned_step_interval_s'] for event in timed]
            planned_length=(None if not selected else float(np.mean(
                [event['planned_step_length_m'] for event in selected])))
            planned_cadence=(None if not step_intervals else 60.0*len(timed)/float(sum(step_intervals)))
            planned_speed=(None if not step_intervals else
                           float(sum(event['planned_step_length_m'] for event in timed)
                                 / sum(step_intervals)))
            row.update(
                steady_steps=len(selected),
                adjusted_steps=len(changed),
                adjustment_reasons=sorted({event['reason'] for event in changed}),
                requested_step_length_m=(None if not selected else float(np.mean(
                    [event['requested_step_length_m'] for event in selected]))),
                planned_step_length_m=planned_length,
                applied_step_length_m=planned_length,
                requested_cadence_spm=(None if not selected else float(np.mean(
                    [event['requested_cadence_spm'] for event in selected]))),
                planned_cadence_spm=planned_cadence,
                applied_cadence_spm=planned_cadence,
                planned_speed_mps=planned_speed,
                applied_speed_mps=planned_speed,
                clamped_steps=len(changed),
                clamp_reason=', '.join(sorted({event['reason'] for event in changed})),
            )
        return {'rows':rows,'events':event_rows}
    side=1-problem.steps[0].side_index
    first=problem.initial[side]
    heel=first.center_m[0]+_heel_offset(problem,first,side)
    prior_neutral=heel
    previous_time=_DWELL_S
    for step,target in zip(problem.steps,problem.step_targets,strict=True):
        hold=step.end
        side=step.side_index
        offset=_heel_offset(problem,hold,side)
        neutral=hold.center_m[0]+offset
        after=neutral
        if feet is not None:
            k=int(np.argmin(abs(problem.time_s-step.touchdown_s)))
            after=float((feet.centers[k,side]+feet.rotations[k,side]@problem.heel_offsets_m[side])[0])
        interval=step.touchdown_s-previous_time
        lo,hi=get_foothold_interval(problem,hold,side)
        reach=target['max_reachable_heel_advance_m']
        neutral_delta=float(neutral-prior_neutral)
        planned_bounds=([max(0.,lo+offset-prior_neutral),min(reach,hi+offset-prior_neutral)]
                        if reach is not None else [neutral_delta,neutral_delta])
        outline=get_sole_outline(problem.geometry.feet_corners_m[side])@hold.rotation.T+hold.center_m
        clipped=clip_tread(outline,hold.surface) if hold.surface.is_tread else outline
        def area(poly):
            x,y=poly[:,:2].T
            return abs(x@np.roll(y,1)-y@np.roll(x,1))*.5
        event_rows.append(dict(target,planned_step_length_m=float(after-heel),planned_step_time_s=float(interval),
                              planned_heel_world_x_m=float(after),planned_neutral_heel_world_x_m=float(neutral),
                              planned_neutral_step_length_m=neutral_delta,
                              planned_neutral_step_length_bounds_m=planned_bounds,
                              touchdown_s=step.touchdown_s,liftoff_s=step.liftoff_s,
                              tangent_sole_bearing_fraction=float(area(clipped)/area(outline))))
        previous_time,heel=step.touchdown_s,after
        prior_neutral=neutral
    for row in rows:
        selected=[e for e in event_rows if e['segment_index']==row['segment_index'] and e['phase']=='steady']
        n=len(selected)
        changed=[e for e in selected if abs(e['requested_step_length_m']-e['terrain_limited_step_length_m'])>1e-6]
        row.update(steady_steps=n,clamped_steps=len(changed),clamp_reason=', '.join(sorted({e['reason'] for e in changed})),
                   applied_step_length_m=None,applied_cadence_spm=None,applied_speed_mps=None,
                   planned_step_length_m=None,planned_cadence_spm=None,planned_speed_mps=None)
        if n:
            for prefix,length_key,time_key in [('applied','terrain_limited_step_length_m','step_time_s'),
                                               ('planned','planned_step_length_m','planned_step_time_s')]:
                elapsed=sum(e[time_key] for e in selected)
                advance=sum(e[length_key] for e in selected)
                row.update({prefix+'_step_length_m':advance/n,prefix+'_cadence_spm':60*n/elapsed,prefix+'_speed_mps':advance/elapsed})
    return {'rows':rows,'events':event_rows}
