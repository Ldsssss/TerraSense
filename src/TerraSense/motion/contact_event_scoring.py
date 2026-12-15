"""Match geometric sole-contact events to the planned footstep sequence."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContactMatchTolerances:
    """Frozen contact-event identity windows used by the workbench trajectory generator."""

    time_s: float = 0.050
    heel_distance_m: float = 0.055
    minimum_airborne_s: float = 0.050
    minimum_postcontact_s: float = 0.050


CONTACT_MATCH_TOLERANCES = ContactMatchTolerances()


def _choose_state(previous, candidate):
    if previous is None or (candidate[0], -candidate[1]) > (previous[0], -previous[1]):
        return candidate
    return previous


def _landing_heel_world(planned, actual):
    """Normalize the measured heel to the planned sole orientation around first contact."""
    target_rotation = planned.get("target_foot_rotation_matrix")
    contact_world = actual.get("contact_point_world_m")
    contact_local = actual.get("contact_point_sole_local_m")
    heel_local = actual.get("heel_sole_local_m")
    if (target_rotation is None or contact_world is None or contact_local is None
            or heel_local is None):
        return actual.get("landing_heel_world_m", actual.get("heel_world_m"))
    rotation = [[float(value) for value in row] for row in target_rotation]
    relative = [float(heel_local[i]) - float(contact_local[i]) for i in range(3)]
    return [float(contact_world[i]) + sum(rotation[i][j] * relative[j] for j in range(3))
            for i in range(3)]


def _pair_metrics(planned, actual, tolerances):
    planned_side = str(planned["side"])
    if str(actual["side"]) != planned_side:
        return None
    target_surface = planned.get("target_surface")
    actual_surfaces = set(actual.get("surface_names", ()))
    surface_match = target_surface is None or target_surface in actual_surfaces
    time_error_s = float(actual["time_s"]) - float(planned["touchdown_s"])
    landing_heel = _landing_heel_world(planned, actual)
    target = planned.get("target_heel_world_m")
    if target is None:
        target_xy = planned.get("target_heel_xy_m")
        target = None if target_xy is None else [*target_xy, landing_heel[2]]
    heel_error_m = None if target is None else sum(
        (float(landing_heel[axis]) - float(target[axis])) ** 2 for axis in range(3)
    ) ** 0.5
    time_match = abs(time_error_s) <= tolerances.time_s
    heel_match = heel_error_m is not None and heel_error_m <= tolerances.heel_distance_m
    return {
        "planned_step_index": int(planned["step_index"]),
        "surface_match": bool(surface_match),
        "time_error_s": time_error_s,
        "time_match": bool(time_match),
        "heel_error_m": heel_error_m,
        "landing_heel_world_m": None if landing_heel is None else list(landing_heel),
        "raw_touchdown_heel_error_m": (
            None if target is None or actual.get("heel_world_m") is None else
            sum((float(actual["heel_world_m"][axis]) - float(target[axis])) ** 2
                for axis in range(3)) ** 0.5
        ),
        "heel_match": bool(heel_match),
        "match": bool(surface_match and time_match and heel_match),
        "cost": ((abs(time_error_s) / tolerances.time_s) ** 2
                 + ((heel_error_m / tolerances.heel_distance_m) ** 2 if heel_error_m is not None else 1e6)),
    }


def _describe_rejected_event(event, planned, tolerances):
    same_side = [row for row in planned if row["side"] == event["side"]]
    if not same_side:
        return "no_planned_step_for_side", None
    nearest = min(same_side, key=lambda row: abs(float(row["touchdown_s"]) - float(event["time_s"])))
    metrics = _pair_metrics(nearest, event, tolerances)
    if metrics is None:
        return "no_planned_step_for_side", None
    if not metrics["surface_match"]:
        return "wrong_surface", metrics
    if not metrics["time_match"]:
        return "time_outside_tolerance", metrics
    if not metrics["heel_match"]:
        return "heel_outside_tolerance", metrics
    return "duplicate_or_out_of_order_contact", metrics


def score_contact_events(planned_events, actual_events, *, tolerances=CONTACT_MATCH_TOLERANCES):
    """Return one-to-one event assignments with independent time, heel and surface checks.

    Contact-event identity windows are 50 ms in time (four 80 Hz output intervals), 55 mm in
    heel position (slightly above five times the largest 10.3 mm clear inlier in
    the archived development runs), and 50 ms of pre-contact airborne time.
    For a right-censored contact, require at least 50 ms of observed post-contact
    duration; known liftoff time remains unknown when the event is matched.
    A foot can touch with the heel raised during normal rollover. When the scan
    provides the first-contact pivot and foot-local heel offsets, landing position
    is measured after rotating the foot to the planned sole orientation around
    that pivot. The unnormalized heel position remains available as a diagnostic.
    Target accuracy continues to be reported independently with the trajectory's
    stricter geometry threshold.
    """
    plans = [dict(row) for row in planned_events]
    events = [dict(row) for row in actual_events]
    for index, row in enumerate(plans):
        row.setdefault("step_index", index)
    eligible = []
    for index, event in enumerate(events):
        airborne_s = float(event.get("airborne_duration_s", 0.0))
        duration_s = event.get("postcontact_duration_s")
        censored = bool(event.get("postcontact_right_censored", False))
        if event.get("classification") == "brief_recontact" or airborne_s < tolerances.minimum_airborne_s:
            event["event_status"] = "brief_recontact"
            event["classification"] = "brief_recontact"
        elif duration_s is None or float(duration_s) < tolerances.minimum_postcontact_s:
            event["event_status"] = "postcontact_too_short_or_censored"
            event["classification"] = "short_postcontact_contact" if not censored else "terminal_contact_censored"
        else:
            duration_s = None if duration_s is None else float(duration_s)
            event["event_status"] = (
                "observed_censored_contact_candidate" if censored
                else "short_postcontact_contact_candidate"
                if duration_s is not None and duration_s < tolerances.minimum_postcontact_s
                else "stable_contact_candidate"
            )
            eligible.append(index)

    matched_event_indices = set()
    assignments = []
    for side in ("left", "right"):
        side_events = [index for index in eligible if events[index]["side"] == side]
        side_plans = [index for index, row in enumerate(plans) if row["side"] == side]
        states = {(0, 0): (0, 0.0, [])}
        for event_count in range(len(side_events) + 1):
            for step_count in range(len(side_plans) + 1):
                current = states.get((event_count, step_count))
                if current is None:
                    continue
                matched, cost, pairs = current
                if event_count < len(side_events):
                    key = (event_count + 1, step_count)
                    states[key] = _choose_state(states.get(key), (matched, cost, pairs))
                if step_count < len(side_plans):
                    key = (event_count, step_count + 1)
                    states[key] = _choose_state(states.get(key), (matched, cost, pairs))
                if event_count < len(side_events) and step_count < len(side_plans):
                    event_index = side_events[event_count]
                    planned_index = side_plans[step_count]
                    metrics = _pair_metrics(plans[planned_index], events[event_index], tolerances)
                    if metrics["match"]:
                        key = (event_count + 1, step_count + 1)
                        value = (matched + 1, cost + metrics["cost"],
                                 pairs + [(event_index, planned_index, metrics)])
                        states[key] = _choose_state(states.get(key), value)
        for event_index, planned_index, metrics in states[(len(side_events), len(side_plans))][2]:
            event = events[event_index]
            event.update(
                classification="matched_stable_touchdown",
                event_status=("matched_touchdown_postcontact_right_censored"
                              if event.get("postcontact_right_censored")
                              else "matched_touchdown_short_postcontact"
                              if event.get("postcontact_duration_s") is not None
                              and float(event["postcontact_duration_s"]) < tolerances.minimum_postcontact_s
                              else "matched_touchdown_observed_liftoff"),
                planned_step_index=int(plans[planned_index]["step_index"]),
                planned_touchdown_s=float(plans[planned_index]["touchdown_s"]),
                touchdown_time_error_s=metrics["time_error_s"],
                target_heel_world_m=plans[planned_index].get("target_heel_world_m"),
                heel_target_error_m=metrics["heel_error_m"],
                landing_heel_world_m=metrics["landing_heel_world_m"],
                touchdown_raw_heel_error_m=metrics["raw_touchdown_heel_error_m"],
                landing_position_reference=(
                    "first-contact pivot rotated to planned sole orientation"
                    if event.get("contact_point_world_m") is not None else "touchdown heel position"
                ),
                target_surface=plans[planned_index].get("target_surface"),
            )
            matched_event_indices.add(event_index)
            assignments.append({"planned_step_index": int(plans[planned_index]["step_index"]),
                                "event_index": event_index, **metrics})

    for event_index in eligible:
        if event_index in matched_event_indices:
            continue
        event = events[event_index]
        reason, nearest = _describe_rejected_event(event, plans, tolerances)
        event["event_status"] = reason
        event["classification"] = "unmatched_stable_contact"
        event["rejection_reason"] = reason
        if nearest is not None:
            event.update(
                nearest_planned_step_index=nearest["planned_step_index"],
                nearest_touchdown_time_error_s=nearest["time_error_s"],
                nearest_heel_target_error_m=nearest["heel_error_m"],
                nearest_surface_match=nearest["surface_match"],
            )

    matched_plan_indices = {row["planned_step_index"] for row in assignments}
    missing = [int(row["step_index"]) for row in plans if int(row["step_index"]) not in matched_plan_indices]
    unmatched_stable = [index for index in eligible if index not in matched_event_indices]
    brief = sum(event["classification"] == "brief_recontact" for event in events)
    short_postcontact = sum(
        not bool(event.get("postcontact_right_censored", False))
        and event.get("postcontact_duration_s") is not None
        and float(event["postcontact_duration_s"]) < tolerances.minimum_postcontact_s
        for event in events
    )
    censored = sum(bool(event.get("postcontact_right_censored", False)) for event in events)
    censored_short = sum(
        bool(event.get("postcontact_right_censored", False))
        and (event.get("postcontact_duration_s") is None
             or float(event["postcontact_duration_s"]) < tolerances.minimum_postcontact_s)
        for event in events
    )
    matched_censored = sum(
        bool(events[index].get("postcontact_right_censored", False))
        for index in matched_event_indices
    )
    return {
        "tolerances": {
            "touchdown_time_s": float(tolerances.time_s),
            "heel_distance_m": float(tolerances.heel_distance_m),
            "minimum_precontact_airborne_s": float(tolerances.minimum_airborne_s),
            "minimum_postcontact_duration_s": float(tolerances.minimum_postcontact_s),
        },
        "planned_steps": len(plans),
        "matched_steps": len(assignments),
        "missing_planned_step_indices": missing,
        "unmatched_stable_contact_event_indices": unmatched_stable,
        "brief_recontact_count": brief,
        "short_postcontact_contact_count": short_postcontact,
        "terminal_contact_censored_count": censored,
        "terminal_contact_censored_under_50ms_count": censored_short,
        "matched_terminal_contact_censored_count": matched_censored,
        "schedule_pass": bool(len(assignments) == len(plans) and not unmatched_stable),
        "assignments": sorted(assignments, key=lambda row: row["planned_step_index"]),
        "actual_events": events,
    }
