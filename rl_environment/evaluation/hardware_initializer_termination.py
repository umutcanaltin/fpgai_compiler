"""Explicit source-only initializer termination; never a native transition."""
from ..clock_actions import normalize_clock_period_ns


def stop_state(env,observation,action):
    """Stop with the conditional clock head; keeping the current clock is legal.

    Action zero remains clock-only in the ordinary native Gym. Only the
    initializer interprets it as finalizing a complete source architecture.
    """
    if int(action[0])!=0 or not observation["action_mask"][0]:
        raise ValueError("Initializer stop action must be source-mask legal")
    if env.calls or env.history or env.last_audit is not None or env.visited:
        raise ValueError("Initializer stop requires zero native feedback")
    period=normalize_clock_period_ns(action[1],decimals=2)
    if period!=float(action[1]):raise ValueError("Noncanonical initializer stop clock")
    low,high=map(float,observation["clock_bounds_ns"])
    if not low<=period<=high:raise ValueError("Initializer stop clock outside action bounds")
    if period==env.current.clock_ns:
        return env.current
    return env.preview_action((0,period))


def termination_summary(trace,depth,*,require_complete):
    if type(depth) is not int or depth<1 or type(require_complete) is not bool:
        raise ValueError("Invalid source horizon")
    accepted=[(i,r) for i,r in enumerate(trace) if r.get("accepted",True)]
    stops=[i for i,r in accepted if r.get("source_termination",False)]
    if len(stops)>1 or (stops and stops[0]!=len(trace)-1):
        raise ValueError("Initializer stop must be the final accepted draw")
    edits=len(accepted)-len(stops)
    if edits>depth or (stops and edits>=depth):
        raise ValueError("Initializer exceeded registered architecture horizon")
    if any((r["action_index"]==0)!=bool(r.get("source_termination",False)) for _,r in accepted):
        raise ValueError("Inconsistent accepted source action/termination")
    reason="policy_stop" if stops else "depth_cap" if edits==depth else "source_menu_exhausted"
    if require_complete and reason=="source_menu_exhausted":
        raise ValueError("Sampled macro did not complete its registered source horizon")
    return {"termination":reason,"accepted_architecture_edits":edits,
            "accepted_stop_actions":len(stops),"recorded_source_draws":len(trace),
            "max_architecture_edits":depth,"native_calls_before_termination":0}
