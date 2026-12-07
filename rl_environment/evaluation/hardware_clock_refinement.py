"""Budget-preserving clock refinement, conditional on fixed architecture requests.

The native HLS schedule may change at a new requested clock. A short period
is not automatically fast or feasible; rank actual qualified cycle*period
results, never infer missing latency or monotonic feasibility.
"""
from math import isfinite
from ..clock_actions import normalize_clock_period_ns,CLOCK_MIN_NS,CLOCK_MAX_NS

REFINE_STEPS=(1,4,7)
# Rule extends to every third subsequent trial, independent of total budget.
def is_clock_slot(step):
    if type(step) is not int or step<0:raise ValueError("Invalid native trial index")
    return step>=1 and (step-1)%3==0


def clock_candidates(center,observations,*,prefer_slower,low=CLOCK_MIN_NS,high=CLOCK_MAX_NS):
    """Probe an unvisited neighborhood using only already evaluated periods."""
    if type(prefer_slower) is not bool:raise ValueError("Explicit timing-pressure direction required")
    if not all(type(v) in (int,float) and isfinite(v) for v in (low,center,high)) or not CLOCK_MIN_NS<=low<=center<=high<=CLOCK_MAX_NS:
        raise ValueError("Invalid clock-refinement bounds")
    if any(type(v) not in (int,float) or not isfinite(v) or not low<=v<=high or normalize_clock_period_ns(v,decimals=2)!=v for v in observations):
        raise ValueError("Invalid prior original period")
    seen=set(observations)
    if len(seen)!=len(observations) or center not in seen:
        raise ValueError("Expected distinct original periods including the incumbent")
    if normalize_clock_period_ns(center,decimals=2)!=center:raise ValueError("Noncanonical incumbent clock")
    direction=1 if prefer_slower else -1
    radius=max(.01,center*.15/(2**min(6,len(seen)-1)))
    out=[]
    def add(value):
        p=normalize_clock_period_ns(min(high,max(low,value)),decimals=2)
        if p not in seen and p not in out:out.append(p)
    for sign in (direction,-direction):
        neighbors=[v for v in seen if (v-center)*sign>0]
        if neighbors:
            closest=min(neighbors,key=lambda v:abs(v-center))
            add((center+closest)/2)
        add(center+sign*radius)
        add(center+sign*radius/2)
        add(center+sign*.01)
    # Explore beyond the local neighborhood if its canonical points are exhausted.
    for scale in (.05,.1,.2,.4):
        for sign in (direction,-direction):add(center*(1+sign*scale))
    return out
