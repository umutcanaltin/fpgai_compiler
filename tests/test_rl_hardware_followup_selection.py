"""Pure prospective selection; fixture latencies are not vendor evidence."""
from types import SimpleNamespace
import pytest
from rl_environment.evaluation.hardware_followup_selection import followup_contract,select_trial


def test_preselected_task_cells_and_no_application_leakage():
    tasks=[SimpleNamespace(id=n,split="test") for n in ("z","a","b","application")]
    families={"a":"dense","z":"dense","b":"conv","application":"conv"}
    strata={n:"seen" for n in families}
    plan=followup_contract(tasks,seeds=[222,111],families=families,strata=strata,
                           application_tasks={"application":"mlp"},profile="full")
    assert plan["physical_task_ids"]==["b","a"]
    assert plan["physical_seed"]==111
    assert plan["physical_max_vivado_calls"]==6
    assert "application" in plan["reference_task_ids"]


def test_selection_ties_and_no_replacement():
    rows=[{"qualified":True,"qualified_latency_ns":10,"step":1},
          {"qualified":False,"qualified_latency_ns":None,"step":0},
          {"qualified":True,"qualified_latency_ns":10,"step":2}]
    assert select_trial(rows)==rows[0]
    assert select_trial([rows[1]]) is None
    with pytest.raises(ValueError):select_trial([])
    with pytest.raises(ValueError):select_trial([{"qualified":False,"qualified_latency_ns":1,"step":0}])

def test_frequency_relative_sweep_budget_and_bounds():
    from rl_environment.evaluation.hardware_followup_selection import routed_periods
    tasks=[SimpleNamespace(id="a",split="test")]
    plan=followup_contract(tasks,seeds=[1],families={"a":"dense"},strata={"a":"seen"},
                           application_tasks={},profile="full",reward_mode="dense_frequency")
    assert plan["physical_max_vivado_calls"]==15
    assert plan["physical_period_factors"]==[.8,.9,1.,1.1,1.25]
    assert routed_periods(10.)==[8.,9.,10.,11.,12.5]
    assert routed_periods(2.)==[2.,2.2,2.5]
    assert routed_periods(32.)==[25.6,28.8,32.]
    with pytest.raises(ValueError):routed_periods(5.001)


def test_routed_sweep_nonmonotonic_missing_and_tamper():
    from rl_environment.evaluation.hardware_followup_selection import summarize_routed_clock_sweep
    rows=[dict(id=str(p),task_id="a",method="ppo",prepared=True,clock_ns=p,
               original_hls_requested_clock_ns=10.) for p in (8.,9.,10.,11.)]
    def observation(p,passed,status):
        return dict(id=str(p),strict_clean_DRC_E4=passed,status=status,requested_clock_ns=p,
                    validated_routed_requested_frequency_mhz=1000./p if passed else None)
    obs=[observation(8.,False,"ROUTED_OBSERVATION_NOT_STRICT_E4"),
         observation(9.,True,"STRICT_CLEAN_DRC_OOC_E4"),
         observation(10.,False,"ROUTED_OBSERVATION_NOT_STRICT_E4"),
         observation(11.,False,"PREPARED_NOT_RUN")]
    result=summarize_routed_clock_sweep(rows,obs)[0]
    assert result["fastest_observed_strict_period_ns"]==9.
    assert result["fastest_observed_strict_frequency_mhz"]==pytest.approx(1000./9.)
    assert not result["all_registered_candidates_audited"]
    assert not result["routed_global_maximum_proven"]
    assert summarize_routed_clock_sweep(rows,[{**o,"strict_clean_DRC_E4":False,
        "status":"ROUTED_OBSERVATION_NOT_STRICT_E4"} for o in obs])[0]["fastest_observed_strict_frequency_mhz"] is None
    with pytest.raises(ValueError):summarize_routed_clock_sweep(rows,obs[:-1])
    with pytest.raises(ValueError):summarize_routed_clock_sweep(rows,[obs[0],{**obs[1],"requested_clock_ns":8.},*obs[2:]])


def test_routed_sweep_missing_hls_selection_retained():
    from rl_environment.evaluation.hardware_followup_selection import summarize_routed_clock_sweep
    rows=[dict(id="missing",task_id="a",method="random",prepared=False)]
    observations=[dict(id="missing",status="NO_QUALIFIED_HLS_CASE_NO_REPLACEMENT",strict_clean_DRC_E4=False)]
    result=summarize_routed_clock_sweep(rows,observations)[0]
    assert result["registered_periods_ns"]==[]
    assert result["fastest_observed_case_id"] is None
    assert not result["all_registered_candidates_audited"]
