"""Prospective balanced source-family transfer, not ordinary graph holdout."""
from itertools import product
import numpy as np


def family_transfer_contract(tasks,*,families,seeds,warm,profile):
    split=warm["split"]
    base=[t for t in tasks if t.trained_mnist_directory is None]
    train={name:sorted(t.id for t in base if t.split=="train" and families[t.id]==name)
           for name in sorted({families[t.id] for t in base if t.split=="train"})}
    test={name:sorted(t.id for t in base if t.split==split and families[t.id]==name)
          for name in sorted({families[t.id] for t in base if t.split==split})}
    enabled=bool(warm["enabled"] and len(train)>=2 and set(train)==set(test))
    if not enabled:
        return {"enabled":False,"split":split,"training_jobs":[],"evaluation_jobs":[],"max_native_calls":0,
                "reason":"Requires learned-clock latency and at least two matching source/heldout base families"}
    names=sorted(train);n=min(map(len,train.values()));calls=warm["calls_per_task"]
    if any(not name.replace("_","").isalnum() for name in names) or n<1 or calls<1:
        raise ValueError("Invalid source family registration")
    # Deterministic matched counts, not selected from performance.
    selected={name:ids[:n] for name,ids in train.items()}
    jobs=[];evaluations=[]
    for seed,source in product(seeds,names):
        rng=np.random.default_rng(seed)
        ids=selected[source]
        schedule=[ids[int(i)] for _ in range(calls) for i in rng.permutation(n)]
        ident=f"s{seed}_family_{source}"
        job={"id":ident+"_train","seed":seed,"representation_variant":"full",
             "source_family":source,"training_task_ids":ids,"schedule":schedule,"native_calls":len(schedule)}
        jobs.append(job)
        heldout=[i for name in names for i in test[name]]
        evaluations.append({"id":ident+"_evaluate","seed":seed,"arm":"macro_trained_init_search",
                            "source_family":source,"training_job_id":job["id"],"training_task_ids":ids,
                            "task_ids":heldout,"calls_per_task":calls,"native_calls":len(heldout)*calls})
    return {"enabled":True,"split":split,"families":names,"selected_training_ids_by_family":selected,
            "heldout_ids_by_family":test,"graphs_per_source_family":n,
            "training_jobs":jobs,"evaluation_jobs":evaluations,
            "training_native_calls":sum(j["native_calls"] for j in jobs),
            "evaluation_native_calls":sum(j["native_calls"] for j in evaluations),
            "max_native_calls":sum(j["native_calls"] for j in jobs+evaluations),
            "same_source_graph_count_seed_budget":True,"training_from_scratch":True,
            "full_requires_separate_family_smoke":profile=="full",
            "applications_excluded":True,"primary_hybrid_cohort_unchanged":True,
            "same_family_reference":"target_family_trained_policy_same_budget",
            "cold_reference":"reuse_audited_warm_coordinate_prefix",
            "same_refinement_for_all_policies":True,"no_heldout_weight_updates":True,
            "operator_family_taxonomy_not_proof_of_unseen_individual_operators":True}


def verify_family_job(reg,job,families,*,training):
    jobs=reg["training_jobs"] if training else reg["evaluation_jobs"]
    if sum(j==job for j in jobs)!=1:raise ValueError("Unregistered family-transfer job")
    source=job["source_family"];ids=reg["selected_training_ids_by_family"][source]
    if job["training_task_ids"]!=ids or any(families[i]!=source for i in ids):
        raise ValueError("Source family training provenance differs")
    if training:
        if set(job["schedule"])!=set(ids) or job["native_calls"]!=len(job["schedule"]):
            raise ValueError("Family training schedule differs")
    else:
        if set(job["task_ids"])!={i for cohort in reg["heldout_ids_by_family"].values() for i in cohort}:
            raise ValueError("Family evaluation cohort differs")
        if job["native_calls"]!=len(job["task_ids"])*job["calls_per_task"]:
            raise ValueError("Family evaluation budget differs")
