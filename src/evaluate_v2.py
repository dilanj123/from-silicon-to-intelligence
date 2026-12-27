"""Corrective evaluation: real run groups, train/val/test, unseen workload, unknown abstention."""
import json
import numpy as np
from .dataset_v2 import generate_grouped, generate_unknown, split_by_run, frozen_hash
from .generator import CLASSES, features
from .models import Softmax, metrics, rule_baseline, benign_shift_false_fault_rate

def choose_threshold(probabilities, labels):
    """Pick abstention threshold on validation only: best accuracy among accepted, coverage>=0.8."""
    best=(0.0,-1)
    confidence=probabilities.max(axis=1); correct=probabilities.argmax(axis=1)==labels
    for threshold in np.linspace(0.3,0.95,27):
        accepted=confidence>=threshold
        if accepted.mean()>=0.8 and accepted.any():
            score=correct[accepted].mean()
            if score>best[1]: best=(float(threshold),float(score))
    return round(best[0],4)

def run():
    traces,labels,runs,workloads=generate_grouped(); rows=features(traces)
    train,val,test=split_by_run(labels,runs)
    model=Softmax().fit(rows[train],labels[train])
    threshold=choose_threshold(model.predict_proba(rows[val]),labels[val])
    def scored(idxs):
        pred=model.predict(rows[idxs]); prob=model.predict_proba(rows[idxs])
        return {"n":int(len(idxs)),"rules":metrics(labels[idxs],rule_baseline(traces[idxs])),
                "softmax":metrics(labels[idxs],pred),
                "benign_shift_false_fault_rate":benign_shift_false_fault_rate(labels[idxs],pred),
                "abstention":{"threshold_from_validation":threshold,"coverage":round(float((prob.max(axis=1)>=threshold).mean()),4),
                              "accepted_accuracy":round(float((pred[prob.max(axis=1)>=threshold]==labels[idxs][prob.max(axis=1)>=threshold]).mean()),4) if (prob.max(axis=1)>=threshold).any() else None}}
    # unseen workload: train workloads 0,1 (run-split inside), test workload 2 entirely
    seen=np.where(workloads<2)[0]; unseen=np.where(workloads==2)[0]
    # split seen by run for training only (val not needed, threshold reused from above is disclosed)
    model2=Softmax().fit(rows[seen],labels[seen]); pred2=model2.predict(rows[unseen])
    unknown_traces,_=generate_unknown(); unknown_prob=model.predict_proba(features(unknown_traces))
    return {"version":"v2-corrective","seed":20261228,"n":int(len(labels)),"classes":CLASSES,
      "design":"9 classes x 3 workloads x 10 runs x 4 traces; traces in a run share an offset",
      "split":{"train":int(len(train)),"validation":int(len(val)),"test_frozen":int(len(test)),
               "test_sha256":frozen_hash(traces[test],labels[test]),"boundary":"whole runs; unseen-workload separate"},
      "unseen_seed_test":scored(test),
      "unseen_workload_test":{"n":int(len(unseen)),"softmax":metrics(labels[unseen],pred2),
                              "rules":metrics(labels[unseen],rule_baseline(traces[unseen]))},
      "unknown_combined_faults":{"n":int(len(unknown_traces)),
        "abstained_fraction_at_validation_threshold":round(float((unknown_prob.max(axis=1)<threshold).mean()),4),
        "mean_confidence":round(float(unknown_prob.max(axis=1).mean()),4)},
      "historical_note":"Historical metrics.json used unique group per trace; that split was effectively stratified random. Preserved unchanged; v2 supersedes method.",
      "limits":["synthetic generator-defined classes","unknowns are combined synthetic faults, not real unknown faults"]}
if __name__=="__main__": print(json.dumps(run(),indent=2))
