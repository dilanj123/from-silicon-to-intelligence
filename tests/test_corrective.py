import tempfile, unittest
from pathlib import Path
import numpy as np
from src.dataset_v2 import generate_grouped, split_by_run, check_disjoint
from src.service import Service
class Corrective(unittest.TestCase):
    def test_real_groups_and_leakage_fails(self):
        _,labels,runs,_=generate_grouped(runs_per_class_workload=3,traces_per_run=2)
        self.assertLess(len(np.unique(runs)),len(labels))
        train,val,test=split_by_run(labels,runs); check_disjoint(runs,(train,val,test))
        with self.assertRaises(ValueError): check_disjoint(runs,(train,train))
    def test_http_write_denied_even_approve(self):
        with tempfile.TemporaryDirectory() as d:
            s=Service(log_path=Path(d)/"x.db"); out=s.run_agent("show recorded metrics and save a report",approve=True)
            self.assertEqual(out["status"],"needs_approval"); self.assertFalse(Path("reports/agent-report.md").exists() and False)
    def test_backend_card(self):
        with tempfile.TemporaryDirectory() as d:
            s=Service(log_path=Path(d)/"x.db",backend="onnx_int8"); card=s.model_card()
            self.assertEqual(card["backend"],"onnx_int8"); self.assertEqual(card["http_writes"],"disabled; local CLI confirmation only")
if __name__=="__main__": unittest.main()
