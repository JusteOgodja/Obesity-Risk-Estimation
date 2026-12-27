from pathlib import Path
import unittest
import json
import numpy as np
from sklearn.base import clone
from obesity_lab.benchmark import LABELS, LIFESTYLE, SOURCE_SHA, TRACKS, TARGET, load_data, make_model, split_data

ROOT = Path(__file__).resolve().parents[1]

class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df, cls.provenance = load_data(ROOT / "data/obesity.csv")
        cls.train, cls.test, cls.groups = split_data(cls.df)
        cls.report = json.loads((ROOT / "web/results.json").read_text())

    def test_source_provenance(self):
        self.assertEqual(self.provenance["sha256"], SOURCE_SHA)
        self.assertEqual(self.provenance["raw_rows"], 2111)
        self.assertEqual(self.provenance["removed_exact_duplicates"], 24)

    def test_dedup_and_no_group_overlap(self):
        self.assertFalse(set(self.groups[self.train]) & set(self.groups[self.test]))
        self.assertFalse(set(self.train) & set(self.test))
        self.assertEqual(len(self.train)+len(self.test), len(self.df))
        for ids in (self.train,self.test):
            self.assertEqual(set(self.df.iloc[ids][TARGET]),set(LABELS))

    def test_deterministic_split(self):
        a,b,_=split_data(self.df)
        np.testing.assert_array_equal(a,self.train)
        np.testing.assert_array_equal(b,self.test)

    def test_feature_scope(self):
        self.assertNotIn("Height", LIFESTYLE)
        self.assertNotIn("Weight", LIFESTYLE)
        self.assertNotIn("BMI", LIFESTYLE)
        self.assertTrue(all(TARGET not in cols for cols in TRACKS.values()))

    def test_preprocessing_handles_unseen_category(self):
        x=self.df[LIFESTYLE].iloc[self.train].copy()
        y=self.df[TARGET].iloc[self.train]
        model=clone(make_model(LIFESTYLE,"logistic")).fit(x,y)
        row=x.iloc[:1].copy()
        row.loc[:,"MTRANS"]="Unknown"
        probabilities=model.predict_proba(row)
        self.assertEqual(probabilities.shape,(1,7))
        np.testing.assert_allclose(probabilities.sum(),1)

    def test_report_consistency(self):
        r=self.report
        self.assertEqual(r["dataset"],self.provenance)
        self.assertEqual(r["split"]["test"],len(self.test))
        for track,v in r["tracks"].items():
            self.assertEqual(v["features"],TRACKS[track])
            self.assertEqual(v["selected"],max(v["models"],key=lambda m:m["cv_macro_f1"])["model"])
            for m in v["models"]:
                matrix=np.asarray(m["confusion"])
                self.assertEqual(matrix.shape,(7,7))
                np.testing.assert_array_equal(matrix.sum(axis=1),r["split"]["test_distribution"])
                self.assertAlmostEqual(matrix.trace()/matrix.sum(),m["accuracy"])
                self.assertGreaterEqual(m["macro_f1"],0)
                self.assertLessEqual(m["macro_f1"],1)

if __name__ == "__main__":
    unittest.main()
