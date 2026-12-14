import unittest
import joblib
import numpy as np
import pandas as pd
from diagnosis import SOURCE, OUT, FEATURES, TARGETS, validate, infer

class DiagnosisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=joblib.load(OUT/'models.joblib')
        cls.data=pd.read_csv(SOURCE)
    def test_replay_has_only_features(self):
        replay=pd.read_csv(OUT/'unlabelled_replay.csv')
        self.assertEqual(list(replay),FEATURES)
        self.assertEqual(len(replay),3993)
        np.testing.assert_allclose(replay.to_numpy(), self.data.loc[self.data.Pump_ID.eq(5), FEATURES].to_numpy())
    def test_labels_cannot_change_predictions(self):
        rows=self.data.head(20).copy()
        original=infer(self.model,rows)
        rows[TARGETS]=1-rows[TARGETS]
        rows['Fault_Type']='fake'
        pd.testing.assert_frame_equal(original,infer(self.model,rows))
    def test_validation(self):
        with self.assertRaises(ValueError): validate(pd.DataFrame())
        bad=self.data.head(1).copy(); bad.loc[0,'Temperature']=np.inf
        with self.assertRaises(ValueError): validate(bad)
    def test_probability_and_alerts(self):
        result=infer(self.model,self.data.head(100))
        p=result.filter(like='_probability').to_numpy()
        self.assertTrue(((p>=0)&(p<=1)).all())
        self.assertTrue((result.inspection_alert == (result.anomaly | result.known_fault_detected | result.outside_training_range)).all())
    def test_outside_range(self):
        row=self.data.head(1).copy(); row['Temperature']=1e9
        self.assertTrue(infer(self.model,row).outside_training_range.iloc[0])

if __name__=='__main__': unittest.main()
