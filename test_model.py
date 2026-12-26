import unittest,json
from pathlib import Path
import numpy as np
from inference import predict,predict_proba,preprocess,DEFAULT_MODEL
from train import dedup,corrupt
ROOT=Path(__file__).resolve().parent

class ModelTests(unittest.TestCase):
    def test_preprocess_missing_mask_and_standardization(self):
        means=np.arange(16,dtype=float); scales=np.ones(16)*2
        a=means.copy();a[0]=np.nan;a[1]+=4
        z=preprocess(a,means,scales)
        self.assertEqual(z.shape,(1,32))
        self.assertEqual(z[0,0],0);self.assertEqual(z[0,1],2)
        self.assertEqual(z[0,16],1);self.assertEqual(z[0,17],0)
    def test_invalid_features(self):
        for x in (np.zeros(15),np.zeros((0,16)),np.ones(16)*np.inf):
            with self.assertRaises(ValueError):
                predict_proba(x)
    def test_augmentation_contract(self):
        x=np.arange(160).reshape(10,16).astype(float)
        original=x.copy()
        a=corrupt(x,"missing30",11);b=corrupt(x,"missing30",11)
        np.testing.assert_array_equal(a,b)
        self.assertTrue(np.isnan(a).any());np.testing.assert_array_equal(x,original)
        block=corrupt(x,"shape_block")
        self.assertTrue(np.isnan(block[:,12:]).all())
        np.testing.assert_array_equal(block[:,:12],x[:,:12])
    def test_duplicate_exclusion(self):
        row=np.zeros(16);b=np.ones(16);c=np.full(16,2)
        xx=np.stack([row,row,b,b,c]);yy=np.array(["a","a","b","c","d"])
        x,y,info=dedup(xx,yy)
        self.assertEqual(y.tolist(),["a","d"])
        self.assertEqual(info["duplicate_feature_groups"],2)
        self.assertEqual(info["excluded_conflicting_rows"],2)
    def test_export_safe_probabilities_and_labels(self):
        with np.load(DEFAULT_MODEL,allow_pickle=False) as model:
            x=np.tile(model["mean"],(3,1));x[1,0]=np.nan
            self.assertEqual(len(model["classes"]),7)
            self.assertTrue(all(a.dtype!=object for a in model.values()))
        p=predict_proba(x)
        self.assertEqual(p.shape,(3,7));np.testing.assert_allclose(p.sum(axis=1),1,atol=1e-14)
        self.assertTrue(np.isfinite(p).all())
        self.assertEqual(predict(x).shape,(3,))
    def test_saved_results_parity_and_split(self):
        m=json.loads((ROOT/"metrics.json").read_text())
        self.assertLess(m["max_validation_probability_parity_error"],1e-12)
        self.assertEqual(m["selected_model"],max(m["validation_selection"],key=m["validation_selection"].get))
        self.assertEqual(m["deduplication"]["retained_rows"],sum(m[k] for k in ("train_rows","validation_rows","test_rows")))
        self.assertEqual(np.sum(m["selected_clean_confusion"]),m["test_rows"])
        self.assertEqual(np.sum(m["selected_missing30_pooled_confusion"]),m["test_rows"]*3)

if __name__=="__main__":unittest.main()
