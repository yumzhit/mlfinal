import os
import unittest
import numpy as np
import pandas as pd
from corpus import index_table, reconstruct, ROOT
from evaluate import rank_answers, subset_hits, summary, evaluate, review_table

class Tests(unittest.TestCase):
    def test_alignment(self):
        a=index_table()
        self.assertEqual(len(a),300)
        self.assertEqual(int(a.review.sum()),52)
        self.assertEqual(int((a[["ko_n","ru_n","en_n"]]==1).all(axis=1).sum()),249)
        for lang in ["ko","en","ru"]:
            self.assertTrue(a[lang+"_sha256"].is_unique)

    def test_review(self):
        a=index_table()
        r=review_table(a)
        self.assertEqual(r.decision.value_counts().to_dict(),{"context":16,"detail":34,"uncertain":2})
        self.assertTrue(r.notes.is_unique)
        self.assertEqual(set(r[r.decision=="uncertain"].id),{"V1-051","V2-019"})
        self.assertEqual(len(pd.read_csv(ROOT/"data/decisions.csv")),411)

    def test_metrics(self):
        m=np.array([[.4,.6,.1],[.8,.5,.2],[0,.2,1.]])
        ranks,best=rank_answers(m)
        self.assertEqual(ranks.tolist(),[2,2,1])
        self.assertEqual(best.tolist(),[1,0,2])
        self.assertEqual(list(subset_hits(m,np.array([[0,2],[0,1]]))),[2,0])
        vals=summary([1,5,10,11])
        self.assertEqual((vals["P1"],vals["R5"],vals["R10"]),(.25,.5,.75))
        self.assertAlmostEqual(vals["MRR"],(1+.2+.1+1/11)/4)
        with self.assertRaises(ValueError): rank_answers(np.zeros((2,3)))

    def test_ties(self):
        rank,best=rank_answers(np.ones((15,15)))
        self.assertEqual(sorted(rank),list(range(1,16)))
        self.assertEqual(len(set(best)),1)
        self.assertEqual((best==np.arange(15)).sum(),1)

    def test_release(self):
        out=evaluate(ROOT/"scores")
        for name,df in out.items():
            ref=pd.read_csv(ROOT/"results"/(name+".csv"),keep_default_na=False)
            pd.testing.assert_frame_equal(df.reset_index(drop=True),ref,check_dtype=False,
                                          check_exact=False,atol=1e-8,rtol=1e-8)
        x=out["novel_ranks"]
        self.assertTrue(((x["rank"]==1)==(x.query_id==x.predicted_id)).all())
        self.assertTrue((out["groups"].candidates==300).all())
        s=out["sensitivity"]
        self.assertEqual(len(s),18)
        self.assertTrue(((s.candidates==298)&(s.n==298)).all())
        # Check with a separate sort after deleting two rows and columns.
        with np.load(ROOT/"scores/novel_LaBSE.npz") as archive:
            mask=~index_table().id.isin(["V1-051","V2-019"]).to_numpy()
            m=archive["novel_ko_en"][mask][:,mask]
        gold=np.arange(298)
        hits=int((np.argsort(-m,axis=1)[:,0]==gold).sum())
        self.assertEqual(s[(s.model=="LaBSE")&(s.direction=="ko→en")].hits.item(),hits)

    @unittest.skipUnless(os.getenv("VEG_RAW"),"Сырые тексты доступны только в локальном комплекте")
    def test_text(self):
        self.assertEqual(len(reconstruct(os.environ["VEG_RAW"])),300)

if __name__=="__main__":
    unittest.main()
