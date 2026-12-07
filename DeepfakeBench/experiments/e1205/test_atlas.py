"""Small deterministic tests for ranking, grouping, image pairing and interventions."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import atlas


class AtlasTest(unittest.TestCase):
    def test_equal_score_rank_and_flips(self):
        p = np.array([.1, .6, .1, .9])
        y = np.array([0, 0, 1, 1])
        np.testing.assert_allclose(atlas.rank(p,p[y==0]), [.25,.75,.25,1.])
        self.assertEqual(atlas.measures(np.arange(4),p,y)["auc"], .625)
        flips = atlas.observations(np.array([.5,.1,.5,.1]),p,y)
        for k in ("repair_real","repair_fake","harm_real","harm_fake"):
            self.assertEqual(flips[k],1)

    def test_registered_images_and_differences(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for sub, name, value in [("real","001",25),("fake","001",55)]:
                (root/sub).mkdir()
                Image.new("RGB",(16,16),(value,)*3).save(root/sub/(name+".png"))
            ids = np.array(["real","fake"])
            frame_ids = np.array(["real/001.png", "fake/001.png"])
            f = {"video_id":ids,"path":frame_ids, "labels":np.array([0,1]),
                 "cls_prob":np.array([.2,.4]),"global_log_odds":np.array([-1.4,-.405])}
            vi = atlas.measures(ids,f["cls_prob"], f["labels"])
            fi = atlas.measures(frame_ids,f["cls_prob"], f["labels"])
            args = SimpleNamespace(rgb_root=root)
            pair = {"fake/001.png":"real/001.png"}
            data = (f,fi,vi,[np.array([0]),np.array([1])],{"real":0,"fake":1},
                    {"H8-off":np.array([.3,.7])},"ALL","FaceForensics++",{},pair,args,
                    {("ALL","FaceForensics++","fake/001.png"):{"delta_norm":"0.21"}})
            fragment, seen = atlas.card(1,"帧","漏检假","组内中位",data)
            self.assertTrue(seen)
            self.assertEqual(fragment.count("data:image/jpeg"),3)
            self.assertIn("delta_norm 0.21",fragment)
            self.assertIn("修复",fragment)
            self.assertEqual(atlas.media_path(root,"/mnt/data2/effort/data/fake/001.png"),root/"fake/001.png")
            np.testing.assert_allclose(atlas.image_attrs(atlas.image_data(root,"real/001.png")),
                                       [25/255,0.,0.],atol=1e-8)
            with self.assertRaises(ValueError):
                atlas.media_path(root,"../other.png")

    def test_archived_video_labels_and_means(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p=np.array([.11,.31,.8,.4])
            video=np.array(["real","real","fake","fake"])
            labels=np.array([0,0,1,1])
            np.savez(root/"frames.npz",path=["real/0.png","real/1.png","fake/0.png","fake/1.png"],
                     labels=labels, video_id=video, cls_prob=p, global_log_odds=np.log(p/(1-p)))
            np.savez(root/"videos.npz",video_id=["fake","real"],label=[1,0],prob_fake=[.6,.21],frame_count=[2,2])
            np.testing.assert_allclose(atlas.load_dataset(root)[3],[.21,.6])
            np.savez(root/"videos.npz",video_id=["fake","real"],label=[1,0],prob_fake=[.1,.21],frame_count=[2,2])
            with self.assertRaises(AssertionError):
                atlas.load_dataset(root)


if __name__ == "__main__":
    unittest.main()

