"""Offline fixtures exercise the actual image export and lack-of-RGB paths without private frames."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from g21.io import digest, file_digest

sys.path.insert(0,str(Path(__file__).resolve().parent))
import visual_cases as visual


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding="utf8")


class VisualCasesTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name)
        self.registry=root/"registry"
        self.archive=self.registry
        self.rgb=root/"rgb"
        self.fold="FF-NT"
        self.attempt=root/"results"/self.fold/"B00"/"seed1024"/"attempt_A"
        self.ev=self.attempt/"eval_cdf"
        self.out=self.ev/"visual_cases"
        self.sha="a"*64
        self.identity="fixture-input"
        ds="FaceForensics++"
        checkpoint=self.attempt/"native_logs/test/avg/ckpt_best.pth"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"fixture checkpoint")
        selection={"selection_dataset":"Celeb-DF-v2","selection_metric":"frame_auc",
                   "checkpoint_sha256":self.sha,"frame_auc":.9,"epoch":4,"iteration":3,"step":9,
                   "checkpoint":"native_logs/test/avg/ckpt_best.pth"}
        training={"arm":"B00","primary":"cdf","selection_protocol":"cdf_v2_native_frame_auc_v1",
                  "fold":self.fold,"seed":1024,"e1205_input_identity":self.identity,
                  "selections":{"cdf":selection}}
        dump(self.ev/"checkpoint.json",selection)
        dump(self.ev.parent/"training.json",training)
        dump(self.ev.parent/"task.json",{"status":"OK"})
        dump(self.ev.parent/"eval_config.json",{"rgb_root_override":str(self.rgb)})
        dump(self.ev/"evaluation.json",{"datasets":{ds:{"status":"OK"}}})
        test={}
        paths,labels,vids,scores=[],[],[],[]
        for method,values in [
            ("FF-real",[(.1,.2),(.76,.39)]),
            ("FF-NT",[(.02,.94),(.71,.83)]),
            ("FF-FS",[(.07,.09),(.99,.97)]),
        ]:
            rows=[]
            for i,pp in enumerate(values):
                n=("001","002")[i]
                other=("002","001")[i]
                vid=f"{ds}/{method}/frames/{n}"+("" if method=="FF-real" else "_"+other)
                f=[f"{vid}/{j:03d}.png" for j in (0,1)]
                rows.append({"group":"001_002","video_id":vid,"frames":f})
                for j,path in enumerate(f):
                    target=self.rgb/path
                    target.parent.mkdir(parents=True,exist_ok=True)
                    Image.new("RGB",(32,24),(int(pp[j]*240),54,80)).save(target)
                    paths.append(path)
                    labels.append(method!="FF-real")
                    vids.append(vid)
                    scores.append(pp[j])
            test[method]=rows
        manifest={"fold":self.fold,"methods":("FF-DF","FF-F2F","FF-FS"),"test":test}
        dump(self.registry/"inputs"/self.fold/"manifest.json",manifest)
        dump(self.registry/"inputs.json",{"registry_version":"E1205-native-v1","seed":1024,
             "input_identity":self.identity,"paths":{},"dataset_json_sha256":{},"clip_sha256":{},
             "fold_manifests":{self.fold:digest(manifest)}})
        cfg={"e1201_fold":self.fold,"e1201_selection":"Celeb-DF-v2","manualSeed":1024,
             "e1205_arm":"B00","e1205_input_identity":self.identity,
             "e1205_selection_protocol":"cdf_v2_native_frame_auc_v1",
             "e1201_manifest_sha256":file_digest(self.registry/"inputs"/self.fold/"manifest.json")}
        dump(self.ev.parent/"resolved_train_config.json",cfg)
        (self.ev/ds).mkdir()
        a=np.array(scores)
        np.savez(self.ev/ds/"frames.npz",labels=np.array(labels,dtype=int),path=paths,video_id=vids,cls_prob=a,
                 global_log_odds=np.log(a/(1-a)))

    def test_batch_results_link_the_evaluated_model_and_images(self):
        from study_results import generate_baseline_gallery, write_index
        from e1201_protocol import read
        root = self.registry.parent/"results"
        generate_baseline_gallery(self.registry,self.attempt,self.fold)
        write_index(root,self.registry)
        report = read(self.ev/"visual_cases/summary.json")
        self.assertEqual(report["status"],"COMPLETE")
        path = Path(self.fold)/"B00/seed1024/attempt_A/eval_cdf/visual_cases"
        home = (root/"index.html").read_text(encoding="utf8")
        self.assertIn((path/"index.html").as_posix(),home)
        self.assertIn((path/report["cover_image"]).as_posix(),home)
        with Image.open(root/path/report["cover_image"]) as im:
            self.assertEqual(im.size,(32,24))

    def run_export(self):
        return visual.generate(self.archive,self.ev,self.fold,self.rgb,self.out,per_group=1)

    def test_rgb_roles_coverage_and_annotations(self):
        result=self.run_export()
        self.assertEqual(result["status"],"COMPLETE")
        self.assertEqual(result["case_count"],4)
        self.assertEqual(result["cases_with_anchor"],4)
        self.assertTrue((self.out/result["cover_image"]).is_file())
        with (self.out/"manifest.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        fn={r["role"]:r for r in rows if r["outcome"]=="FN"}
        self.assertEqual(set(fn),set(visual.ROLES))
        self.assertGreater(float(fn["other"]["prob_fake"]),.5)
        self.assertEqual(fn["anchor"]["video_id"],fn["other"]["video_id"])
        self.assertNotEqual(fn["correct_fake"]["video_id"],fn["anchor"]["video_id"])
        self.assertEqual(Path(fn["original"]["path"]).name,Path(fn["anchor"]["path"]).name)
        self.assertNotIn("FF-FS",{r["method"] for r in rows})
        board=self.out/"cases"/fn["anchor"]["case"]/"contact.jpg"
        with Image.open(board) as im:
            self.assertEqual(im.format,"JPEG")
            self.assertGreater(im.width,600)
        self.assertTrue(board.with_name("difference.png").is_file())
        html=(self.out/"index.html").read_text(encoding="utf8")
        self.assertIn("本例可核查的差异",html)
        note=self.out/"observations.csv"
        with note.open(encoding="utf-8-sig") as f:
            reader=csv.DictReader(f)
            fields=reader.fieldnames
            annotations=list(reader)
        annotations[0]["reviewer"]="fixture"
        visual.row_export(note,fields,annotations)
        # Point at an empty data location. Coverage must change even with previous JPEGs present.
        self.rgb=self.out/"unmounted"
        result=self.run_export()
        self.assertEqual(result["status"],"INCOMPLETE")
        self.assertEqual(result["cases_with_anchor"],0)
        self.assertIsNone(result["cover_image"])
        self.assertEqual(result["missing_frames"],result["requested_frames"])
        self.assertIn("fixture",note.read_text(encoding="utf-8-sig"))
        self.assertNotIn("<img ",(self.out/"index.html").read_text(encoding="utf8"))

    def test_reject_other_selections_and_models(self):
        training=self.ev.parent/"training.json"
        rec=json.loads(training.read_text())
        dump(training,{**rec,"selections":{"cdf":{**rec["selections"]["cdf"],
                                                  "selection_dataset":"FaceForensics++"}}})
        with self.assertRaises(ValueError):
            self.run_export()
        dump(training,rec)
        p=self.ev/"checkpoint.json"
        obj=json.loads(p.read_text())
        dump(p,{"sha256":self.sha})
        with self.assertRaises(ValueError):
            self.run_export()
        dump(p,obj)
        dump(training,{**rec,"arm":"GeneratorCE"})
        with self.assertRaises(ValueError):
            self.run_export()

    def test_pair_zoom_uses_declared_pixel_region(self):
        ref=Image.new("RGB",(30,30),"black")
        im=ref.copy()
        im.paste((150,150,150),(20,0,30,10))
        self.assertEqual(visual.zoom_box(im,ref)[0],(20,0,30,10))
        self.assertEqual(visual.zoom_box(im,None)[0],(10,10,20,20))


if __name__=="__main__":
    unittest.main()

