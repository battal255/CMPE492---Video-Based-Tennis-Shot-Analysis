import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import csv
import numpy as np
import app
from insights import profiles
import shots_2p as shots


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        paths=patch.multiple(app,ROOT=str(self.root),DB=str(self.root/"data"/"test.db"),MATCH_DIR=str(self.root/"matches"))
        paths.start()
        self.addCleanup(paths.stop)
        self.client=app.app.test_client()
        self.fields=dict(title="Demo",p1="Zeynep Sönmez",p2="Coco Gauff",hand1="R",hand2="R",start="0",dur="10")

    def test_no_upload(self):
        self.assertEqual(self.client.post("/new",data=self.fields).status_code,400)

    def test_first_upload(self):
        with patch.object(app.cv2,"VideoCapture") as cap:
            cap.return_value.get.side_effect=[250,25]
            cap.return_value.read.return_value=(True,None)
            r=self.client.post("/new",data=dict(self.fields,upload=(io.BytesIO(b"video"),"sample.mp4")))
        self.assertEqual(r.location,"/calibrate/1")
        self.assertAlmostEqual(app.get(1)["dur"],10/60)
        self.assertEqual(self.client.get("/new").status_code,200)
        r=self.client.get("/media/1",headers={"Range":"bytes=1-3"})
        self.assertEqual(r.status_code,206)
        self.assertEqual(r.data,b"ide")
        r.close()
        self.assertEqual(self.client.post("/calibrate/1",data={"pts":"[[0,0],[2,2],[3,3],[4,4]]","t":"0"}).status_code,400)

    def test_names_and_chart(self):
        self.assertEqual(app.canonical("Zeynep Sönmez"),app.canonical("Zeynep Sonmez"))
        d=self.root/"data";d.mkdir()
        ref=d/"mcp_test.csv";ref.write_text("player,point\nA,1\nB,1\n")
        r=self.client.post("/new",data=dict(self.fields,ref=os.path.join("data",ref.name)))
        self.assertIn(b"chart belongs",r.data)

    def test_indicators(self):
        rows=[dict(player="A",rally=str(i//5+1),type="forehand",court_y="25",conf=".58") for i in range(30)]
        rows[0]["court_y"]="nan"
        a,b=profiles(rows,["A","B"])
        self.assertEqual(a["review"],30)
        self.assertEqual(a["rallies"],6)
        self.assertIn("29/29",a["notes"][1])
        self.assertEqual(len(a["notes"]),3)
        self.assertEqual(b["total"],0)
        self.assertIn("Small sample",b["notes"][0])

    def test_onset_chunks(self):
        x=np.zeros(shots.HOP*4300+shots.WIN,dtype=np.float32)
        for i in [100,2047,2400,4096]:
            x[i*shots.HOP:i*shots.HOP+100]=np.sin(np.arange(100)*.8)
        n=1+(len(x)-shots.WIN)//shots.HOP
        idx=np.arange(shots.WIN)[None,:]+shots.HOP*np.arange(n)[:,None]
        spec=np.abs(np.fft.rfft(x[idx]*np.hanning(shots.WIN),axis=1))[:,32:193]
        flux=np.r_[0,np.maximum(0,np.diff(np.log1p(100*spec),axis=0)).sum(1)]
        expected=[]
        for i in range(15,len(flux)-15):
            baseline=np.median(flux[max(0,i-300):i+300])+1e-6
            if flux[i]>=flux[i-15:i+16].max() and flux[i]>2.8*baseline:
                expected.append(((i*shots.HOP+shots.WIN/2)/shots.SR,flux[i]/baseline))
        self.assertTrue(expected)
        self.assertEqual(shots.onsets(x),expected)

    def test_f1(self):
        self.assertEqual(app.parse_eval("Detection F1  = %70.7")["F1"],"70.7")
