import unittest
import numpy as np
from contact_filter import filter_rows


class MotionFilterTests(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(0,6,.1)
        self.kp=np.zeros((60,2,17,3),dtype=float)
        for j,y in [(5,100),(6,100),(11,130),(12,130),(9,120),(10,120)]:
            self.kp[:,:,j]=[100,y,.93]
        self.box=np.tile([75.,60.,125.,180.],(60,2,1))
        self.foot=np.tile([5.,24.],(60,2,1))

    def decide(self, typ):
        row=dict(player="A",type=typ,pid=0,time=1.5,dx=.1,lat=.1,conf=.9,rally="1",shot="1")
        return filter_rows([row],self.t,self.kp,self.foot,self.box)

    def test_baseline_is_not_a_serve(self):
        self.assertFalse(self.decide("serve")[0])

    def test_bounce_with_static_opponent(self):
        self.kp[13:17,0,10,1]=[125,140,150,133]
        self.assertFalse(self.decide("forehand")[0])

    def test_lost_wrist(self):
        self.kp[15,0,9]=[0,0,.25]
        self.assertFalse(self.decide("backhand")[0])

    def test_overhead_swing(self):
        self.kp[10:16,0,10,1]=70
        self.assertEqual(self.decide("serve")[0][0]["type"],"serve")

    def test_groundstroke(self):
        self.foot[:,0,0]=self.t*2
        self.kp[12:15,0,9,0]=66
        self.assertEqual(self.decide("forehand")[0][0]["type"],"forehand")
