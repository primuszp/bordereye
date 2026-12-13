import numpy as np
from scripts.bev.analyze_wisar_errors import match_frame


def test_duplicate_and_strict_distance():
    gt=np.array([[0.,0.,0,1,1,1,0]])
    rows=[dict(cx=0.,cy=0.,score=.9),dict(cx=0.,cy=0.,score=.9),dict(cx=1.,cy=0.,score=.8)]
    tp,fp,fn=match_frame(gt,rows,1.)
    assert tp[0]['prediction_index']==1
    assert fp==[0,2] and fn==[]
    assert match_frame(gt,[rows[2]],1.)[2]==[0]


def test_empty_predictions_are_misses():
    gt=np.array([[0.,0.,0,1,1,1,0]])
    assert match_frame(gt,[],.5)==([],[],[0])
