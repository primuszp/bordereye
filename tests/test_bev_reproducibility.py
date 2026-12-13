import copy
import random
import numpy as np
import pytest
import torch
from bordereye.ml.bev.training.reproducibility import capture_random_state, restore_random_state


def test_all_random_streams_roundtrip():
    rng=np.random.default_rng(4101); loader=torch.Generator().manual_seed(4101)
    state=capture_random_state(rng,loader)
    def draw():
        return (random.random(),np.random.rand(),torch.rand(3),rng.random(3),torch.rand(3,generator=loader))
    a=draw();restore_random_state(state,rng,loader);b=draw()
    for x,y in zip(a,b): np.testing.assert_array_equal(x,y)


def test_cpu_adam_dropout_resume_equivalence():
    torch.manual_seed(4101)
    rng=np.random.default_rng(4101);loader=torch.Generator().manual_seed(4101)
    model=torch.nn.Sequential(torch.nn.Linear(4,8),torch.nn.Dropout(.2),torch.nn.Linear(8,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=1,gamma=.5)
    def step(m,o,s):
        x=torch.tensor(rng.normal(size=(3,4)),dtype=torch.float32)
        o.zero_grad();loss=m(x).square().mean();loss.backward();o.step();s.step()
        return loss.detach().clone()
    step(model,opt,scheduler)
    checkpoint=copy.deepcopy(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
        rng=capture_random_state(rng,loader)))
    expected=step(model,opt,scheduler)
    resumed=copy.deepcopy(model);resumed.load_state_dict(checkpoint['model'])
    newopt=torch.optim.AdamW(resumed.parameters(),lr=.002)
    newsched=torch.optim.lr_scheduler.StepLR(newopt,step_size=1,gamma=.5)
    newopt.load_state_dict(checkpoint['optimizer']);newsched.load_state_dict(checkpoint['scheduler'])
    restore_random_state(checkpoint['rng'],rng,loader)
    actual=step(resumed,newopt,newsched)
    torch.testing.assert_close(expected,actual,rtol=0,atol=0)
    for a,b in zip(model.parameters(),resumed.parameters()): torch.testing.assert_close(a,b,rtol=0,atol=0)


def test_workers_fail_closed():
    with pytest.raises(ValueError):
        capture_random_state(np.random.default_rng(1),torch.Generator(),workers=2)
