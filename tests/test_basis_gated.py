"""CPU-only BasisGated contracts. No native VLM/GPU quality claims."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aperture_conditional_gated.controller import ConditionalGatedController
from aperture_conditional_gated.plan import BG_VERSION, CASES, variants


def fixture(mode='basis_full', *, rank=4, width=12, sites=1):
    torch.manual_seed(2026)
    targets=[]
    bases={}
    for i in range(sites):
        kind='K' if i%2==0 else 'V'
        module=nn.Linear(width,width,bias=False)
        module.requires_grad_(False)
        targets.append((i,kind,module))
        bases[(i,kind)]=torch.linalg.qr(torch.randn(width,rank),mode='reduced').Q
    c=ConditionalGatedController(targets,bases,alpha=2.5,gate_mode=mode)
    return targets,bases,c


@pytest.mark.parametrize('mode,per_site',[
    ('conditional',16*16+16+1),
    ('basis_diag',16*16+2*16),
    ('basis_full',2*16*16+16),
])
def test_rank16_four_site_parameter_count(mode,per_site):
    _,_,controller=fixture(mode,rank=16,width=24,sites=4)
    try:
        assert controller.num_scalars()==4*per_site
        assert len(list(controller.parameters()))>0
        assert all(not b.requires_grad for b in controller.bases.values())
    finally:
        controller.close()


@pytest.mark.parametrize('mode',[ 'basis_diag','basis_full'])
def test_exact_identity_and_visual_mask(mode):
    targets,bases,c=fixture(mode)
    module=targets[0][2]
    x=torch.randn(2,5,12)
    baseline=module(x)
    mask=torch.tensor([[True,False,False,True,False],[False,True,True,False,False]])
    try:
        c.set_mask(mask)
        assert torch.equal(module(x),baseline)
        with torch.no_grad():
            c.raw['0:K'].normal_(0,.5)
            c.gate_weight['0:K'].normal_(0,.5)
        y=module(x)
        assert torch.equal(y[~mask],baseline[~mask])
        assert not torch.allclose(y[mask],baseline[mask])
        assert torch.all(torch.linalg.vector_norm((y-baseline)[mask],dim=-1) <=
                         c.alpha*torch.linalg.vector_norm((baseline@bases[(0,'K')])[mask],dim=-1)+1e-5)
        c.set_mask(torch.zeros_like(mask))
        assert torch.equal(module(x),baseline)
    finally:
        c.close()
    assert not module._forward_hooks


@pytest.mark.parametrize('mode',[ 'basis_diag','basis_full'])
def test_gate_is_per_token_per_basis_and_batch_independent(mode):
    _,bases,c=fixture(mode)
    low=torch.randn(2,5,4)
    try:
        with torch.no_grad():
            c.gate_weight['0:K'].normal_(0,.6)
            c.gate_bias['0:K'].copy_(torch.tensor([-.3,.2,.5,-.1]))
        g=c.gates('0:K',low)
        assert g.shape==(2,5,4)
        assert torch.all((g>0)&(g<1))
        assert torch.std(g,dim=-1).mean()>0
        assert torch.std(g,dim=1).mean()>0
        assert torch.allclose(g[0],c.gates('0:K',low[:1])[0])
    finally:
        c.close()


@pytest.mark.parametrize('mode',[ 'basis_diag','basis_full'])
def test_exact_basis_formula_and_save_restore(mode,tmp_path):
    targets,bases,c=fixture(mode)
    z=torch.randn(2,3,12)
    mask=torch.tensor([[True,True,False],[False,True,False]])
    try:
        with torch.no_grad():
            c.raw['0:K'].normal_(0,.3)
            c.gate_weight['0:K'].normal_(0,.4)
            c.gate_bias['0:K'].normal_(0,.2)
        c.set_mask(mask)
        output=c._hook(0,'K')(targets[0][2],None,z)
        b=bases[(0,'K')]
        expected=z+mask.unsqueeze(-1)*((((z@b)@c.operators()['0:K'])*c.gates('0:K',z@b))@b.T)
        assert torch.allclose(output,expected,atol=1e-6)
        assert c.trace_enabled is False
        c.trace_enabled=True
        _=c._hook(0,'K')(targets[0][2],None,z)
        assert c.trace['0:K'].shape==(int(mask.sum()),4)
        payload=c.payload()
    finally:
        c.close()
    p=tmp_path/'controller.pt'
    torch.save(payload,p)
    loaded=torch.load(p,weights_only=True,map_location='cpu')
    new_targets,new_bases,restored=fixture(mode)
    try:
        restored.restore(loaded)
        restored.set_mask(mask)
        again=restored._hook(0,'K')(new_targets[0][2],None,z)
        assert torch.equal(output,again)
        bad=deepcopy(loaded)
        bad['gate_weight']['0:K'].fill_(float('nan'))
        with pytest.raises(ValueError):
            restored.restore(bad)
        bad=deepcopy(loaded)
        bad['gate_mode']='conditional'
        with pytest.raises(ValueError):
            restored.restore(bad)
    finally:
        restored.close()


@pytest.mark.parametrize('mode',[ 'basis_diag','basis_full'])
def test_gate_gradient_starts_after_controller_activation(mode):
    targets,_,c=fixture(mode)
    z=torch.randn(2,3,12,requires_grad=True)
    try:
        c.set_mask(torch.ones(2,3,dtype=torch.bool))
        out=c._hook(0,'K')(targets[0][2],None,z)
        out.square().sum().backward()
        assert c.raw['0:K'].grad is not None
        assert c.raw['0:K'].grad.abs().sum()>0
        assert c.gate_weight['0:K'].grad is not None
        assert c.gate_weight['0:K'].grad.abs().sum()==0
        c.zero_grad(set_to_none=True)
        with torch.no_grad():
            c.raw['0:K'].normal_(0,.2)
        c._hook(0,'K')(targets[0][2],None,z).square().sum().backward()
        assert c.gate_weight['0:K'].grad is not None
        assert torch.isfinite(c.gate_weight['0:K'].grad).all()
        assert c.gate_weight['0:K'].grad.abs().sum()>0
        assert targets[0][2].weight.grad is None
    finally:
        c.close()


@pytest.mark.parametrize('mode',[ 'basis_diag','basis_full'])
def test_payload_format_and_json_diagnostics(mode):
    import json
    _,_,c=fixture(mode)
    try:
        assert c.payload()['format']=='aperture-basis-gated-v1'
        assert c.payload()['gate_mode']==mode
        d=c.diagnostics()
        assert isinstance(d['0:K']['gate_bias'],list)
        assert len(d['0:K']['gate_bias'])==4
        json.dumps(d,allow_nan=False)
    finally:
        c.close()
    _,_,legacy=fixture('conditional')
    try:
        assert legacy.payload()['format']=='aperture-conditional-gated-v1'
        assert isinstance(legacy.diagnostics()['0:K']['gate_bias'],float)
    finally:
        legacy.close()


def test_isolated_BG01_registered_without_relabeling_CG_cases():
    assert BG_VERSION=='aperture-basis-gated-v1'
    assert 'BG01' in CASES
    assert all(f'CG{i:02}' in CASES for i in range(10))
    registry={v['name']:v for v in variants('BG01','single')}
    assert set(registry)=={'frozen','static-full','conditional-gated','basis-diagonal','basis-full'}
    for name,mode in [('basis-diagonal','basis_diag'),('basis-full','basis_full')]:
        v=registry[name]
        assert v['engine']=='conditional_gated'
        assert v['gate_mode']==mode
        assert v['basis_mode']=='covariance'
        assert v['rank']==16 and v['steps']==4
    assert registry['conditional-gated']['gate_mode']=='conditional'
