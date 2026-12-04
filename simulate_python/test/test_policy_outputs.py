import pytest
import torch
from utils.policy_outputs import outputs_to_cpu
from utils.joint_mapping import JointMapping


@pytest.mark.parametrize('linear,angular', [(False,False),(True,False),(True,True),(False,True)])
def test_packed_outputs_preserve_values_and_optional_fields(linear, angular):
    values = (torch.arange(12.,requires_grad=True), torch.arange(3.) if linear else None,
              torch.arange(3.)+5 if angular else None)
    actual = outputs_to_cpu(*values)
    for expected, result in zip(values, actual):
        if expected is None:
            assert result is None
        else:
            torch.testing.assert_close(result, expected.detach())
            assert result.device.type == 'cpu'
            assert not result.requires_grad


def test_joint_mapping_matches_scalar_reference():
    unitree = list('abcdefghijkl')
    policy = list('dgjabcefhikl')
    mapping = JointMapping(policy, unitree)
    source = torch.arange(12.)
    offset = torch.linspace(-1,1,12)
    expected = torch.zeros(12)
    for i, name in enumerate(policy):
        expected[unitree.index(name)] = source[i]*.25+offset[i]
    torch.testing.assert_close(mapping.policy_to_unitree(source,.25,offset),expected)
    torch.testing.assert_close(mapping.unitree_to_policy(expected,.25,offset),source)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_cuda_outputs_are_copied_back_together():
    action, linear, angular = outputs_to_cpu(torch.arange(12.,device='cuda'),torch.ones(3,device='cuda'),torch.zeros(3,device='cuda'))
    assert all(x.device.type=='cpu' for x in (action,linear,angular))
    torch.testing.assert_close(action,torch.arange(12.))
