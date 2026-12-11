import copy
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.models import SparseMoE, RewriteMoE, MLP, build_model
from src.replay import ReservoirBuffer
from src.regularizers import EWC, LogitReplay
from src.metrics import continual_metrics
from src.train import train_task, guarded_reallocate, backtracking_guard, backtracking_guard


def test_moe_shape_and_routes():
    m=SparseMoE(num_experts=4,top_k=2,hidden=64)
    x=torch.randn(8,1,28,28)
    y,aux=m(x)
    assert y.shape==(8,10) and aux.ndim==0
    assert int(m.route_counts(x).sum())==16


def test_reservoir_capacity_and_state_roundtrip():
    b=ReservoirBuffer(5,seed=1); b.add_batch(torch.randn(20,1,28,28),torch.arange(20)%10)
    assert len(b)==5
    clone=ReservoirBuffer(5,seed=2); clone.load_state_dict(b.state_dict())
    assert clone.seen == b.seen and clone.y == b.y


def test_forgetting_metric():
    m=continual_metrics([[.8],[.7,.9],[.6,.8,.9]])
    assert abs(m['average_accuracy']-.7666667)<1e-5
    assert abs(m['forgetting']-.15)<1e-5


def test_rewrite_capacity_is_fixed_and_parameter_count_constant():
    m=RewriteMoE(num_experts=4,top_k=2,hidden=32,rank_budget=12)
    n=sum(p.numel() for p in m.parameters())
    assert m.capacity()==[3,3,3,3]
    proposal=m.reallocate_one([0.0,0.1,0.2,0.9])
    assert proposal['moved']
    assert sum(m.capacity())==12
    assert sum(p.numel() for p in m.parameters())==n


def test_static_and_adaptive_moe_architecture_match():
    cfg={"hidden":32,"num_experts":4,"top_k":2,"rank_budget":12}
    static=build_model("moe_replay",cfg)
    adaptive=build_model("rewrite_moe",cfg)
    assert sum(p.numel() for p in static.parameters()) == sum(p.numel() for p in adaptive.parameters())
    assert {k:v.shape for k,v in static.state_dict().items()} == {k:v.shape for k,v in adaptive.state_dict().items()}


def test_logit_replay_roundtrip():
    b=LogitReplay(4,seed=4)
    x=torch.randn(8,1,28,28); y=torch.arange(8)%10; logits=torch.randn(8,10)
    b.add_batch(x,y,logits)
    assert len(b)==4
    state=b.state_dict(); clone=LogitReplay(4); clone.load_state_dict(state)
    assert clone.seen==8 and len(clone.logits)==4


def test_ewc_penalty_after_consolidation():
    model=MLP(hidden=16)
    data=TensorDataset(torch.randn(12,1,28,28),torch.randint(0,10,(12,)))
    loader=DataLoader(data,batch_size=4)
    ewc=EWC(model,strength=10)
    ewc.consolidate(model,loader,"cpu",max_batches=2)
    with torch.no_grad():
        next(model.parameters()).add_(0.01)
    assert ewc.penalty(model).item() >= 0


def test_rewrite_guarded_reallocation_reports_capacity():
    model=RewriteMoE(num_experts=4,top_k=2,hidden=16,rank_budget=8)
    data=TensorDataset(torch.randn(24,1,28,28),torch.randint(0,10,(24,)))
    loader=DataLoader(data,batch_size=8)
    buffer=ReservoirBuffer(24,seed=1)
    x,y=next(iter(loader)); buffer.add_batch(x,y)
    cfg={"rewrite_tolerance":1e6}
    result=guarded_reallocate(model,loader,buffer,"cpu",cfg)
    assert "allocation_moved" in result
    assert sum(model.capacity())==8


def test_rewrite_allocation_rolls_back_when_guard_is_too_strict():
    model=RewriteMoE(num_experts=4,top_k=2,hidden=16,rank_budget=8)
    data=TensorDataset(torch.randn(24,1,28,28),torch.randint(0,10,(24,)))
    loader=DataLoader(data,batch_size=8)
    buffer=ReservoirBuffer(24,seed=1)
    x,y=next(iter(loader)); buffer.add_batch(x,y)
    before=copy.deepcopy(model.state_dict())
    result=guarded_reallocate(model,loader,buffer,"cpu",{"rewrite_tolerance":-1e6})
    assert result["allocation_moved"]
    assert not result["allocation_accepted"]
    for key,value in model.state_dict().items():
        assert torch.equal(value,before[key])


def test_cifar100_model_shapes_and_rewrite_pool():
    cfg={"hidden":64,"num_experts":4,"top_k":2,"rank_budget":12,
         "input_channels":3,"num_classes":100}
    model=build_model("rewrite_moe",cfg)
    logits,aux=model(torch.randn(3,3,32,32))
    assert logits.shape==(3,100)
    assert aux.ndim==0
    assert sum(model.capacity())==12


def test_all_adapter_ablation_variants_have_identical_parameter_shapes():
    cfg={"hidden":32,"num_experts":4,"top_k":2,"rank_budget":12}
    models=[build_model(name,cfg) for name in ("moe_replay","moe_guard","moe_allocate","rewrite_moe")]
    signatures=[{k:v.shape for k,v in model.state_dict().items()} for model in models]
    counts=[sum(p.numel() for p in model.parameters()) for model in models]
    assert all(signature==signatures[0] for signature in signatures[1:])
    assert len(set(counts))==1


def test_paired_statistics_detects_consistent_positive_difference():
    from src.aggregate import paired_statistics
    result=paired_statistics([0.1,0.12,0.08,0.11,0.09],seed=3,bootstrap_samples=1000)
    assert result["n_pairs"]==5
    assert result["mean_delta"]>0
    assert result["ci95_low"]>0


class TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[2.0], [-2.0]]))

    def forward(self, x):
        return self.linear(x), x.new_zeros(())


def test_backtracking_guard_finds_safe_partial_update():
    model = TinyClassifier()
    buffer = ReservoirBuffer(8, seed=1)
    x = torch.ones(8, 1)
    y = torch.zeros(8, dtype=torch.long)
    buffer.add_batch(x, y)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    model_before = copy.deepcopy(model.state_dict())
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    # Simulate an epoch candidate that flips every replay prediction.
    model.load_state_dict({"linear.weight": torch.tensor([[-2.0], [2.0]])})
    result = backtracking_guard(model, model_before, optimizer, optimizer_before,
                                buffer, "cpu", tolerance=0.1, max_steps=8, min_scale=1/256)
    assert result["accepted"] is True
    assert 0.0 < result["accepted_scale"] < 1.0
    assert result["final_buffer_loss"] <= result["candidate_buffer_loss"]
    assert not torch.equal(model.linear.weight, model_before["linear.weight"])


def test_continual_metrics_separates_forgetting_and_backward_transfer():
    result = continual_metrics([[0.9], [0.8, 0.9], [0.95, 0.9, 0.9]])
    assert result["forgetting"] < 0
    assert result["forgetting_nonnegative"] == 0.0
    assert result["backward_transfer"] > 0
