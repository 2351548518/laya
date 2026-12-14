"""Geometry, set assignment, standard Box schema and non-generative native integration."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from laya_multimodal.models.base import Agent
from laya_multimodal.models.grounding import GroundingHead, box_answer, box_iou, grounding_loss, last_valid_state, validate_boxes
from laya_multimodal.train import TrainingConfig
from laya_multimodal.models.multimodal import MultimodalAgent


def test_box_geometry_and_masked_last_state():
    a = torch.tensor([[.1, .2, .6, .7]])
    torch.testing.assert_close(box_iou(a, a), torch.ones(1, 1))
    torch.testing.assert_close(box_iou(a, a, True), torch.ones(1, 1))
    hidden = torch.arange(24.).reshape(2, 3, 4)
    mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
    torch.testing.assert_close(last_valid_state(hidden, mask), torch.stack([hidden[0, 1], hidden[1, 2]]))
    with pytest.raises(ValueError):validate_boxes([[.8, .1, .2, .7]])
    with pytest.raises(ValueError):validate_boxes([[0., 0., float('nan'), 1.]])
    answer = box_answer(a[0], .8)
    assert set(answer) == {'type', 'box', 'confidence'}
    assert set(answer['box']) == {'top', 'bottom', 'left', 'right'}


@pytest.mark.parametrize("directory", ["docs", "docs_zh"])
def test_grounding_guide_matches_recorded_coffee_example(directory):
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assets = root / "docs/project-readme/assets/recorded-examples"
    responses = json.loads((assets / "responses.json").read_text(encoding="utf-8"))
    prediction = responses["native"]["coffee"]["answers"]["target"]
    label = json.loads((assets / "coffee-label.jsonl").read_text(encoding="utf-8"))
    page = (root / directory / "grounding.md").read_text(encoding="utf-8")
    examples = [json.loads(block.split("\n```", 1)[0]) for block in page.split("```json\n")[1:]]
    assert prediction in examples and label in examples
    coords = [prediction["box"][edge] for edge in ("left", "top", "right", "bottom")]
    iou = box_iou(validate_boxes([coords]), validate_boxes(label["grounding"]["boxes"])).item()
    assert f"IoU ≈ {iou:.4f}" in page


@pytest.mark.parametrize('architecture',['set-v1','set-v2'])
def test_single_head_migration_preserves_outputs_input_gradients_and_trained_weights(architecture):
    torch.manual_seed(19);torch.set_num_threads(1)
    legacy=GroundingHead(16,32,4,architecture).eval();compact=legacy.to_single()
    assert compact.architecture=='single-v1' and compact.slots==1
    assert all(k.startswith('single.') for k in compact.state_dict())
    assert not any(hasattr(compact,k) for k in ['queries','decoder','memory','objects','attention'])
    assert sum(p.numel() for p in compact.parameters())<sum(p.numel() for p in legacy.parameters())
    hidden=torch.randn(3,7,16,requires_grad=True);other=hidden.detach().clone().requires_grad_(True)
    mask=torch.tensor([[1,1,1,0,0,0,0],[0,0,1,1,1,1,1],[1,1,1,1,1,1,1]])
    original=legacy(hidden,mask);actual=compact(other,mask)
    for key in original:torch.testing.assert_close(actual[key],original[key],atol=0,rtol=0)
    sum(v.sum() for v in original.values()).backward();sum(v.sum() for v in actual.values()).backward()
    torch.testing.assert_close(hidden.grad,other.grad,atol=0,rtol=0)
    with pytest.raises(ValueError,match='multi-object'):compact(other,multiple=True)


def test_single_box_default_trains_without_importing_the_set_matcher(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules,'scipy.optimize',None)
    head=GroundingHead(16,32);assert head.architecture=='single-v1'
    output=head(torch.randn(2,4,16))
    loss,_=grounding_loss(output,[[[.1,.2,.8,.9]],[]]);loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(head.single[-1].weight.grad).all()


def test_single_box_batch_matches_pairwise_loss_and_gradients():
    from laya_multimodal.models.grounding import aligned_box_iou

    # Include identical, disjoint and partially overlapping predictions.
    boxes = torch.tensor([[0., 0., .2, .4], [.1, .1, .5, .7], [.3, .2, .8, .8]], requires_grad=True)
    truth = torch.tensor([[0., 0., .2, .4], [.6, .8, .9, 1.], [.2, .3, .6, .9]])
    logits = torch.tensor([.7, -.2, 1.], requires_grad=True)
    output = {"boxes": boxes[:, None], "quality_logits": logits[:, None]}
    targets = truth[:, None].tolist()
    loss, parts = grounding_loss(output, targets, ignored=[[], [], []])
    iou = box_iou(boxes, truth).diag().detach()
    torch.testing.assert_close(aligned_box_iou(boxes, truth), iou, atol=0, rtol=0)
    with pytest.raises(ValueError, match="same shape"):
        aligned_box_iou(boxes, truth[:1])
    l1 = (boxes - truth).abs().sum(-1).mean()
    giou = (1 - box_iou(boxes, truth, True).diag()).mean()
    quality = torch.nn.functional.binary_cross_entropy_with_logits(logits, iou)
    expected = 5 * l1 + 2 * giou + .5 * quality
    torch.testing.assert_close(loss, expected)
    assert parts == pytest.approx({"l1": l1.item(), "giou": giou.item(), "quality": quality.item(), "objectness": 0.})
    torch.testing.assert_close(torch.autograd.grad(loss, (boxes, logits)), torch.autograd.grad(expected, (boxes, logits)))
    with pytest.raises(ValueError, match="positive width"):
        grounding_loss(output, [*targets[:2], [[.8, 0., .2, .4]]])


@pytest.mark.parametrize('dtype',[torch.float32,torch.float16,torch.bfloat16])
@pytest.mark.parametrize('padding',['none','left','right'])
def test_single_box_selects_before_float_cast_with_exact_outputs_and_gradients(dtype,padding):
    import copy
    from laya_multimodal.models.grounding import ordered_boxes
    torch.manual_seed(27);torch.set_num_threads(1)
    original=GroundingHead(16,32);optimized=copy.deepcopy(original)
    hidden=torch.randn(3,29,16,dtype=dtype,requires_grad=True)
    other=hidden.detach().clone().requires_grad_(True)
    mask=torch.ones(3,29,dtype=torch.long)
    if padding=='left':mask[:,:7]=0
    elif padding=='right':mask[:,19:]=0
    else:mask=None
    raw=original.single(last_valid_state(hidden.float(),mask))[:,None]
    expected={'boxes':ordered_boxes(raw[...,:4]),'quality_logits':raw[...,4]}
    # Exercise the surrounding autocast used by native backbone inference too.
    with torch.autocast(device_type='cpu',dtype=torch.bfloat16):actual=optimized(other,mask)
    for key in expected:torch.testing.assert_close(actual[key],expected[key],atol=0,rtol=0)
    sum(value.sum() for value in expected.values()).backward()
    sum(value.sum() for value in actual.values()).backward()
    torch.testing.assert_close(other.grad,hidden.grad,atol=0,rtol=0)
    for before,after in zip(original.parameters(),optimized.parameters()):
        torch.testing.assert_close(after.grad,before.grad,atol=0,rtol=0)


def test_single_box_selection_does_not_average_in_an_untrained_set_task():
    from laya_multimodal.train import checkpoint_score,grounding_retained
    metrics={'single_n':10,'set_n':0,'acc_iou50':.8,'set_f1_50':0.}
    assert checkpoint_score(metrics)==.8
    assert grounding_retained(dict(metrics,acc_iou50=.78),metrics,.03)
    assert not grounding_retained(dict(metrics,acc_iou50=.7),metrics,.03)


def test_single_training_rejects_multi_target_rows_before_loading_a_backbone(tmp_path):
    import json
    from laya_multimodal.train import train_multimodal
    row={'group':'a','state':{'image':'unused.jpg'},'questions':{'q':{'type':'box','instructions':'the mug'}},
        'grounding':{'task':'multiple','boxes':[[.1,.1,.2,.3],[.5,.5,.7,.8]]}}
    (tmp_path / 'unused.jpg').touch()
    train=tmp_path/'train.jsonl';dev=tmp_path/'dev.jsonl'
    train.write_text(json.dumps(row)+'\n');dev.write_text(json.dumps(dict(row,group='b'))+'\n')
    with pytest.raises(ValueError,match='never relabel'):
        train_multimodal(train,dev,tmp_path/'out',model='unused-backbone')


def test_head_learns_geometry_and_set_matching_is_permutation_invariant():
    torch.manual_seed(9);torch.set_num_threads(1)
    head = GroundingHead(16, 32, 4)
    hidden = torch.randn(2, 5, 16);mask = torch.ones(2, 5, dtype=torch.long)
    truth = [[[.05, .1, .25, .5]], [[.5, .3, .9, .8]]]
    optimizer = torch.optim.Adam(head.parameters(), lr=.015)
    first = float(grounding_loss(head(hidden, mask), truth)[0].detach())
    for _ in range(60):
        optimizer.zero_grad();loss, _ = grounding_loss(head(hidden, mask), truth);loss.backward();optimizer.step()
    assert float(grounding_loss(head(hidden, mask), truth)[0].detach()) < first * .3
    multi = head(hidden, mask, multiple=True)
    target = [[[.1, .1, .2, .2], [.5, .5, .8, .9]], []]
    forward, _ = grounding_loss(multi, target, multiple=True)
    reverse, _ = grounding_loss(multi, [target[0][::-1], []], multiple=True)
    torch.testing.assert_close(forward, reverse)
    forward.backward()
    assert head.queries.grad is not None and torch.isfinite(head.queries.grad).all()
    with pytest.raises(ValueError, match='slots'):
        grounding_loss(multi, [target[0] * 3, []], multiple=True)


def test_empty_targets_have_no_fabricated_regression_loss():
    head = GroundingHead(16, 32, 4);out = head(torch.randn(1, 3, 16), multiple=True)
    loss, parts = grounding_loss(out, [[]], multiple=True)
    assert parts['l1'] == parts['giou'] == 0 and torch.isfinite(loss)
    loss.backward()
    assert head.objects[-1].weight.grad is not None


def test_small_prediction_inside_crowd_is_ignored():
    boxes=torch.tensor([[[.1,.1,.2,.2]]],requires_grad=True)
    out={'boxes':boxes,'object_logits':torch.zeros(1,1,requires_grad=True),
         'quality_logits':torch.zeros(1,1,requires_grad=True)}
    loss,parts=grounding_loss(out,[[]],multiple=True,ignored=[[[0.,0.,1.,1.]]])
    assert all(value==0. for value in parts.values())
    loss.backward()
    assert out['object_logits'].grad.abs().sum()==0


def test_box_contract_requires_no_criteria():
    q = {'type': 'box', 'instructions': 'the red mug'}
    MultimodalAgent._check_question('mug', q)
    Agent._check_question('mug', q)
    with pytest.raises(ValueError, match='criteria'):MultimodalAgent._check_question('mug', dict(q, criteria=[]))
    with pytest.raises(ValueError):MultimodalAgent._check_question('mug', dict(q, instructions=''))
    with pytest.raises(ValueError):MultimodalAgent._check_question('mug', dict(q, instructions={'find':'mug'}))


def test_single_dev_file_preserves_view_order_and_seeded_fallback():
    from laya_multimodal.training.sampling import select_box_development

    rows = [{"id": "a", "dev_views": {"warmup": 1, "joint": 2}, "box_dev_slice": "open_zh"},
            {"id": "b"}, {"id": "c", "dev_views": {"joint": 1}, "box_dev_slice": "open_en"}]
    assert select_box_development(rows, "joint", 2) == ([rows[2], rows[0]], "joint")
    assert select_box_development(rows, "warmup", 1) == ([rows[0]], "warmup")
    assert select_box_development(rows, None, 0) == (rows, None)
    plain = [{"id": i} for i in range(5)]
    assert select_box_development(plain, "joint", 2) == ([plain[3], plain[4]], None)
    with pytest.raises(ValueError, match="box_dev_view"):
        select_box_development(rows, "unknown", 4)
    with pytest.raises(ValueError, match="eval_limit"):
        select_box_development(rows, "joint", 1)
    with pytest.raises(ValueError, match="missing"):
        select_box_development(rows[:1], "joint", 2)
    for invalid in ([], {"joint": True}, {"joint": 0}, {"joint": 1}):
        with pytest.raises(ValueError, match="dev_views"):
            select_box_development([*rows, {"dev_views": invalid}], "joint", 4)
    for label in (None, " ", 1):
        with pytest.raises(ValueError, match="box_dev_slice"):
            select_box_development([dict(rows[2], box_dev_slice=label)], "joint", 1)


def test_grounding_metrics_report_iou_thresholds_and_positive_size_slices():
    from laya_multimodal.train import grounding_metrics
    from test_multimodal import tiny_agent

    agent = tiny_agent()
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    question = {"target": {"type": "box", "instructions": "Find the object"}}
    small = [0., 0., .1, .1]
    large = [0., 0., .5, .5]
    rows = [{"state": {"image": image}, "questions": question, "source": source,
             "grounding": {"task": "single", "boxes": boxes}}
            for source, boxes in (("small-source", [small]), ("large-source", [large]), ("empty-source", []))]
    predictions = iter((small, [0., 0., .5, .3], large))
    agent._grounding_outputs = lambda _inputs, **_: {"boxes": torch.tensor([[next(predictions)]])}
    result = grounding_metrics(agent, rows, limit=0, slices=True)
    assert result["evaluated"] == 3 and result["single_n"] == 2
    assert result["acc_iou50"] == 1. and result["acc_iou75"] == .5
    assert result["by_area"]["small"]["acc_iou75"] == 1.
    assert result["by_area"]["large"]["acc_iou75"] == 0.
    assert set(result["by_source"]) == {"small-source", "large-source"}


def test_mixed_box_and_noul_share_one_local_backbone(monkeypatch):
    from test_multimodal import tiny_agent
    agent = tiny_agent();backbone = agent.model
    class Features(torch.nn.Module):
        def forward(self, input_ids, **kwargs):
            backbone.calls += 1
            return SimpleNamespace(last_hidden_state=backbone.embeddings(input_ids))
    agent.model.model = Features();agent.model.grounding_head = GroundingHead(8, 32, 3)
    agent.grounding_trained = agent.detection_trained = True
    image = np.full((8, 8, 3), 127, np.uint8)
    questions = {'mug': {'type': 'box', 'instructions': 'the mug'},
                 'visible': {'type': 'noul', 'instructions': 'Is a mug visible?'}}
    result = agent.predict(image=image, questions=questions)
    assert result['answers']['mug']['type'] == 'box'
    assert set(result['answers']['mug']['box']) == {'top', 'bottom', 'left', 'right'}
    assert result['usage']['output_tokens'] == 0 and result['usage']['forward_passes'] == 2
    detected = agent.detect(image=image, labels=['mug', 'person'], threshold=0.)
    assert len(detected['objects']) == 6 and detected['usage']['forward_passes'] == 2
    assert {x['label'] for x in detected['objects']} == {'mug', 'person'}
    agent.detection_trained = False
    with pytest.raises(ValueError, match='multi-object'):agent.detect(image=image, labels=['mug'])
    agent.grounding_trained = False
    with pytest.raises(ValueError, match='not been trained'):agent.predict(image=image, questions={'mug': questions['mug']})


@pytest.mark.parametrize('architecture', ['set-v1', 'set-v2'])
def test_head_safetensor_roundtrip(tmp_path, architecture):
    from safetensors.torch import save_file, load_file
    torch.manual_seed(0);head = GroundingHead(16, 32, 4, architecture)
    hidden = torch.randn(2, 5, 16);expected = head(hidden, multiple=True)
    p = tmp_path/'grounding_head.safetensors';save_file(head.state_dict(), p)
    restored = GroundingHead(16, 32, 4, architecture);restored.load_state_dict(load_file(p))
    actual = restored(hidden, multiple=True)
    for key in expected:torch.testing.assert_close(actual[key], expected[key])


def test_grounding_training_configuration_rejects_invalid_modes():
    TrainingConfig().validate()
    with pytest.raises(ValueError):TrainingConfig(mode='generate').validate()
    with pytest.raises(ValueError):TrainingConfig(slots=0).validate()
    with pytest.raises(ValueError):TrainingConfig(max_steps=1.5).validate()
    with pytest.raises(ValueError):TrainingConfig(learning_rate=True).validate()
    with pytest.raises(ValueError):TrainingConfig(lora_targets='vision').validate()
    with pytest.raises(ValueError):TrainingConfig(micro_batch=0).validate()
    with pytest.raises(ValueError):TrainingConfig(max_micro_tokens=True).validate()
    for value in (True, 0, -1, float('inf'), float('nan')):
        with pytest.raises(ValueError, match="box_learning_rate"):
            TrainingConfig(box_learning_rate=value).validate()
        with pytest.raises(ValueError, match="box_ema_decay"):
            TrainingConfig(box_ema_decay=value).validate()
    with pytest.raises(ValueError, match="box_ema_decay"):
        TrainingConfig(box_ema_decay=1).validate()
    with pytest.raises(ValueError, match="box_dev_view"):
        TrainingConfig(box_dev_view=True).validate()


def test_box_ema_preserves_optimizer_parameters_on_failed_evaluation():
    from laya_multimodal.training.objectives import BoxHeadEMA

    head = torch.nn.Linear(2, 1, bias=False)
    weight = head.weight
    with torch.no_grad():
        weight.fill_(1.)
        ema = BoxHeadEMA(head, .75)
        weight.fill_(5.)
    ema.update()
    with pytest.raises(RuntimeError, match="evaluation failed"):
        with ema.average_parameters():
            assert head.weight is weight and torch.all(weight == 2.)
            raise RuntimeError("evaluation failed")
    assert head.weight is weight and torch.all(weight == 5.)
    assert not ema.shadow["weight"].requires_grad


@pytest.mark.parametrize('multiple',[False,True])
def test_batched_geometry_preserves_per_example_gradients(multiple):
    import copy
    torch.manual_seed(41);torch.set_num_threads(1)
    batched=GroundingHead(16,32,4);sequential=copy.deepcopy(batched)
    hidden=torch.randn(3,6,16);mask=torch.tensor([[0,0,1,1,1,1],[1,1,1,1,1,1],[0,1,1,1,1,1]])
    targets=[[[.1,.1,.3,.7]],[],[[.6,.2,.9,.8]]]
    if multiple:targets[0].append([.5,.1,.9,.9])
    joint, parts = grounding_loss(batched(hidden, mask, multiple=multiple), targets,
                                  multiple=multiple, collect_components=False)
    assert parts == {}
    (joint*3/7).backward()
    for i in range(3):
        individual,_=grounding_loss(sequential(hidden[i:i+1],mask[i:i+1],multiple=multiple),[targets[i]],multiple=multiple)
        (individual/7).backward()
    for name,parameter in batched.named_parameters():
        other=dict(sequential.named_parameters())[name]
        if parameter.grad is None or other.grad is None:assert parameter.grad is other.grad is None
        else:torch.testing.assert_close(parameter.grad,other.grad,atol=2e-6,rtol=1e-4)


def test_geometry_microbatch_respects_head_and_token_limits():
    from laya_multimodal.train import _box_microbatches
    def prepare(state,question):
        length=state['length']
        return {'input_ids':torch.ones(1,length,dtype=torch.long),'attention_mask':torch.ones(1,length,dtype=torch.long)},None,None
    agent=SimpleNamespace(tok=SimpleNamespace(pad_token_id=0),_input=lambda state:state,_prepare=prepare)
    rows=[{'id':str(i),'state':{'length':length},'questions':{'x':{'type':'box','instructions':'target'}},
        'grounding':{'task':task,'boxes':[]}} for i,(length,task) in enumerate([(3,'single'),(4,'single'),(6,'single'),(7,'multiple')])]
    chunks=list(_box_microbatches(agent,rows,TrainingConfig(micro_batch=3,max_micro_tokens=8)))
    assert sorted(row['id'] for chunk,_,_ in chunks for row in chunk)==['0','1','2','3']
    assert sorted(len(chunk) for chunk,_,_ in chunks)==[1,1,2]
    for chunk,inputs,multiple in chunks:
        assert all((row['grounding']['task']=='multiple')==multiple for row in chunk)
        assert inputs['input_ids'].numel()<=8 or len(chunk)==1


def test_small_box_augmentation_repeats_with_seed_and_step():
    from laya_multimodal.train import _box_training_scale

    config = TrainingConfig(box_small_scale=1.5, seed=105)
    question = {"type": "box", "instructions": "Find the target"}
    small = {"grounding": {"task": "single", "boxes": [[.2, .2, .25, .25]]}, "id": "small"}
    large = {"grounding": {"task": "single", "boxes": [[.1, .1, .9, .9]]}, "id": "large"}
    steps = range(10, 30)
    scales = [_box_training_scale(small, config, step, "target", question) for step in steps]
    assert set(scales) == {1., 1.5}
    assert scales == [_box_training_scale(small, config, step, "target", question) for step in steps]
    assert _box_training_scale(small, config, None, "target", question) == 1.
    assert all(_box_training_scale(large, config, step, "target", question) == 1. for step in steps)


def test_lora_mode_activates_checkpointed_language_and_freezes_tower_modes():
    from laya_multimodal.train import _set_training_mode
    model=torch.nn.Module();model.model=torch.nn.Module()
    model.model.vision_tower=torch.nn.Dropout(.5);model.model.audio_tower=torch.nn.Dropout(.5)
    model.model.language_model=torch.nn.Linear(4,4);model.grounding_head=GroundingHead(4,32,4)
    agent=SimpleNamespace(model=model)
    _set_training_mode(agent,TrainingConfig(mode='lora'))
    assert model.training and model.model.language_model.training
    assert not model.model.vision_tower.training and not model.model.audio_tower.training
    _set_training_mode(agent,TrainingConfig(mode='head'))
    assert not model.training and not model.model.language_model.training and model.grounding_head.training




def test_grounding_rows_cannot_silently_discard_extra_questions(tmp_path):
    import json
    from laya_multimodal.train import load_training_rows
    path=tmp_path/'rows.jsonl'
    q={'type':'box','instructions':'the mug'}
    path.write_text(json.dumps({'state': '', 'questions':{'a':q,'b':q}})+'\n')
    with pytest.raises(ValueError,match='exactly one'):load_training_rows(path)


@pytest.mark.skipif(os.name == "nt", reason="requires renaming or removing an open dataset")
@pytest.mark.parametrize("change", ["replace", "remove"])
def test_indexed_grounding_rows_detect_changed_path(tmp_path, change):
    import json
    from laya_multimodal.training.dataset import IndexedTrainingRows

    path = tmp_path / "train.jsonl"
    row = {"id": "original", "state": "Packing station",
           "questions": {"q": {"type": "noul", "instructions": "Ready?"}}, "expected": {"q": True}}
    path.write_text(json.dumps(row) + "\n")
    rows = IndexedTrainingRows(path, lambda row: None)
    with rows.stream:
        rows.check_unchanged()
        assert next(iter(rows))["id"] == "original"
        if change == "replace":
            replacement = tmp_path / "replacement.jsonl"
            replacement.write_text(json.dumps({**row, "id": "updated!"}) + "\n")
            replacement.replace(path)
        else:
            path.unlink()
        with pytest.raises(ValueError, match="indexed training file changed"):
            rows.check_unchanged()
        with pytest.raises(ValueError, match="indexed training file changed"):
            list(rows)


def test_decision_batch_checks_reference_only_when_kl_enabled(monkeypatch):
    from laya_multimodal import train
    from laya_multimodal.train import _decision_batch_loss

    calls = []

    def example_hash(*args):
        calls.append(args)
        return "current"

    monkeypatch.setattr(train, "example_hash", example_hash)
    logits = torch.tensor([[.3, .7]]).log().requires_grad_()
    agent = SimpleNamespace(device=torch.device("cpu"), _logits=lambda inputs, width: logits)
    row = {"replay_reference": [.1, .9], "replay_reference_identity": "stale"}
    qdef = {"type": "noul", "instructions": "Ready?"}
    chunk = [(row, "q", qdef, {"t": "noul"}, [0., 1.])]

    loss = _decision_batch_loss(agent, chunk, {}, TrainingConfig(replay_kl_weight=0.))
    torch.testing.assert_close(loss, -logits.log_softmax(-1)[0, 1])
    assert not calls

    config = TrainingConfig(replay_kl_weight=.2)
    with pytest.raises(ValueError, match="reference input/options changed"):
        _decision_batch_loss(agent, chunk, {}, config)
    row["replay_reference_identity"] = "current"
    assert _decision_batch_loss(agent, chunk, {}, config) > loss


def test_retention_guard_checks_every_modality():
    from laya_multimodal.train import decision_retained
    before={'by_modality':{'text':{'accuracy':.7},'audio':{'accuracy':.7}}}
    after={'by_modality':{'text':{'accuracy':.9},'audio':{'accuracy':.5}}}
    assert not decision_retained(after,before,.05)


def test_joint_validation_accepts_hard_and_soft_decision_target_formats():
    from laya_multimodal.train import grounding_metrics
    from test_multimodal import tiny_agent

    agent = tiny_agent()
    row = {"state": "A scene with a mug", "questions": {"visible": {
        "type": "noul", "instructions": "Is the mug visible?"}}}
    hard = {**row, "expected": {"visible": True}}
    soft = {**row, "gold": {"visible": {"probabilities": {"false": 0., "true": 1.}}}}
    hard_metrics = grounding_metrics(agent, [hard], limit=0)
    assert hard_metrics["presence_n"] == 1
    assert hard_metrics == grounding_metrics(agent, [soft], limit=0)


def test_permuted_decision_replay_preserves_training_epoch_order(tmp_path, capsys):
    import json
    from test_multimodal import tiny_agent
    from laya_multimodal.train import train_multimodal
    from laya_multimodal.training.reporting import record_training_events
    agent=tiny_agent();agent.model.grounding_head=GroundingHead(8,32,4)
    agent.model.peft_config = {}  # Metadata retained by merged base models.
    agent.grounding_trained=agent.detection_trained=False
    original=agent.model.get_output_embeddings().weight.detach().clone()
    question={'type':'choice','instructions':'Choose the category','criteria':['dark','bright'],'option_order':[1,0]}
    row={'group':'train','state':'training','questions':{'x':question},
         'gold':{'x':{'probabilities':{'dark':0.,'bright':1.}}}}
    train=tmp_path/'train.jsonl';train.write_text(json.dumps(row)+'\n')
    dev=tmp_path/'dev.jsonl';dev.write_text(json.dumps({'group':'dev','state':'held out',
        'questions':{'x':{'type':'noul','instructions':'Is it visible?'}},
        'gold':{'x':{'probabilities':{'false':0.,'true':1.}}}})+'\n')
    output=tmp_path/'out'
    log_path = output / 'train.log'

    def save(path):
        if path.name == 'last':
            assert any(' DEV ' in line and '"phase": "final"' in line
                       for line in log_path.read_text().splitlines())

    agent.save = save
    with record_training_events(log_path):
        train_multimodal(train,dev,output,agent=agent,config=TrainingConfig(epochs=3,max_steps=3,
            global_batch_size=1,learning_rate=.01,train_readout_in_warmup=True,eval_every=0,
            video_cache_dir=None,video_cache_size=5))
    report=json.loads((output/'training_report.json').read_text())
    assert report['steps']==3
    assert report['forward_passes']=={'geometry':0,'decisions':3}
    log = capsys.readouterr().out
    assert log == log_path.read_text()
    terminal = [json.loads(line.split(" DEV ", 1)[1]) for line in log.splitlines() if " DEV " in line]
    assert terminal == report["selection_history"]
    assert len(terminal) == 1 and terminal[0]["step"] == 3 and terminal[0]["phase"] == "final"
    assert "DEV_START step=3 phase=final" in log and "TRAIN step=3 " in log
    assert agent._video_cache_dir is None and agent._video_cache_size == 5
    assert {group['base_lr'] for group in report['optimizer_groups'] if group['name']=='head'}=={.0002}
    assert not torch.equal(original,agent.model.get_output_embeddings().weight)
