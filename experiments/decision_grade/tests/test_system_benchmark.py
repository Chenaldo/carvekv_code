import json
from types import SimpleNamespace
import torch
import pytest
from experiments.decision_grade.system_benchmark import (
    cache_bytes, method_order, validate_resolved_protocol,
    validate_system_grid, system_trajectory_complete, summarize,
    gpu_uuid_string, prepare_generation_inputs,
)
from experiments.decision_grade.protocols import resolve_protocol

def test_method_order_is_deterministic_per_repetition():
    methods=["a","b","c","d"]
    assert method_order(methods,3,9)==method_order(methods,3,9)
    assert sorted(method_order(methods,3,9))==sorted(methods)

def test_cache_bytes_accepts_dynamic_and_legacy_shapes():
    a=torch.zeros(1,1,2,3);b=torch.zeros(1,1,2,1)
    expected=a.numel()*a.element_size()+b.numel()*b.element_size()
    assert cache_bytes(((a,b),))==expected
    assert cache_bytes(SimpleNamespace(key_cache=[a],value_cache=[b]))==expected


def test_manual_generation_always_supplies_full_sequence_attention_mask():
    class FakeModel:
        def prepare_inputs_for_generation(self, input_ids, **kwargs):
            return {"input_ids": input_ids, **kwargs}

    input_ids=torch.tensor([[4,5,6]])
    prepared=prepare_generation_inputs(FakeModel(),input_ids,past_key_values=None)
    assert torch.equal(prepared["attention_mask"],torch.ones_like(input_ids))

    longer=torch.tensor([[4,5,6,7]])
    prepared=prepare_generation_inputs(FakeModel(),longer,past_key_values=object())
    assert torch.equal(prepared["attention_mask"],torch.ones_like(longer))


def test_cuda_uuid_is_converted_to_json_safe_text():
    class FakeCudaUuid:
        def __str__(self):
            return "GPU-deadbeef"

    value=gpu_uuid_string(SimpleNamespace(uuid=FakeCudaUuid()))
    assert value=="GPU-deadbeef"
    assert json.loads(json.dumps({"uuid":value}))["uuid"]==value

def test_time_bounded_system_grid_retains_thirty_repetitions():
    protocol=resolve_protocol("system")
    assert protocol.context_lengths==(4096,16384)
    assert len(protocol.methods)==5
    assert protocol.repetitions==30
    assert protocol.expected_records==600

def test_system_grid_rejects_missing_and_duplicate_rows():
    protocol=resolve_protocol("system",smoke=True)
    rows=[{"context_length":512,"method":method,"repetition":rep,"decode_tokens":8}
          for method in protocol.methods for rep in range(2)]
    assert validate_system_grid(rows,protocol)==10
    with pytest.raises(RuntimeError,match="incomplete"):
        validate_system_grid(rows[:-1],protocol)
    with pytest.raises(RuntimeError,match="duplicate"):
        validate_system_grid(rows+[rows[0]],protocol)

def test_calibration_protocol_is_allowed_to_use_short_measurement():
    validate_resolved_protocol(resolve_protocol("system",calibration=True))

def test_completed_system_trajectory_can_be_skipped_on_resume():
    rows=[{"context_length":4096,"method":"carvekv","repetition":0,"decode_tokens":128},
          {"context_length":4096,"method":"carvekv","repetition":0,"decode_tokens":512}]
    assert system_trajectory_complete(rows,4096,"carvekv",0,(128,512))
    assert not system_trajectory_complete(rows[:1],4096,"carvekv",0,(128,512))

def test_paired_summary_includes_wall_clock_and_kv_bytes(tmp_path):
    records=[]
    for method,offset in (("full_cache",0),("carvekv",1)):
        for repetition in (0,1):
            row={"method":method,"context_length":4096,"decode_tokens":128,"repetition":repetition}
            for metric in ("prefill_gpu_seconds","prefill_wall_seconds","decode_gpu_seconds",
                           "decode_wall_seconds","decode_tokens_per_second","end_to_end_gpu_seconds",
                           "end_to_end_wall_seconds","end_to_end_tokens_per_second",
                           "prefill_peak_allocated_bytes","decode_peak_allocated_bytes","kv_cache_bytes"):
                row[metric]=10+offset+repetition
            records.append(row)
    summarize(tmp_path,records,seed=1,protocol={})
    import json
    rows=json.loads((tmp_path/"summary.json").read_text(encoding="utf-8"))["rows"]
    paired={r["metric"] for r in rows if r["comparison"]=="paired_delta_vs_full_cache"}
    assert {"prefill_wall_seconds","decode_wall_seconds","end_to_end_wall_seconds","kv_cache_bytes"}<=paired
    latex=(tmp_path/"summary.tex").read_text(encoding="utf-8")
    assert "\\multicolumn" in latex
