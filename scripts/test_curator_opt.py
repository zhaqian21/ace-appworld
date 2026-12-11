"""0-token unit tests for backward-compatible Phase-2 Curator & Reflector optimizations."""

import json
import random
import time
from pathlib import Path

from appworld_experiments.code.ace.adaptation_react_parallel import (
    BatchTaskResult,
    ParallelReActStarAgent,
    _messages_have_execution_error,
)

ROOT = Path(r"d:\调研\ace-appworld")
CURATOR_PROMPT = (ROOT / "experiments/prompts/appworld_react_curator_prompt.txt").read_text(encoding="utf-8")
REFLECTOR_PROMPT = (ROOT / "experiments/prompts/appworld_react_reflector_no_gt_prompt.txt").read_text(encoding="utf-8")


class MockLM:
    def __init__(self, role: str, latency: float = 0.0, response_fn=None):
        self.role = role
        self.latency = latency
        self.response_fn = response_fn
        self.calls: list[dict] = []

    def generate(self, messages, extra_log_fields=None):
        if self.latency > 0:
            time.sleep(self.latency + random.uniform(0, 0.03))
        content = messages[0]["content"]
        self.calls.append({"content": content, "extra": extra_log_fields})
        if self.response_fn:
            return {"content": self.response_fn(content)}
        return {"content": json.dumps({"reasoning": "ok", "operations": []})}


def make_agent(**overrides) -> ParallelReActStarAgent:
    agent = object.__new__(ParallelReActStarAgent)
    agent.playbook = "## STRATEGIES AND HARD RULES\n[rule-00001] Always paginate.\n"
    agent.next_global_id = 2
    agent.trained_playbook_file_path = None
    agent.use_reflector = True
    agent.curator_prompt = CURATOR_PROMPT
    agent.reflector_prompt = REFLECTOR_PROMPT
    agent.curator_batch_size = overrides.get("curator_batch_size", None)
    agent.augmented_shuffling_factor = 1
    agent.curator_parallel = overrides.get("curator_parallel", True)
    agent.curator_max_workers = overrides.get("curator_max_workers", None)
    agent.use_bulletpoint_analyzer = False
    agent.bulletpoint_analyzer_threshold = 0.90
    agent.bulletpoint_analyzer = None
    agent.curator_include_conversation = overrides.get("curator_include_conversation", True)
    agent.reflector_parallel = overrides.get("reflector_parallel", False)
    agent.reflector_max_workers = overrides.get("reflector_max_workers", None)
    agent.curate_filter_mode = overrides.get("curate_filter_mode", "all")
    agent.curate_min_pass_steps = overrides.get("curate_min_pass_steps", 12)
    agent.reflector_model = overrides.get("reflector_model", MockLM("reflector"))
    agent.curator_model = overrides.get("curator_model", MockLM("curator"))
    return agent


def make_sample(task_id: str, success: bool, steps: int, completed: bool, has_err: bool, payload_kb: int = 20) -> BatchTaskResult:
    big_obs = ("{'items': [" + ", ".join(f"'row_{i}'" for i in range(payload_kb * 40)) + "]}")
    msgs = [
        {"role": "assistant", "content": f"print('working on {task_id}')"},
        {"role": "user", "content": ("Traceback (most recent call last): KeyError\n" if has_err else "") + big_obs},
    ]
    return BatchTaskResult(
        task_id=task_id,
        task_success=success,
        should_curate=True,
        trimmed_messages=msgs,
        question_context=f"Solve task {task_id}",
        num_steps=steps,
        completed_task=completed,
        has_execution_error=_messages_have_execution_error(msgs),
    )


def test_backward_compatibility_and_guidebook_only():
    samples = [make_sample(f"t{i}", False, 15, True, True, payload_kb=40) for i in range(4)]

    # Legacy mode (defaults)
    ref_legacy = MockLM("reflector", response_fn=lambda c: "Distilled insight for sample.")
    cur_legacy = MockLM("curator")
    a_legacy = make_agent(reflector_model=ref_legacy, curator_model=cur_legacy)
    a_legacy._batch_curator_call(samples, generator_batch_size=4)
    assert len(cur_legacy.calls) == 1
    legacy_prompt = cur_legacy.calls[0]["content"]
    assert "=== FULL CONVERSATION HISTORY (multiple tasks) ===" in legacy_prompt
    assert "See full conversation history below" in legacy_prompt

    # Guidebook-only mode
    ref_fast = MockLM("reflector", response_fn=lambda c: "Distilled insight for sample.")
    cur_fast = MockLM("curator")
    a_fast = make_agent(
        curator_include_conversation=False,
        reflector_model=ref_fast,
        curator_model=cur_fast,
    )
    a_fast._batch_curator_call(samples, generator_batch_size=4)
    assert len(cur_fast.calls) == 1
    fast_prompt = cur_fast.calls[0]["content"]
    assert "=== FULL CONVERSATION HISTORY (multiple tasks) ===" not in fast_prompt
    assert "Summarized in Current Reflections below" in fast_prompt
    assert "Distilled insight for sample." in fast_prompt

    reduction = 1.0 - (len(fast_prompt) / len(legacy_prompt))
    print(f"[PASS] test_backward_compatibility_and_guidebook_only: prompt chars {len(legacy_prompt):,} -> {len(fast_prompt):,} ({reduction*100:.1f}% reduction)")
    assert reduction > 0.90, f"Expected >90% reduction, got {reduction*100:.1f}%"


def test_parallel_reflector_ordering_and_speedup():
    samples = [make_sample(f"task_{i}", False, 10, True, True, payload_kb=1) for i in range(8)]

    def ref_resp(content: str) -> str:
        for i in range(8):
            if f"working on task_{i}" in content:
                return f"REFLECTION_FOR_TASK_{i}"
        return "UNKNOWN"

    # Serial
    cur_s = MockLM("curator")
    a_s = make_agent(
        curator_include_conversation=False,
        reflector_parallel=False,
        reflector_model=MockLM("reflector", latency=0.10, response_fn=ref_resp),
        curator_model=cur_s,
    )
    t0 = time.perf_counter()
    a_s._batch_curator_call(samples, generator_batch_size=8)
    t_serial = time.perf_counter() - t0

    # Parallel
    cur_p = MockLM("curator")
    a_p = make_agent(
        curator_include_conversation=False,
        reflector_parallel=True,
        reflector_max_workers=8,
        reflector_model=MockLM("reflector", latency=0.10, response_fn=ref_resp),
        curator_model=cur_p,
    )
    t1 = time.perf_counter()
    a_p._batch_curator_call(samples, generator_batch_size=8)
    t_parallel = time.perf_counter() - t1

    assert cur_s.calls[0]["content"] == cur_p.calls[0]["content"], "Parallel reflector output order diverged!"
    speedup = t_serial / max(t_parallel, 1e-6)
    print(f"[PASS] test_parallel_reflector_ordering_and_speedup: {t_serial:.2f}s -> {t_parallel:.2f}s ({speedup:.1f}x speedup, bit-identical prompt)")
    assert speedup > 3.0


def test_trajectory_filters():
    # 0: clean short pass | 1: long clean pass | 2: short pass with error | 3: fail short | 4: uncompleted clean
    samples = [
        make_sample("clean_short_pass", True, 4, True, False, payload_kb=1),
        make_sample("long_clean_pass", True, 15, True, False, payload_kb=1),
        make_sample("err_short_pass", True, 5, True, True, payload_kb=1),
        make_sample("fail_short", False, 6, True, False, payload_kb=1),
        make_sample("incomplete_clean", False, 8, False, False, payload_kb=1),
    ]

    # mode="all": keeps all 5
    a_all = make_agent(curate_filter_mode="all")
    assert [r.task_id for r in samples if a_all._should_keep_for_curation(r)] == [
        "clean_short_pass", "long_clean_pass", "err_short_pass", "fail_short", "incomplete_clean"
    ]

    # mode="fail_or_long" (min=12): skips clean_short_pass & err_short_pass
    a_fl = make_agent(curate_filter_mode="fail_or_long", curate_min_pass_steps=12)
    assert [r.task_id for r in samples if a_fl._should_keep_for_curation(r)] == [
        "long_clean_pass", "fail_short", "incomplete_clean"
    ]

    # mode="errors_or_long" (min=12, zero GT): skips clean_short_pass & fail_short (no error, completed, short)
    a_el = make_agent(curate_filter_mode="errors_or_long", curate_min_pass_steps=12)
    assert [r.task_id for r in samples if a_el._should_keep_for_curation(r)] == [
        "long_clean_pass", "err_short_pass", "incomplete_clean"
    ]

    # Edge case: 0 tasks kept -> skips Curator cleanly without calling LLM
    cur_zero = MockLM("curator")
    a_zero = make_agent(curate_filter_mode="errors_or_long", curate_min_pass_steps=12, curator_model=cur_zero)
    a_zero._batch_curator_call([samples[0]], generator_batch_size=1)
    assert len(cur_zero.calls) == 0
    print("[PASS] test_trajectory_filters: all / fail_or_long / errors_or_long / zero-kept edge case verified")


def test_jsonnet_configs_load():
    import _jsonnet
    for cfg_name in [
        "gpt6_luna_ace_online_test_normal.jsonnet",
        "longcat_ace_online_fast_test_challenge.jsonnet",
    ]:
        p = ROOT / "experiments/configs" / cfg_name
        data = json.loads(
            _jsonnet.evaluate_snippet(
                cfg_name,
                p.read_text(encoding="utf-8"),
                ext_vars={"APPWORLD_PROJECT_PATH": "d:/调研/ace-appworld"},
            )
        )
        assert data["config"]["run_type"] == "ace-adaptation"
    print("[PASS] test_jsonnet_configs_load: legacy and fast jsonnet configs parse cleanly")


if __name__ == "__main__":
    test_backward_compatibility_and_guidebook_only()
    test_parallel_reflector_ordering_and_speedup()
    test_trajectory_filters()
    test_jsonnet_configs_load()
    print("\nALL CURATOR OPTIMIZATION UNIT TESTS PASSED!")
