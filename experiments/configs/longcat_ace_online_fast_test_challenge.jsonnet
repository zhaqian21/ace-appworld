local project_home_path = std.extVar("APPWORLD_PROJECT_PATH");
local experiment_prompts_path = project_home_path + "/experiments/prompts";
local experiment_playbooks_path = project_home_path + "/experiments/playbooks";

local model_config = {
    "name": "LongCat-2.5",
    "provider": "longcat",
    "temperature": 0,
    "seed": 100,
    "stop": null,
    "logprobs": false,
    "top_logprobs": null,
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "n": 1,
    "response_format": {"type": "text"},
    "retry_after_n_seconds": 5,
    "use_cache": false,
    "max_retries": 15,
};

{
    "type": "ace",
    "config": {
        "run_type": "ace-adaptation",
        "batch_size": 30,
        "curator_batch_size": 10,
        "curator_parallel": true,
        "reflector_parallel": true,
        "reflector_max_workers": 15,
        "curator_include_conversation": false,
        "curate_filter_mode": "errors_or_long",
        "curate_min_pass_steps": 12,
        "augmented_shuffling": false,
        "agent": {
            "type": "ace_adaptation_react",
            "generator_model_config": model_config,
            "reflector_model_config": model_config,
            "curator_model_config": model_config,
            "appworld_config": {
                "random_seed": 123,
            },
            "logger_config": {
                "color": false,
                "verbose": false,
            },
            "generator_prompt_file_path": experiment_prompts_path + "/appworld_react_generator_prompt.txt",
            "reflector_prompt_file_path": experiment_prompts_path + "/appworld_react_reflector_no_gt_prompt.txt",
            "curator_prompt_file_path": experiment_prompts_path + "/appworld_react_curator_prompt.txt",
            "initial_playbook_file_path": experiment_playbooks_path + "/appworld_initial_playbook.txt",
            "trained_playbook_file_path": experiment_playbooks_path + "/longcat_online_fast_test_challenge_playbook.txt",
            "ignore_multiple_calls": true,
            "max_steps": 40,
            "max_cost_overall": 1000,
            "max_cost_per_task": 10,
            "log_lm_calls": true,
        },
        "dataset": "test_challenge",
    }
}
