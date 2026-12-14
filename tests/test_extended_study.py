"""Algorithm checks use constructed examples; restart checks use real HighwayEnv trajectories."""  # Describe this operation for readers and help().

import copy  # Make copy available for this file's calculations and workflow.
import json  # Make json available for this file's calculations and workflow.
from pathlib import Path  # Make Path available for this file's calculations and workflow.
import numpy as np  # Make numpy available for this file's calculations and workflow.
import pytest  # Make pytest available for this file's calculations and workflow.
import torch  # Make torch available for this file's calculations and workflow.
from driving_rl.agents import quantile_huber_loss  # Make quantile_huber_loss available for this file's calculations and workflow.
from driving_rl.extended.settings import configuration, validate, MAIN  # Make configuration, validate, MAIN available for this file's calculations and workflow.
from driving_rl.extended.value import ValueLearner, ImplicitQuantileNetwork, choose_next_actions, quantile_loss  # Make ValueLearner, ImplicitQuantileNetwork, choose_next_actions, quantile_loss available for this file's calculations and workflow.
from driving_rl.extended.actor import advantages, clipped_policy_loss  # Make advantages, clipped_policy_loss available for this file's calculations and workflow.
from driving_rl.extended.training import train, read_checkpoint, load_policy  # Make train, read_checkpoint, load_policy available for this file's calculations and workflow.
from driving_rl.extended.confirmation import freeze, evaluate_protocol  # Make freeze, evaluate_protocol available for this file's calculations and workflow.


def short_config(name, steps=48):  # Define the short config operation used by this workflow.
    config = configuration(name, 4, steps)  # Set config to configuration applied to name, 4, steps.
    config.update({"batch_size": 8, "buffer_size": 64, "learning_starts": 8,  # Config.update applied to the named settings or measurements assembled below.
                   "quantiles": 8, "rollout_steps": 16, "target_interval": 8,  # Record 'quantiles' as 8.
                   "exploration_steps": 16, "eval_interval": 1000,  # Record 'exploration_steps' as 16.
                   "checkpoint_interval": steps, "eval_episodes": 1, "eval_densities": [1.0]})  # Record 'checkpoint_interval' as steps.
    return config  # Return config.


def test_double_selection_uses_online_and_target_values_are_separate():  # Define the test double selection uses online and target values are separate operation used by this workflow.
    online = torch.tensor([[[10.0], [1.0]], [[2.0], [9.0]]])  # Set online to 10.0, 1.0, 2.0, 9.0 as a numerical array/tensor for batch calculations.
    target = torch.tensor([[[1.0], [20.0]], [[30.0], [3.0]]])  # Set target to 1.0, 20.0, 30.0, 3.0 as a numerical array/tensor for batch calculations.
    assert choose_next_actions(online, target, True, 1).tolist() == [0, 1]  # Check that choose next actions applied to online, target, True, 1 as a list that can be saved in JSON equals 0, 1; fail this test if it is not true.
    assert choose_next_actions(online, target, False, 1).tolist() == [1, 0]  # Check that choose next actions applied to online, target, False, 1 as a list that can be saved in JSON equals 1, 0; fail this test if it is not true.
    rows = torch.arange(2)  # Set rows to consecutive integer positions up to 2.
    assert target[rows, choose_next_actions(online, target, True, 1)].flatten().tolist() == [1.0, 3.0]  # Check that the result of target[rows, choose next actions(online, target, True, 1)].flatten as a list that can be saved in JSON equals 1.0, 3.0; fail this test if it is not true.


def test_cautious_bootstrap_chooses_lower_tail_not_mean():  # Define the test cautious bootstrap chooses lower tail not mean operation used by this workflow.
    predictions = torch.tensor([[[-10.0, 10, 10, 10], [1.0, 1, 1, 1]]])  # Set predictions to -10.0, 10, 10, 10, 1.0, 1, 1, 1 as a numerical array/tensor for batch calculations.
    assert choose_next_actions(predictions, predictions, True, 1).item() == 0  # Check that choose next actions applied to predictions, predictions, True, 1 extracted as a plain scalar equals 0; fail this test if it is not true.
    assert choose_next_actions(predictions, predictions, True, 0.25).item() == 1  # Check that choose next actions applied to predictions, predictions, True, 0.25 extracted as a plain scalar equals 1; fail this test if it is not true.
    behavior_only = configuration("qr_behavior_only")  # Set behavior only to configuration applied to 'qr_behavior_only'.
    cautious = configuration("qr_cautious")  # Set cautious to configuration applied to 'qr_cautious'.
    assert behavior_only["behavior_alpha"] == cautious["behavior_alpha"] == 0.25  # Check that the entries of behavior only selected by 'behavior_alpha' equals the entries of cautious selected by 'behavior_alpha' equals 0.25; fail this test if it is not true.
    assert behavior_only["target_alpha"] == 1 and cautious["target_alpha"] == 0.25  # Check that the entries of behavior only selected by 'target_alpha' equals 1 and the entries of cautious selected by 'target_alpha' equals 0.25; fail this test if it is not true.


def test_sampled_quantile_loss_matches_fixed_qr_objective_and_gradient():  # Define the test sampled quantile loss matches fixed qr objective and gradient operation used by this workflow.
    prediction = torch.tensor([[0.1, 0.9], [-0.3, 1.2]], requires_grad=True)  # Set prediction to 0.1, 0.9, negative 0.3, 1.2 as a numerical array/tensor for batch calculations.
    target = torch.tensor([[1.5, -0.5], [0.7, 1.3]])  # Set target to 1.5, negative 0.5, 0.7, 1.3 as a numerical array/tensor for batch calculations.
    taus = torch.tensor([[0.25, 0.75], [0.25, 0.75]])  # Set the assigned quantile fractions to 0.25, 0.75, 0.25, 0.75 as a numerical array/tensor for batch calculations.
    actual = quantile_loss(prediction, target, taus)  # Set actual to quantile loss applied to prediction, target, the assigned quantile fractions.
    expected = quantile_huber_loss(prediction, target)  # Set expected to quantile huber loss applied to prediction, target.
    torch.testing.assert_close(actual, expected)  # Torch.testing.assert close applied to actual, expected.
    torch.testing.assert_close(torch.autograd.grad(actual, prediction)[0], torch.autograd.grad(expected, prediction)[0])  # Torch.testing.assert close applied to the entries of torch.autograd.grad applied to actual, prediction selected by 0, the entries of torch.autograd.grad applied to expected, prediction selected by 0.


def test_iqn_taus_change_predictions_and_gradients_reach_embedding():  # Define the test iqn taus change predictions and gradients reach embedding operation used by this workflow.
    torch.manual_seed(2)  # Torch.manual seed applied to 2.
    network = ImplicitQuantileNetwork(configuration("iqn_mean"))  # Set network to ImplicitQuantileNetwork applied to configuration applied to 'iqn_mean'.
    observations = torch.ones(2, 40)  # Set observations to torch.ones applied to 2, 40.
    taus = torch.tensor([[0.1, 0.5, 0.9], [0.1, 0.5, 0.9]])  # Set the assigned quantile fractions to 0.1, 0.5, 0.9, 0.1, 0.5, 0.9 as a numerical array/tensor for batch calculations.
    output = network(observations, taus)  # Set output to network applied to observations, the assigned quantile fractions.
    assert output.shape == (2, 5, 3)  # Check that output.shape equals 2, 5, 3; fail this test if it is not true.
    assert not torch.equal(output[:, :, 0], output[:, :, 2])  # Check that not torch.equal applied to the entries of output selected by (:, :, 0), the entries of output selected by (:, :, 2); fail this test if it is not true.
    output.sum().backward()  # The result of output.sum().backward.
    assert network.embedding.weight.grad.abs().sum() > 0  # Check that the result of network.embedding.weight.grad.abs().sum is above 0; fail this test if it is not true.
    learner = ValueLearner(configuration("iqn_cautious"))  # Set learner to ValueLearner applied to configuration applied to 'iqn_cautious'.
    torch.testing.assert_close(learner.scores(observations), learner.scores(observations), rtol=0, atol=0)  # Torch.testing.assert close applied to learner.scores applied to observations, learner.scores applied to observations.
    assert float(learner.grid(2, 0.25).max()) < 0.25  # Check that the result of learner.grid(2, 0.25).max as a floating-point value is below 0.25; fail this test if it is not true.
    assert float(learner.grid(2, 1).max()) > 0.9  # Check that the result of learner.grid(2, 1).max as a floating-point value is above 0.9; fail this test if it is not true.


def test_gae_bootstraps_cutoff_without_leaking_next_episode():  # Define the test gae bootstraps cutoff without leaking next episode operation used by this workflow.
    rewards = torch.tensor([1.0, 2.0])  # Set the observed rewards to 1.0, 2.0 as a numerical array/tensor for batch calculations.
    values = torch.tensor([0.5, 0.25])  # Set values to 0.5, 0.25 as a numerical array/tensor for batch calculations.
    next_values = torch.tensor([3.0, 99.0])  # Set next values to 3.0, 99.0 as a numerical array/tensor for batch calculations.
    terminals = torch.tensor([0.0, 1.0])  # Set terminals to 0.0, 1.0 as a numerical array/tensor for batch calculations.
    ended = torch.tensor([1.0, 1.0])  # Set ended to 1.0, 1.0 as a numerical array/tensor for batch calculations.
    advantage, returns = advantages(rewards, values, next_values, terminals, ended, 0.9, 0.95)  # Set advantage, returns to advantages applied to the observed rewards, values, next values, terminals, ended, 0.9, 0.95.
    torch.testing.assert_close(advantage, torch.tensor([3.2, 1.75]))  # Torch.testing.assert close applied to advantage, 3.2, 1.75 as a numerical array/tensor for batch calculations.
    torch.testing.assert_close(returns, torch.tensor([3.7, 2.0]))  # Torch.testing.assert close applied to returns, 3.7, 2.0 as a numerical array/tensor for batch calculations.
    linked, _ = advantages(rewards, values, next_values, terminals, torch.tensor([0.0, 1.0]), 0.9, 0.95)  # A non-ending row should include its successor's advantage.
    assert linked[0] > advantage[0]  # Check that the entries of linked selected by 0 is above the entries of advantage selected by 0; fail this test if it is not true.


def test_ppo_clip_stops_rewarding_an_oversized_positive_change():  # Define the test ppo clip stops rewarding an oversized positive change operation used by this workflow.
    old = torch.log(torch.tensor([0.25]))  # Set old to torch.log applied to 0.25 as a numerical array/tensor for batch calculations.
    current = torch.log(torch.tensor([0.5], requires_grad=True))  # Set current to torch.log applied to 0.5 as a numerical array/tensor for batch calculations.
    loss = clipped_policy_loss(current, old, torch.tensor([1.0]), 0.2)  # Set loss to clipped policy loss applied to current, old, 1.0 as a numerical array/tensor for batch calculations, 0.2.
    torch.testing.assert_close(loss, torch.tensor(-1.2))  # Torch.testing.assert close applied to loss, negative 1.2 as a numerical array/tensor for batch calculations.
    assert torch.autograd.grad(loss, current)[0].item() == 0  # A positive advantage with a doubled probability is clipped at 1.2, not 2.
    negative = clipped_policy_loss(current.detach(), old, torch.tensor([-1.0]), 0.2)  # Set negative to clipped policy loss applied to the result of current.detach, old, negative 1.0 as a numerical array/tensor for batch calculations, 0.2.
    torch.testing.assert_close(negative, torch.tensor(2.0))  # Torch.testing.assert close applied to negative, 2.0 as a numerical array/tensor for batch calculations.


@pytest.mark.parametrize("name", ["dqn", "ddqn", "qr_cautious", "iqn_cautious", "a2c", "ppo"])  # Include pytest.mark.parametrize applied to 'name', the listed settings or measurements in their recorded order in the surrounding operation.
def test_full_resume_matches_uninterrupted_weights_actions_and_replay(tmp_path, name):  # Define the test full resume matches uninterrupted weights actions and replay operation used by this workflow.
    config = short_config(name)  # Set config to short config applied to name.
    uninterrupted = train(config, tmp_path / "whole")  # Set uninterrupted to train applied to config, the path to 'whole' inside tmp path.
    paused = train(config, tmp_path / "split", stop_at=17)  # Set paused to train applied to config, the path to 'split' inside tmp path.
    assert paused["step"] == 17  # Check that the entries of paused selected by 'step' equals 17; fail this test if it is not true.
    if name in ("a2c", "ppo"):  # Use this branch when name belongs to 'a2c', 'ppo'.
        assert len(paused["rollout"]) == 1  # Check that the number of entries in the entries of paused selected by 'rollout' equals 1; fail this test if it is not true.
    continued = train(config, tmp_path / "split", resume=True)  # Set continued to train applied to config, the path to 'split' inside tmp path.
    left = read_checkpoint(tmp_path / "whole/resume.pt")  # Set left to read checkpoint applied to the path to 'whole/resume.pt' inside tmp path.
    right = read_checkpoint(tmp_path / "split/resume.pt")  # Set right to read checkpoint applied to the path to 'split/resume.pt' inside tmp path.
    for key, tensor in left["learner"]["online"].items():  # Process each key, tensor from the result of left['learner']['online'].items.
        torch.testing.assert_close(tensor, right["learner"]["online"][key], rtol=0, atol=0)  # Torch.testing.assert close applied to tensor, the entries of the entries of the entries of right selected by 'learner' selected by 'online' selected by key.
    np.testing.assert_array_equal(uninterrupted["observation"], continued["observation"])  # Np.testing.assert array equal applied to the entries of uninterrupted selected by 'observation', the entries of continued selected by 'observation'.
    assert uninterrupted["training"] == continued["training"]  # Check that the entries of uninterrupted selected by 'training' equals the entries of continued selected by 'training'; fail this test if it is not true.
    assert uninterrupted["updates"] == continued["updates"]  # Check that the entries of uninterrupted selected by 'updates' equals the entries of continued selected by 'updates'; fail this test if it is not true.
    assert uninterrupted["evaluations"] == continued["evaluations"]  # Check that the entries of uninterrupted selected by 'evaluations' equals the entries of continued selected by 'evaluations'; fail this test if it is not true.
    assert left["training"]["updates_count"] > 0  # Check that the entries of the entries of left selected by 'training' selected by 'updates_count' is above 0; fail this test if it is not true.
    for first, second in zip(uninterrupted["replay"].items, continued["replay"].items):  # Process each first, second from matching entries grouped across uninterrupted['replay'].items, continued['replay'].items.
        for a, b in zip(first, second):  # Process each a, b from matching entries grouped across first, second.
            np.testing.assert_array_equal(a, b)  # Np.testing.assert array equal applied to a, b.
    assert len(uninterrupted["replay"]) == len(continued["replay"])  # Check that the number of entries in the entries of uninterrupted selected by 'replay' equals the number of entries in the entries of continued selected by 'replay'; fail this test if it is not true.


def test_resume_refuses_changed_settings_and_overwriting(tmp_path):  # Define the test resume refuses changed settings and overwriting operation used by this workflow.
    config = short_config("ddqn", 16)  # Set config to short config applied to 'ddqn', 16.
    train(config, tmp_path / "run", stop_at=8)  # Train applied to config, the path to 'run' inside tmp path.
    changed = dict(config, gamma=0.5)  # Set changed to dict applied to config.
    with pytest.raises(ValueError, match="Only increasing"):  # Keep this temporary context active during the enclosed work, then clean it up.
        train(changed, tmp_path / "run", resume=True)  # Train applied to changed, the path to 'run' inside tmp path.
    with pytest.raises(ValueError, match="Refusing"):  # Keep this temporary context active during the enclosed work, then clean it up.
        train(config, tmp_path / "run")  # Train applied to config, the path to 'run' inside tmp path.


def test_new_study_preserves_original_environment_and_density_controls():  # Define the test new study preserves original environment and density controls operation used by this workflow.
    assert configuration("ddqn_fixed")["densities"] == [1.0]  # Check that the entries of configuration applied to 'ddqn_fixed' selected by 'densities' equals 1.0; fail this test if it is not true.
    assert configuration("qr_cautious")["densities"] == [1.0, 1.5, 2.0]  # Check that the entries of configuration applied to 'qr_cautious' selected by 'densities' equals 1.0, 1.5, 2.0; fail this test if it is not true.
    for name in MAIN:  # Process each name from MAIN.
        config = configuration(name)  # Set config to configuration applied to name.
        assert config["gamma"] == 0.9 and config["observation_dim"] == 40 and config["n_actions"] == 5  # Check that the entries of config selected by 'gamma' equals 0.9 and the entries of config selected by 'observation_dim' equals 40 and the entries of config selected by 'n_actions' equals 5; fail this test if it is not true.
        assert config["reward_collision"] == -2 and config["reward_speed"] == 0.4  # Check that the entries of config selected by 'reward_collision' equals negative 2 and the entries of config selected by 'reward_speed' equals 0.4; fail this test if it is not true.
    with pytest.raises(ValueError):  # Keep this temporary context active during the enclosed work, then clean it up.
        validate(dict(configuration("ddqn"), gamma=float("nan")))  # Validate applied to dict applied to configuration applied to 'ddqn'.
    with pytest.raises(ValueError):  # Keep this temporary context active during the enclosed work, then clean it up.
        validate(dict(configuration("ddqn"), eval_seed_start=20500))  # Validate applied to dict applied to configuration applied to 'ddqn'.


def test_frozen_evaluation_reserves_seeds_and_rejects_changed_checkpoint(tmp_path, monkeypatch):  # Test protocol integrity with synthetic outcomes; never expose fresh highway scenarios in a software test.
    config = short_config("ddqn", 16)  # Set config to short config applied to 'ddqn', 16.
    config["seed"] = 0  # Set the entries of config selected by 'seed' to 0.
    train(config, tmp_path / "models/ddqn_seed0")  # Train applied to config, the path to 'models/ddqn_seed0' inside tmp path.
    registry = tmp_path / "usage.json"  # Set registry to the path to 'usage.json' inside tmp path.
    registry.write_text(json.dumps({"next_untouched_confirmation_seed": 20500}))  # Registry.write text applied to json.dumps applied to the named settings or measurements assembled below.
    protocol = tmp_path / "frozen.json"  # Set protocol to the path to 'frozen.json' inside tmp path.
    freeze(tmp_path / "models", protocol, ["ddqn"], [0], [16], 20500, 1, registry)  # Freeze applied to the path to 'models' inside tmp path, protocol, 'ddqn', 0, 16, 20500, 1, registry.
    assert json.loads(registry.read_text())["next_untouched_confirmation_seed"] == 20501  # Check that the entries of json.loads applied to the result of registry.read text selected by 'next_untouched_confirmation_seed' equals 20501; fail this test if it is not true.
    def synthetic_evaluation(learner, densities, seed_start, episodes, alpha, cap):  # Supply predictable rows to exercise the frozen pipeline without running protected scenarios.
        return [{"density": d, "seed": s, "return": 1.0, "length": 30, "crashed": 0, "mean_speed_m_s": 25.0, "distance_m": 750.0} for d in densities for s in range(seed_start, seed_start + episodes)]  # Return fabricated measurements for each required case.
    monkeypatch.setattr("driving_rl.extended.confirmation.evaluate", synthetic_evaluation)  # Keep confirmation seed IDs as metadata rather than simulator inputs during this test.
    result = evaluate_protocol(protocol, tmp_path / "evaluation")  # Set result to evaluate protocol applied to protocol, the path to 'evaluation' inside tmp path.
    assert result["primary"]["status"] == "unavailable"  # Check that the entries of the entries of result selected by 'primary' selected by 'status' equals 'unavailable'; fail this test if it is not true.
    original = protocol.read_text()  # Set original to the result of protocol.read text.
    changed = json.loads(original)  # Set changed to json.loads applied to original.
    changed["episodes"] = 2  # Set the entries of changed selected by 'episodes' to 2.
    protocol.write_text(json.dumps(changed))  # Protocol.write text applied to json.dumps applied to changed.
    with pytest.raises(ValueError, match="changed or is not sealed"):  # Keep this temporary context active during the enclosed work, then clean it up.
        evaluate_protocol(protocol, tmp_path / "evaluation")  # Evaluate protocol applied to protocol, the path to 'evaluation' inside tmp path.
    protocol.write_text(original)  # Protocol.write text applied to original.
    checkpoint = tmp_path / "models/ddqn_seed0/checkpoint_16.pt"  # Set checkpoint to the path to 'models/ddqn_seed0/checkpoint_16.pt' inside tmp path.
    checkpoint.write_bytes(checkpoint.read_bytes() + b"changed")  # Checkpoint.write bytes applied to (the result of checkpoint.read bytes plus b'changed').
    with pytest.raises(ValueError, match="checkpoint changed"):  # Keep this temporary context active during the enclosed work, then clean it up.
        evaluate_protocol(protocol, tmp_path / "evaluation")  # Evaluate protocol applied to protocol, the path to 'evaluation' inside tmp path.
