"""Synthetic confirmation data test the analysis; development scenarios test recording."""  # Separate software-fixture outcomes from actual development driving examples.

import json  # Read sealed protocols and numerical results for integrity checks.
import numpy as np  # Compare recorded scores numerically.
import torch  # Construct small untrained fixtures without launching training.
from driving_rl.extended.settings import configuration  # Build the same settings as the CLI experiments.
from driving_rl.extended.training import make_learner, source_manifest  # Reuse the actual model construction and executable fingerprints.
from driving_rl.extended.confirmation import freeze, evaluate_protocol  # Exercise the complete locked-evaluation pipeline.
from driving_rl.extended.recording import record  # Verify saved decisions from a real development rollout.


def fixture_checkpoint(path, name, seed=0, steps=8):  # Create an explicitly untrained software fixture, not a claimed training result.
    config = configuration(name, seed, steps)  # Select the requested network and decision rule.
    learner = make_learner(config)  # Initialize the small neural network once.
    path.parent.mkdir(parents=True, exist_ok=True)  # Make a temporary model folder for this test.
    torch.save({"format": "extended-driving-v1", "step": steps, "config": config, "learner": learner.state(), "sources": source_manifest(), "resumable": False}, path)  # Give the inference loader the same schema as a lightweight checkpoint.
    return learner  # Keep the exact fixture available to compare its recorded predictions.


def test_primary_comparison_pipeline_uses_paired_synthetic_outcomes(tmp_path, monkeypatch):  # Test both the numerical primary decision and generated comparison page without touching real confirmation scenarios.
    for name in ["ddqn", "qr_cautious"]:  # Supply the primary learned policy and its reference group.
        for seed in [0, 1, 2]:  # Keep three model identities so pairing is exercised across seeds.
            fixture_checkpoint(tmp_path / "models" / f"{name}_seed{seed}" / "checkpoint_8.pt", name, seed)  # Create untrained fixtures solely for pipeline testing.
    def fake(learner, densities, seed_start, episodes, alpha, cap):  # Fabricate known outcomes; seed IDs are never passed to a highway simulator.
        crashed = int(learner.config["name"] == "ddqn")  # Set a known policy contrast of zero minus one collision.
        return [{"density": d, "seed": s, "return": 2.0, "length": 30, "crashed": crashed, "mean_speed_m_s": 24.0, "distance_m": 720.0} for d in densities for s in range(seed_start, seed_start + episodes)]  # Give each synthetic scenario the same speed and an analytically known collision difference.
    monkeypatch.setattr("driving_rl.extended.confirmation.evaluate", fake)  # Prevent this test from exposing any fresh driving scenarios.
    registry = tmp_path / "usage.json"  # Use an isolated reservation register, not the scientific study's register.
    registry.write_text(json.dumps({"next_untouched_confirmation_seed": 30000}))  # Start a purely synthetic seed-ID range.
    protocol = tmp_path / "protocol.json"  # Keep this test's frozen design separate from real studies.
    freeze(tmp_path / "models", protocol, ["ddqn", "qr_cautious"], [0, 1, 2], [8], 30000, 4, registry)  # Seal fixture identities before producing fabricated outcomes.
    result = evaluate_protocol(protocol, tmp_path / "comparison")  # Run caching, summaries, paired bootstrap, and page generation together.
    assert result["primary"]["crashed"]["mean_difference"] == -1  # The result must match the constructed zero-minus-one contrast.
    assert result["primary"]["mean_speed_m_s"]["mean_difference"] == 0  # Identical fabricated speeds must produce no speed difference.
    assert result["primary"]["criterion_met"]  # The frozen decision rule recognizes a wholly negative synthetic interval.
    assert (tmp_path / "comparison/index.html").exists()  # Numerical analysis also produces the promised comparison report.
    assert result["secondary_paired_contrasts"]  # Retain secondary contrasts with their exploratory interpretation.


def test_iqn_recording_scores_match_the_saved_network(tmp_path):  # Check explanations against an actual development rollout, not an invented action sequence.
    checkpoint = tmp_path / "fixture.pt"  # Store an untrained IQN fixture in this test's private folder.
    learner = fixture_checkpoint(checkpoint, "iqn_cautious")  # Keep the original weights for an independent score calculation.
    recording = record(checkpoint, tmp_path / "recording", scenario=18002)  # Record only a designated development scenario.
    for state in recording["states"][:-1]:  # Terminal frames deliberately have no issued action to inspect.
        inputs = np.asarray(state["observation"], dtype=np.float32).reshape(-1)  # Recover precisely the 40 inputs saved before this action.
        assert state["proposed"] == learner.act(inputs)  # The displayed proposal must be what the saved cautious IQN would choose.
        expected = learner.scores(torch.tensor(inputs).unsqueeze(0))[0].numpy()  # Compute the deterministic midpoint-grid scores independently.
        np.testing.assert_allclose(state["scores"], expected, rtol=0, atol=0)  # Do not silently alter values for presentation.
        assert np.asarray(state["quantiles"]).shape == (5, 32)  # Keep each action's full return curve available for inspection.
    assert recording["states"][-1]["action"] is None  # Do not invent a decision after the episode ends.
    assert (tmp_path / "recording/driving.gif").exists()  # Produce an actual saved playback alongside the numerical explanation.
