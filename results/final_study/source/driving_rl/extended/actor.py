"""A categorical actor, scalar critic, GAE, A2C, and clipped PPO."""  # Describe this operation for readers and help().

import numpy as np  # Make numpy available for this file's calculations and workflow.
import torch  # Make torch available for this file's calculations and workflow.
import os  # Read the execution backend chosen by the cloud benchmark.
DEVICE = torch.device(os.environ.get('DRIVING_DEVICE', 'cpu'))  # Use CPU or CUDA explicitly, without changing the driving MDP.
from torch import nn  # Make nn available for this file's calculations and workflow.
from torch.nn import functional as F  # Make functional available for this file's calculations and workflow.
from torch.distributions import Categorical  # Make Categorical available for this file's calculations and workflow.


def advantages(rewards, values, next_values, terminated, ended, gamma, lam):  # Bootstrap time cutoffs but never carry an advantage across an episode reset.
    """Bootstrap time cutoffs but never carry an advantage across an episode reset."""  # Describe this operation for readers and help().
    result = torch.zeros_like(rewards)  # Allocate one advantage estimate per rollout transition.
    carry = 0.0  # There is no observed future advantage beyond the rollout; the last TD residual still includes its next-state value.
    for index in range(len(rewards) - 1, -1, -1):  # Work backward so each transition can include discounted advantage information from its successor.
        delta = rewards[index] + gamma * (1 - terminated[index]) * next_values[index] - values[index]  # A cutoff keeps V(final observation); a true terminal masks it out.
        carry = delta + gamma * lam * (1 - ended[index]) * carry  # Both endings stop the recursive trace: the next row may be a different episode.
        result[index] = carry  # Store this transition's accumulated GAE advantage estimate.
    return result, result + values  # Return advantages for the actor and value-plus-advantage return targets for fitting the critic.


def clipped_policy_loss(log_probabilities, old_log_probabilities, advantage, clip_ratio):  # Do not reward a policy change beyond PPO's clipped improvement bound.
    """Do not reward a policy change beyond PPO's clipped improvement bound."""  # Describe this operation for readers and help().
    ratio = torch.exp(log_probabilities - old_log_probabilities)  # Convert the difference of log probabilities into new action probability divided by its rollout-time probability.
    ordinary = ratio * advantage  # Estimate the policy improvement without limiting how far action probability can change.
    clipped = torch.clamp(ratio, 1 - clip_ratio, 1 + clip_ratio) * advantage  # Build the alternative objective with probability ratios clipped to [0.8,1.2] at the default setting.
    return -torch.minimum(ordinary, clipped).mean()  # Minimize the negative of PPO's conservative improvement estimate; clipping removes the incentive for some oversized changes.


class ActorCritic(nn.Module):  # Group the state and operations for ActorCritic.
    """Share traffic features, then predict maneuver logits and one state value."""  # Describe this operation for readers and help().

    def __init__(self, hidden):  # Define the init operation used by this workflow.
        super().__init__()  # Initialize nn.Module bookkeeping so PyTorch tracks the network layers and trainable weights.
        self.features = nn.Sequential(nn.Linear(40, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())  # Set this learner's features to nn.Sequential applied to nn.Linear applied to 40, hidden, the result of nn.ReLU, nn.Linear applied to hidden, hidden, the result of nn.ReLU.
        self.actor = nn.Linear(hidden, 5)  # Produce five unnormalized action preferences, which Categorical converts into maneuver probabilities.
        self.critic = nn.Linear(hidden, 1)  # Predict one expected discounted return for the current observation; this critic is not distributional.

    def forward(self, observations):  # Define the forward operation used by this workflow.
        features = self.features(observations)  # Set features to this learner's features applied to observations.
        return Categorical(logits=self.actor(features)), self.critic(features).squeeze(-1)  # Return a five-action probability distribution and [B] state values; squeeze removes only the critic's size-1 output axis.


class PolicyLearner:  # Group the state and operations for PolicyLearner.
    """Collect on-policy rollouts; reuse them only for the configured update epochs."""  # Describe this operation for readers and help().

    def __init__(self, config):  # Define the init operation used by this workflow.
        self.config = config  # Set this learner's config to config.
        self.online = ActorCritic(config["hidden"])  # Set this learner's online to ActorCritic applied to the entries of config selected by 'hidden'.
        self.online.to(DEVICE)  # Put the trainable network on the selected CPU or GPU before creating Adam.
        if hasattr(self, 'target'): self.target.to(DEVICE)  # Keep bootstrap predictions on the same device.
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config["learning_rate"])  # Set this learner's optimizer to torch.optim.Adam applied to the result of this learner's online.parameters.

    @torch.no_grad()  # Make action selection inference-only: do not build a gradient graph when this method runs.
    def decision(self, observation, stochastic=True):  # Define the decision operation used by this workflow.
        inputs = torch.as_tensor(np.asarray(observation), dtype=torch.float32, device=DEVICE).reshape(1, 40)  # Set inputs to torch.as tensor(np.asarray(observation), dtype=torch.float32).reshape applied to 1, 40.
        distribution, value = self.online(inputs)  # Read maneuver probabilities and the scalar state-value estimate from the actor-critic network.
        action = distribution.sample() if stochastic else distribution.logits.argmax(dim=1)  # Sample actions during on-policy training; choose the highest-probability maneuver for deterministic evaluation.
        return int(action.item()), float(distribution.log_prob(action).item()), float(value.item())  # Save the chosen action, its rollout-time log probability, and its value estimate for later policy and advantage calculations.

    def act(self, observation, alpha=None, training=False):  # Define the act operation used by this workflow.
        return self.decision(observation, stochastic=training)[0]  # Return the entries of this learner's decision applied to the currently observed traffic features selected by 0.

    @torch.no_grad()  # Make action selection inference-only: do not build a gradient graph when this method runs.
    def value(self, observation):  # Define the value operation used by this workflow.
        inputs = torch.as_tensor(np.asarray(observation), dtype=torch.float32, device=DEVICE).reshape(1, 40)  # Set inputs to torch.as tensor(np.asarray(observation), dtype=torch.float32).reshape applied to 1, 40.
        return float(self.online(inputs)[1].item())  # Return V(observation) for bootstrapping the critic, including at a recording cutoff before the environment resets.

    def update(self, rollout):  # Define the update operation used by this workflow.
        inputs = torch.as_tensor(np.array([row["observation"] for row in rollout]), dtype=torch.float32, device=DEVICE)  # Set inputs to the entries of row selected by 'observation' for each row in rollout as a numerical array/tensor for batch calculations as a numerical array/tensor for batch calculations.
        actions = torch.tensor([row["action"] for row in rollout], device=DEVICE)  # Set the recorded action indices to the entries of row selected by 'action' for each row in rollout as a numerical array/tensor for batch calculations.
        old_log = torch.tensor([row["log_probability"] for row in rollout], device=DEVICE)  # Keep the policy probabilities that actually generated this rollout; PPO ratios must compare against these fixed values.
        values = torch.tensor([row["value"] for row in rollout], device=DEVICE)  # Keep rollout-time critic estimates fixed while constructing advantages and value targets.
        rewards = torch.tensor([row["reward"] for row in rollout], device=DEVICE)  # Set the observed rewards to the entries of row selected by 'reward' for each row in rollout as a numerical array/tensor for batch calculations.
        next_values = torch.tensor([row["next_value"] for row in rollout], device=DEVICE)  # Set next values to the entries of row selected by 'next_value' for each row in rollout as a numerical array/tensor for batch calculations.
        terminated = torch.tensor([float(row["terminated"]) for row in rollout], device=DEVICE)  # Set the true-terminal flags to the entries of row selected by 'terminated' as a floating-point value for each row in rollout as a numerical array/tensor for batch calculations.
        ended = torch.tensor([float(row["ended"]) for row in rollout], device=DEVICE)  # Set ended to the entries of row selected by 'ended' as a floating-point value for each row in rollout as a numerical array/tensor for batch calculations.
        advantage, returns = advantages(rewards, values, next_values, terminated, ended, self.config["gamma"], self.config["gae_lambda"])  # Set advantage, returns to advantages applied to the observed rewards, values, next values, the true-terminal flags, ended, the entries of this learner's config selected by 'gamma', the entries of this learner's config selected by 'gae_lambda'.
        normalized = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)  # Center and scale actor advantages to stabilize gradient magnitudes; do not normalize critic return targets.
        epochs = self.config["ppo_epochs"] if self.config["algorithm"] == "ppo" else 1  # PPO revisits this rollout for four epochs by default; A2C takes one update using the full rollout.
        metrics = []  # Set metrics to .
        for epoch in range(epochs):  # Process each epoch from range applied to epochs.
            order = torch.randperm(len(rollout), device=DEVICE) if self.config["algorithm"] == "ppo" else torch.arange(len(rollout), device=DEVICE)  # Set order to torch.randperm applied to the number of entries in rollout when the entries of this learner's config selected by 'algorithm' equals 'ppo', otherwise consecutive integer positions up to the number of entries in rollout.
            size = self.config["batch_size"] if self.config["algorithm"] == "ppo" else len(rollout)  # Set size to the entries of this learner's config selected by 'batch_size' when the entries of this learner's config selected by 'algorithm' equals 'ppo', otherwise the number of entries in rollout.
            for start in range(0, len(rollout), size):  # Process each start from range applied to 0, the number of entries in rollout, size.
                rows = order[start:start + size]  # Set rows to the entries of order selected by start:start + size.
                distribution, prediction = self.online(inputs[rows])  # Set distribution, prediction to the online network's return predictions for the entries of inputs selected by rows.
                log_probabilities = distribution.log_prob(actions[rows])  # Measure the current policy's log probability of each action actually sampled during rollout collection.
                if self.config["algorithm"] == "ppo":  # Use this branch when the entries of this learner's config selected by 'algorithm' equals 'ppo'.
                    policy_loss = clipped_policy_loss(log_probabilities, old_log[rows], normalized[rows], self.config["clip_ratio"])  # Set policy loss to clipped policy loss applied to log probabilities, the entries of old log selected by rows, the entries of normalized selected by rows, the entries of this learner's config selected by 'clip_ratio'.
                else:  # Handle the alternative when the earlier condition (the entries of this learner's config selected by 'algorithm' equals 'ppo') is false.
                    policy_loss = -(log_probabilities * normalized[rows]).mean()  # A2C increases probabilities for positive-advantage actions and decreases them for negative-advantage actions.
                value_loss = F.mse_loss(prediction, returns[rows])  # Fit the scalar critic to its fixed bootstrapped rollout return targets.
                entropy = distribution.entropy().mean()  # Measure how spread out action probabilities are; the entropy bonus discourages premature collapse to one maneuver.
                loss = policy_loss + self.config["value_coefficient"] * value_loss - self.config["entropy_coefficient"] * entropy  # Combine policy improvement, critic fitting, and an exploration bonus into one gradient-descent loss.
                self.optimizer.zero_grad(set_to_none=True)  # Clear the previous update's gradients so the new minibatch does not accidentally accumulate them.
                loss.backward()  # Calculate how each online-network weight affects prediction error; these gradients guide learning.
                gradient = nn.utils.clip_grad_norm_(self.online.parameters(), self.config["max_grad_norm"])  # Set gradient to nn.utils.clip grad norm applied to the result of this learner's online.parameters, the entries of this learner's config selected by 'max_grad_norm'.
                self.optimizer.step()  # Use Adam and the current gradients to adjust online-network weights toward lower prediction error.
                metrics.append([float(loss.item()), float(policy_loss.item()), float(value_loss.item()), float(entropy.item()), float(gradient)])  # Add loss extracted as a plain scalar as a floating-point value, policy loss extracted as a plain scalar as a floating-point value, value loss extracted as a plain scalar as a floating-point value, entropy extracted as a plain scalar as a floating-point value, gradient as a floating-point value to metrics.
        average = np.mean(metrics, axis=0)  # Set average to the average of metrics along axis 0.
        return dict(zip(["loss", "policy_loss", "value_loss", "entropy", "gradient_norm"], average.tolist()))  # Return dict applied to matching entries grouped across 'loss', 'policy_loss', 'value_loss', 'entropy', 'gradient_norm', average as a list that can be saved in JSON.

    def state(self):  # Define the state operation used by this workflow.
        return {"online": self.online.state_dict(), "optimizer": self.optimizer.state_dict()}  # Return the named settings or measurements assembled below.

    def restore(self, saved):  # Define the restore operation used by this workflow.
        self.online.load_state_dict(saved["online"])  # This learner's online.load state dict applied to the entries of saved selected by 'online'.
        if "optimizer" in saved:  # Use this branch when 'optimizer' belongs to saved.
            self.optimizer.load_state_dict(saved["optimizer"])  # This learner's optimizer.load state dict applied to the entries of saved selected by 'optimizer'.
