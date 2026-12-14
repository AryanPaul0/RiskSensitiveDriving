"""DQN, Double DQN, QR-DQN, and IQN with separate behavior and target risk rules."""  # Describe this operation for readers and help().

import copy  # Make copy available for this file's calculations and workflow.
import math  # Make math available for this file's calculations and workflow.
import numpy as np  # Make numpy available for this file's calculations and workflow.
import torch  # Make torch available for this file's calculations and workflow.
import os  # Read the execution backend chosen by the cloud benchmark.
DEVICE = torch.device(os.environ.get('DRIVING_DEVICE', 'cpu'))  # Use CPU or CUDA explicitly, without changing the driving MDP.
from torch import nn  # Make nn available for this file's calculations and workflow.
from torch.nn import functional as F  # Make functional available for this file's calculations and workflow.
from driving_rl.agents import QNetwork, action_scores  # Make QNetwork, action_scores available for this file's calculations and workflow.


class ImplicitQuantileNetwork(nn.Module):  # Group the state and operations for ImplicitQuantileNetwork.
    """Predict Z(observation, action, tau), where tau is a requested return percentile."""  # Describe this operation for readers and help().

    def __init__(self, config):  # Define the init operation used by this workflow.
        super().__init__()  # Initialize nn.Module bookkeeping so PyTorch tracks the network layers and trainable weights.
        hidden = config["hidden"]  # Set hidden to the entries of config selected by 'hidden'.
        self.encoder = nn.Sequential(nn.Linear(40, hidden), nn.ReLU())  # Encode each 40-feature observation as a nonnegative hidden vector of traffic features.
        self.embedding = nn.Linear(config["cosines"], hidden)  # Learn how 64 cosine features of the requested quantile fraction should modify the traffic representation.
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 5))  # Convert the combined observation/quantile representation into one return estimate for each of five actions.
        self.register_buffer("frequencies", torch.arange(1, config["cosines"] + 1, device=DEVICE).float())  # Frequencies 1..64 follow the cosine embedding in the IQN appendix.

    def forward(self, observations, taus):  # Define the forward operation used by this workflow.
        features = self.encoder(observations)  # Encode the minibatch traffic observations: [B,40] becomes [B,H].
        cosines = torch.cos(math.pi * taus[:, :, None] * self.frequencies)  # [B,N,1] times [64] produces one cosine basis vector per requested tau.
        quantile_features = F.relu(self.embedding(cosines))  # Map each cosine vector to H nonnegative features: [B,N,64] becomes [B,N,H].
        combined = features[:, None, :] * quantile_features  # Multiply the traffic features by the tau embedding, before predicting actions.
        return self.head(combined).permute(0, 2, 1)  # Predict [B,N,5], then reorder axes to [B,5,N], matching QR-DQN action/quantile indexing.


def quantile_loss(predictions, targets, taus):  # Fit requested quantile positions against every target sample in the transition.
    """Fit requested quantile positions against every target sample in the transition."""  # Describe this operation for readers and help().
    errors = targets[:, None, :] - predictions[:, :, None]  # Use size-1 axes to compare every prediction with every target inside its own transition: [B,1,N] minus [B,N,1] gives [B,N,N].
    absolute = errors.abs()  # Measure each pairwise error size so Huber can choose its small-error or large-error branch.
    huber = torch.where(absolute <= 1, 0.5 * errors.square(), absolute - 0.5)  # Use quadratic error near zero and linear error beyond magnitude 1, reducing the influence of extreme misses.
    weights = (taus[:, :, None] - (errors.detach() < 0).float()).abs()  # Apply each requested tau's asymmetric over/underestimate penalty; detach prevents gradients through the sign test.
    return (weights * huber).mean(dim=2).sum(dim=1).mean()  # Average target samples, sum predicted quantiles, then average transitions; this matches the QR/IQN loss scale.


def choose_next_actions(online_predictions, target_predictions, double, alpha):  # Double control selects with online predictions and evaluates with target predictions.
    """Double control selects with online predictions and evaluates with target predictions."""  # Describe this operation for readers and help().
    selector = online_predictions if double else target_predictions  # Set selector to online predictions when double, otherwise target predictions.
    return action_scores(selector, alpha).argmax(dim=1)  # Return the index of the highest score in the mean or lower-tail action scores computed from selector, the fraction of low-return predictions used to score actions.


class ValueLearner:  # Group the state and operations for ValueLearner.
    """Learn from replay while keeping action choice separate from target evaluation."""  # Describe this operation for readers and help().

    def __init__(self, config):  # Define the init operation used by this workflow.
        self.config = config  # Set this learner's config to config.
        self.is_iqn = config["algorithm"] == "iqn"  # Set this learner's is iqn to the entries of config selected by 'algorithm' equals 'iqn'.
        if self.is_iqn:  # Use this branch when this learner's is iqn.
            self.online = ImplicitQuantileNetwork(config)  # Set this learner's online to ImplicitQuantileNetwork applied to config.
        else:  # Handle the alternative when the earlier condition (this learner's is iqn) is false.
            count = config["quantiles"] if config["algorithm"] == "qrdqn" else 1  # Set count to the entries of config selected by 'quantiles' when the entries of config selected by 'algorithm' equals 'qrdqn', otherwise 1.
            self.online = QNetwork(40, 5, count)  # Set this learner's online to QNetwork applied to 40, 5, count.
        self.target = copy.deepcopy(self.online)  # Start a separate target network with identical weights; later optimizer updates must not change it automatically.
        self.target.requires_grad_(False)  # Keep bootstrap answers fixed under backpropagation; synchronize target weights by explicit copying.
        self.online.to(DEVICE)  # Put the trainable network on the selected CPU or GPU before creating Adam.
        if hasattr(self, 'target'): self.target.to(DEVICE)  # Keep bootstrap predictions on the same device.
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config["learning_rate"])  # Let Adam update only online-network parameters using this experiment's learning rate.

    def grid(self, batch_size, alpha=1.0):  # Define the grid operation used by this workflow.
        count = self.config["quantiles"]  # A fixed midpoint grid makes evaluation reproducible without random tau draws.
        fractions = (torch.arange(count, device=DEVICE).float() + 0.5) / count  # Set fractions to ((consecutive integer positions up to count converted to floating point for learning calculations plus 0.5) divided by count).
        return fractions[None, :].expand(batch_size, -1) * alpha  # Give each observation the same midpoint tau grid; scaling by alpha=.25 queries only the lowest quarter for action scoring.

    @torch.no_grad()  # Make action selection inference-only: do not build a gradient graph when this method runs.
    def scores(self, observations, alpha=None, target=False, random_taus=False):  # Define the scores operation used by this workflow.
        if alpha is None:  # Use this branch when the fraction of low-return predictions used to score actions is None.
            alpha = self.config["behavior_alpha"]  # Set the fraction of low-return predictions used to score actions to the entries of this learner's config selected by 'behavior_alpha'.
        network = self.target if target else self.online  # Set network to this learner's target when target, otherwise this learner's online.
        if self.is_iqn:  # Use this branch when this learner's is iqn.
            taus = torch.rand(len(observations), self.config["quantiles"], device=DEVICE) * alpha if random_taus else self.grid(len(observations), alpha)  # Distort only the action-scoring tau distribution; regression still covers [0,1].
            return network(observations, taus).mean(dim=-1)  # Average sampled or grid-based IQN returns over the quantile axis, producing one score per action: [B,5,N] -> [B,5].
        return action_scores(network(observations), alpha)  # Return the mean or lower-tail action scores computed from network applied to observations, the fraction of low-return predictions used to score actions.

    @torch.no_grad()  # Make action selection inference-only: do not build a gradient graph when this method runs.
    def act(self, observation, alpha=None, training=False):  # Define the act operation used by this workflow.
        inputs = torch.as_tensor(np.asarray(observation), dtype=torch.float32, device=DEVICE).reshape(1, 40)  # Set inputs to torch.as tensor(np.asarray(observation), dtype=torch.float32).reshape applied to 1, 40.
        return int(self.scores(inputs, alpha, random_taus=training).argmax(dim=1).item())  # Return the index of the highest score in this learner's scores applied to inputs, the fraction of low-return predictions used to score actions extracted as a plain scalar as a whole-number value.

    def update(self, batch):  # Define the update operation used by this workflow.
        batch = tuple(field.to(DEVICE) for field in batch)  # Move all five replay columns together so masks, indices, and predictions share a device.
        observations, actions, rewards, next_observations, terminated = batch  # Set observations, the recorded action indices, the observed rewards, next observations, the true-terminal flags to batch.
        observations, next_observations = observations.float(), next_observations.float()  # Set observations, next observations to observations converted to floating point for learning calculations, next observations converted to floating point for learning calculations.
        rows = torch.arange(len(observations), device=DEVICE)  # Set rows to consecutive integer positions up to the number of entries in observations.
        count = self.config["quantiles"]  # Set count to the entries of this learner's config selected by 'quantiles'.
        if self.is_iqn:  # Use this branch when this learner's is iqn.
            taus = torch.rand(len(observations), count, device=DEVICE)  # Sample regression quantile fractions across all of [0,1], including when the behavior policy is cautious.
            predicted = self.online(observations, taus)[rows, actions.long()]  # From [B,5,N], pair each batch row with its recorded integer action; retain [B,N] predicted quantiles for the actions actually taken.
        else:  # Handle the alternative when the earlier condition (this learner's is iqn) is false.
            predicted = self.online(observations)[rows, actions.long()]  # Select each replay transition's recorded action using paired row/action indices; do not train whichever action looks best now.
            taus = self.grid(len(observations))  # Set the assigned quantile fractions to this learner's grid applied to the number of entries in observations.
        with torch.no_grad():  # Treat predictions in this block as fixed learning targets or inference results; do not backpropagate through them.
            if self.is_iqn:  # Use this branch when this learner's is iqn.
                scores = self.scores(next_observations, self.config["target_alpha"], target=not self.config["double"], random_taus=True)  # Online action scores use risk-distorted taus, but target samples remain uniform.
                next_actions = scores.argmax(dim=1)  # Set the best mean-return next-action indices to the index of the highest score in scores.
                target_taus = torch.rand(len(observations), count, device=DEVICE)  # Sample the full target return distribution; caution changes the chosen action, not the support of the learning targets.
                selected = self.target(next_observations, target_taus)[rows, next_actions]  # Read the target network's full return samples for the next actions chosen by the risk-sensitive selector.
            else:  # Handle the alternative when the earlier condition (this learner's is iqn) is false.
                target_predictions = self.target(next_observations)  # Set target predictions to the target network's return predictions for next observations.
                online_predictions = self.online(next_observations) if self.config["double"] else target_predictions  # Set online predictions to the online network's return predictions for next observations when the entries of this learner's config selected by 'double', otherwise target predictions.
                next_actions = choose_next_actions(online_predictions, target_predictions, self.config["double"], self.config["target_alpha"])  # Set the best mean-return next-action indices to choose next actions applied to online predictions, target predictions, the entries of this learner's config selected by 'double', the entries of this learner's config selected by 'target_alpha'.
                selected = target_predictions[rows, next_actions]  # Set the selected next-action return predictions to the entries of target predictions selected by (rows, next_actions).
            targets = rewards.float()[:, None] + self.config["gamma"] * (1 - terminated.float()[:, None]) * selected  # Build r + gamma*(1-terminal)*Z(next,chosen action); [B,1] reward/terminal columns broadcast across N quantiles, and time cutoffs keep continuation.
        if self.config["algorithm"] in ("dqn", "ddqn"):  # Use this branch when the entries of this learner's config selected by 'algorithm' belongs to 'dqn', 'ddqn'.
            loss = F.smooth_l1_loss(predicted, targets)  # Set loss to F.smooth l1 loss applied to the recorded actions' predicted return quantiles, the Bellman learning targets.
        else:  # Handle the alternative when the earlier condition (the entries of this learner's config selected by 'algorithm' belongs to 'dqn', 'ddqn') is false.
            loss = quantile_loss(predicted, targets, taus)  # Set loss to quantile loss applied to the recorded actions' predicted return quantiles, the Bellman learning targets, the assigned quantile fractions.
        self.optimizer.zero_grad(set_to_none=True)  # Clear the previous update's gradients so the new minibatch does not accidentally accumulate them.
        loss.backward()  # Calculate how each online-network weight affects prediction error; these gradients guide learning.
        gradient = nn.utils.clip_grad_norm_(self.online.parameters(), self.config["max_grad_norm"])  # Set gradient to nn.utils.clip grad norm applied to the result of this learner's online.parameters, the entries of this learner's config selected by 'max_grad_norm'.
        self.optimizer.step()  # Use Adam and the current gradients to adjust online-network weights toward lower prediction error.
        return {"loss": float(loss.item()), "gradient_norm": float(gradient)}  # Log the prediction loss and gradient norm before clipping as ordinary numbers.

    def sync(self):  # Define the sync operation used by this workflow.
        self.target.load_state_dict(self.online.state_dict())  # Copy online weight values into the separate target network; the target then stays fixed until the next scheduled sync.

    def state(self):  # Define the state operation used by this workflow.
        return {"online": self.online.state_dict(), "target": self.target.state_dict(), "optimizer": self.optimizer.state_dict()}  # Return the named settings or measurements assembled below.

    def restore(self, saved):  # Define the restore operation used by this workflow.
        self.online.load_state_dict(saved["online"])  # This learner's online.load state dict applied to the entries of saved selected by 'online'.
        self.target.load_state_dict(saved["target"])  # This learner's target.load state dict applied to the entries of saved selected by 'target'.
        if "optimizer" in saved:  # Use this branch when 'optimizer' belongs to saved.
            self.optimizer.load_state_dict(saved["optimizer"])  # This learner's optimizer.load state dict applied to the entries of saved selected by 'optimizer'.
