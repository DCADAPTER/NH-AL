"""Bayesian neural network training flow matching the supplied citation notebook."""
import copy
import math

import numpy as np
import torch
from scipy.special import ndtr, ndtri
from scipy.stats import qmc
from sklearn.metrics import r2_score

from .base import ArrayModel, integer, positive
from .contracts import Prediction


class BayesianLinear(torch.nn.Module):
    """Mean-field Gaussian Bayesian linear layer from the cited notebook."""

    def __init__(self, in_features, out_features, prior_var=1.0):
        super().__init__()
        self.weight_mu = torch.nn.Parameter(torch.zeros(out_features, in_features))
        self.weight_rho = torch.nn.Parameter(torch.full((out_features, in_features), -3.0))
        self.bias_mu = torch.nn.Parameter(torch.zeros(out_features))
        self.bias_rho = torch.nn.Parameter(torch.full((out_features,), -3.0))
        self.prior_var = float(prior_var)
        torch.nn.init.kaiming_normal_(self.weight_mu, mode="fan_in", nonlinearity="relu")
        torch.nn.init.constant_(self.bias_mu, 0)
        torch.nn.init.constant_(self.weight_rho, -2.5)
        torch.nn.init.constant_(self.bias_rho, -2.5)

    def forward(self, inputs):
        weight_sigma = torch.nn.functional.softplus(self.weight_rho)
        bias_sigma = torch.nn.functional.softplus(self.bias_rho)
        weight = self.weight_mu + weight_sigma * torch.randn_like(self.weight_mu)
        bias = self.bias_mu + bias_sigma * torch.randn_like(self.bias_mu)
        return torch.nn.functional.linear(inputs, weight, bias)

    def kl_divergence(self):
        weight_sigma = torch.nn.functional.softplus(self.weight_rho)
        bias_sigma = torch.nn.functional.softplus(self.bias_rho)
        weight_kl = 0.5 * torch.sum(
            torch.log(self.prior_var / weight_sigma**2)
            + (weight_sigma**2 + self.weight_mu**2) / self.prior_var - 1
        )
        bias_kl = 0.5 * torch.sum(
            torch.log(self.prior_var / bias_sigma**2)
            + (bias_sigma**2 + self.bias_mu**2) / self.prior_var - 1
        )
        return weight_kl + bias_kl


class BayesianNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dims, prior_var, activation, dropout_rate):
        super().__init__()
        activation_factories = {
            "relu": torch.nn.ReLU,
            "elu": torch.nn.ELU,
            "leaky_relu": lambda: torch.nn.LeakyReLU(0.1),
            "gelu": torch.nn.GELU,
        }
        dimensions = [input_dim, *hidden_dims, 1]
        self.layers = torch.nn.ModuleList(
            BayesianLinear(dimensions[index], dimensions[index + 1], prior_var)
            for index in range(len(dimensions) - 1)
        )
        self.activation = activation_factories[activation]()
        self.dropout = torch.nn.Dropout(dropout_rate)

    def forward(self, inputs):
        for layer in self.layers[:-1]:
            inputs = self.dropout(self.activation(layer(inputs)))
        return self.layers[-1](inputs)

    def kl_divergence(self):
        return sum(layer.kl_divergence() for layer in self.layers)


class BayesianNeuralNetwork(ArrayModel):
    """Citation-style BNN with BO tuning, mini-batches, AdamW, and KL annealing."""

    capabilities = frozenset({
        "mean", "epistemic_variance", "observation_noise_variance",
        "posterior_responses", "input_gradient", "mean_gradient",
        "epistemic_variance_gradient",
    })

    def __init__(self, cfg):
        super().__init__(cfg)
        self.initial_epochs = integer(cfg.get("initial_epochs", 800), "initial_epochs")
        self.adaptive_epochs = integer(cfg.get("adaptive_epochs", 500), "adaptive_epochs")
        self.posterior_samples = integer(cfg.get("posterior_samples", 500), "posterior_samples", 2)
        search_cfg = cfg.get("hyperparameter_search", {})
        self.search_enabled = bool(search_cfg.get("enabled", True))
        self.search_calls = integer(search_cfg.get("calls", 30), "hyperparameter_search.calls")
        self.search_initial_points = integer(
            search_cfg.get("initial_points", 10), "hyperparameter_search.initial_points"
        )
        self.search_epochs = integer(search_cfg.get("epochs", 300), "hyperparameter_search.epochs")
        self.search_folds = integer(search_cfg.get("folds", 3), "hyperparameter_search.folds", 2)
        self.search_seed = integer(search_cfg.get("seed", 42), "hyperparameter_search.seed", 0)
        if self.search_initial_points > self.search_calls:
            raise ValueError("hyperparameter_search.initial_points cannot exceed calls")
        self.weight_decay = positive(cfg.get("weight_decay", 1e-5), "weight_decay", allow_zero=True)
        self.kl_anneal_epochs = integer(cfg.get("kl_anneal_epochs", 100), "kl_anneal_epochs")
        self.early_stopping_patience = integer(
            cfg.get("early_stopping_patience", 50), "early_stopping_patience"
        )
        self.posterior_seed = integer(cfg.get("posterior_seed", self.seed + 1), "posterior_seed", 0)
        self.prediction_batch_size = integer(
            cfg.get("prediction_batch_size", 4096), "prediction_batch_size"
        )
        self.pdd_order = integer(cfg.get("pdd_order", 3), "pdd_order")
        self.pdd_sobol_size = integer(cfg.get("pdd_sobol_size", 128), "pdd_sobol_size", 8)
        self.pdd_truncation_sigma = positive(
            cfg.get("pdd_truncation_sigma", 3.0), "pdd_truncation_sigma"
        )
        self.device = torch.device(
            "cuda" if cfg.get("device", "auto") == "auto" and torch.cuda.is_available()
            else cfg.get("device", "cpu")
        )
        self.best_bnn_params = None
        self.posterior_weights = None
        self.pdd_mean = None
        self.pdd_variance = None
        self.pdd_std = None
        self.pdd_coefficients = None
        self.pdd_moment_history = []
        self.pre_retrain_error_history = []
        self.last_pre_retrain_rel_error = None
        self._sobol_cache = {}

    @staticmethod
    def _compute_basis_legendre(u, order):
        values = np.asarray(u, dtype=float)
        basis = np.ones((len(values), 1 + values.shape[1] * order), dtype=float)
        column = 1
        for dimension in range(values.shape[1]):
            coordinate = values[:, dimension]
            previous = np.ones(len(values))
            current = coordinate.copy()
            for degree in range(1, order + 1):
                if degree == 1:
                    polynomial = current
                else:
                    polynomial = (
                        (2 * degree - 1) * coordinate * current
                        - (degree - 1) * previous
                    ) / degree
                    previous, current = current, polynomial
                basis[:, column] = math.sqrt(2 * degree + 1) * polynomial
                column += 1
        return basis

    def _pdd_sobol_basis(self):
        key = (self.dimension, self.pdd_order, self.pdd_sobol_size, self.seed)
        if key not in self._sobol_cache:
            sampler = qmc.Sobol(d=self.dimension, scramble=True, seed=self.seed + 17)
            raw = sampler.random(self.pdd_sobol_size)
            u = 2.0 * np.clip(raw, 1e-6, 1.0 - 1e-6) - 1.0
            basis = self._compute_basis_legendre(u, self.pdd_order)
            self._sobol_cache[key] = (u, np.linalg.pinv(basis))
        return self._sobol_cache[key]

    def _fit_scalers(self, x, y):
        self.x_center = x.mean(axis=0)
        self.x_scale = np.where(x.std(axis=0) > 1e-12, x.std(axis=0), 1.0)
        self.y_center = float(y.mean())
        self.y_scale = max(float(y.std()), 1e-8)
        return (x - self.x_center) / self.x_scale, (y - self.y_center) / self.y_scale

    def _make_network(self, input_dim, params, seed):
        torch.manual_seed(seed)
        network = BayesianNN(
            input_dim=input_dim,
            hidden_dims=params["hidden_dims"],
            prior_var=params["prior_variance"],
            activation=params["activation"],
            dropout_rate=params["dropout_rate"],
        )
        return network.to(self.device)

    def _train(self, network, x_train, y_train, x_val, y_val, params,
               epochs, seed):
        torch.manual_seed(seed)
        x_train_tensor = torch.as_tensor(x_train, dtype=torch.float32, device=self.device)
        y_train_tensor = torch.as_tensor(y_train, dtype=torch.float32, device=self.device)
        x_val_tensor = torch.as_tensor(x_val, dtype=torch.float32, device=self.device)
        y_val_tensor = torch.as_tensor(y_val, dtype=torch.float32, device=self.device)
        optimizer = torch.optim.AdamW(
            network.parameters(),
            lr=params["learning_rate"],
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=params["learning_rate"] * 0.01,
        )
        best_loss = float("inf")
        best_state = None
        patience_count = 0
        train_losses, validation_losses = [], []
        for epoch in range(epochs):
            network.train()
            indices = torch.randperm(len(x_train_tensor), device=self.device)
            total_loss = 0.0
            batch_count = 0
            kl_weight = params["kl_weight"] * min(
                1.0, epoch / self.kl_anneal_epochs
            )
            for start in range(0, len(indices), params["batch_size"]):
                batch_indices = indices[start:start + params["batch_size"]]
                xb = x_train_tensor[batch_indices]
                yb = y_train_tensor[batch_indices]
                prediction = network(xb).squeeze(-1)
                likelihood = 0.5 * torch.sum((yb - prediction) ** 2) / len(yb)
                kl = network.kl_divergence() / len(x_train_tensor)
                loss = likelihood + kl_weight * kl
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += float(loss.detach())
                batch_count += 1

            network.eval()
            with torch.no_grad():
                validation_prediction = network(x_val_tensor).squeeze(-1)
                validation_loss = float(
                    torch.nn.functional.mse_loss(validation_prediction, y_val_tensor)
                )
            train_loss = total_loss / batch_count
            train_losses.append(train_loss)
            validation_losses.append(validation_loss)
            scheduler.step()
            if validation_loss < best_loss:
                best_loss = validation_loss
                best_state = {
                    key: value.detach().clone()
                    for key, value in network.state_dict().items()
                }
                patience_count = 0
            else:
                patience_count += 1
            if patience_count >= self.early_stopping_patience:
                break
        if best_state is not None:
            network.load_state_dict(best_state)
        return network, train_losses, validation_losses, best_loss

    def _score_cv(self, params, x, y, folds, candidate_index):
        from sklearn.model_selection import KFold

        splitter = KFold(n_splits=folds, shuffle=True, random_state=self.search_seed)
        scores = []
        for fold_index, (train_indices, validation_indices) in enumerate(splitter.split(x)):
            network = self._make_network(
                x.shape[1], params,
                self.seed + 1009 * (candidate_index + 1) + fold_index,
            )
            network, _, _, _ = self._train(
                network,
                x[train_indices],
                y[train_indices],
                x[validation_indices],
                y[validation_indices],
                params,
                self.search_epochs,
                self.seed + 2003 * (candidate_index + 1) + fold_index,
            )
            network.eval()
            xt = torch.as_tensor(x[validation_indices], dtype=torch.float32, device=self.device)
            predictions = []
            with torch.no_grad():
                for _ in range(5):
                    predictions.append(network(xt).squeeze(-1).cpu().numpy())
            score = r2_score(y[validation_indices], np.mean(predictions, axis=0))
            scores.append(float(score))
        return float(np.mean(scores))

    def _optimize_hyperparameters(self, x, y):
        try:
            from skopt import gp_minimize
            from skopt.space import Categorical, Integer, Real
        except ImportError as exc:
            raise RuntimeError(
                "Citation-style BNN tuning requires scikit-optimize; install requirements.txt"
            ) from exc

        dimensions = [
            Integer(50, 300, name="hidden_dim1"),
            Integer(25, 150, name="hidden_dim2"),
            Integer(0, 100, name="hidden_dim3"),
            Real(0.01, 10.0, prior="log-uniform", name="prior_variance"),
            Real(0.0001, 0.1, prior="log-uniform", name="kl_weight"),
            Real(0.0001, 0.005, prior="log-uniform", name="learning_rate"),
            Integer(16, 128, name="batch_size"),
            Categorical(["relu", "elu", "leaky_relu", "gelu"], name="activation"),
            Real(0.0, 0.3, name="dropout_rate"),
        ]

        def native_values(values):
            return {
                dimension.name: (
                    int(value) if isinstance(dimension, Integer)
                    else float(value) if isinstance(dimension, Real)
                    else str(value)
                )
                for dimension, value in zip(dimensions, values)
            }

        candidate_index = 0

        def objective(values):
            nonlocal candidate_index
            candidate_index += 1
            params = native_values(values)
            hidden_dims = [int(params.pop("hidden_dim1")), int(params.pop("hidden_dim2"))]
            hidden_dim3 = int(params.pop("hidden_dim3"))
            if hidden_dim3:
                hidden_dims.append(hidden_dim3)
            params["hidden_dims"] = hidden_dims
            return -self._score_cv(
                params, x, y, self.search_folds, candidate_index
            )

        result = gp_minimize(
            func=objective,
            dimensions=dimensions,
            n_calls=self.search_calls,
            n_initial_points=self.search_initial_points,
            acq_func="EI",
            random_state=self.search_seed,
            verbose=False,
        )
        values = native_values(result.x)
        hidden_dims = [int(values.pop("hidden_dim1")), int(values.pop("hidden_dim2"))]
        hidden_dim3 = int(values.pop("hidden_dim3"))
        if hidden_dim3:
            hidden_dims.append(hidden_dim3)
        values["hidden_dims"] = hidden_dims
        values["best_cv_r2"] = float(-result.fun)
        values["search_calls"] = self.search_calls
        return values

    def _sample_posterior_weights(self, network, sample_count):
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.posterior_seed)
        sampled = []
        with torch.no_grad():
            for layer in network.layers:
                weight_sigma = torch.nn.functional.softplus(layer.weight_rho)
                bias_sigma = torch.nn.functional.softplus(layer.bias_rho)
                weight_noise = torch.randn(
                    (sample_count, *layer.weight_mu.shape),
                    dtype=layer.weight_mu.dtype,
                    device=self.device,
                    generator=generator,
                )
                bias_noise = torch.randn(
                    (sample_count, *layer.bias_mu.shape),
                    dtype=layer.bias_mu.dtype,
                    device=self.device,
                    generator=generator,
                )
                sampled.append((
                    (layer.weight_mu[None] + weight_sigma[None] * weight_noise).detach(),
                    (layer.bias_mu[None] + bias_sigma[None] * bias_noise).detach(),
                ))
        return sampled

    def _posterior_responses_tensor(self, points):
        values = points.unsqueeze(0).expand(self.posterior_samples, -1, -1)
        for layer_index, (weights, biases) in enumerate(self.posterior_weights):
            values = torch.einsum("sni,soi->sno", values, weights) + biases[:, None, :]
            if layer_index < len(self.posterior_weights) - 1:
                values = self.network.activation(values)
        return values.squeeze(-1) * self.y_scale + self.y_center

    def estimate_pdd_moments(self):
        u, basis_pinv = self._pdd_sobol_basis()
        tau = self.pdd_truncation_sigma
        probability = ndtr(-tau) + 0.5 * (u + 1.0) * (ndtr(tau) - ndtr(-tau))
        points = self.x_center + ndtri(probability) * self.x_scale
        means, _ = self.predict_moments(points)
        coefficients = basis_pinv @ means
        variance = float(np.sum(coefficients[1:] ** 2))
        return float(coefficients[0]), variance, coefficients

    def fit(self, X, Y):
        previous_count = len(self.X) if self.snapshot is not None else 0
        previous_error = None
        if previous_count and len(X) > previous_count:
            x_in, y_in = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
            if np.allclose(x_in[:previous_count], self.X) and np.allclose(y_in[:previous_count], self.Y):
                predicted, _ = self.predict_moments(x_in[previous_count:])
                previous_error = float(np.max(
                    np.abs(predicted - y_in[previous_count:])
                    / np.maximum(np.abs(y_in[previous_count:]), 1e-8)
                ))
                self.pre_retrain_error_history.append(previous_error)
            else:
                self.pre_retrain_error_history = []
                self.pdd_moment_history = []
        else:
            self.pre_retrain_error_history = []
            self.pdd_moment_history = []
        self.last_pre_retrain_rel_error = previous_error

        x, y = self._training_data(X, Y)
        x_scaled, y_scaled = self._fit_scalers(x, y)
        if self.best_bnn_params is None:
            if self.search_enabled:
                self.best_bnn_params = self._optimize_hyperparameters(x_scaled, y_scaled)
            else:
                self.best_bnn_params = {
                    "hidden_dims": [int(self.cfg.get("hidden_dim1", 100)),
                                    int(self.cfg.get("hidden_dim2", 50))],
                    "prior_variance": float(self.cfg.get("prior_variance", 1.0)),
                    "kl_weight": float(self.cfg.get("kl_weight", 0.01)),
                    "learning_rate": float(self.cfg.get("learning_rate", 0.001)),
                    "batch_size": int(self.cfg.get("training_batch_size", 64)),
                    "activation": self.cfg.get("activation", "relu"),
                    "dropout_rate": float(self.cfg.get("dropout_rate", 0.1)),
                    "best_cv_r2": None,
                    "search_calls": 0,
                }

        epochs = self.initial_epochs if previous_count == 0 else self.adaptive_epochs
        fit_seed = self.seed + len(self.pdd_moment_history) * 7919
        self.network = self._make_network(x.shape[1], self.best_bnn_params, fit_seed)
        self.network, train_losses, validation_losses, best_validation = self._train(
            self.network, x_scaled, y_scaled, x_scaled, y_scaled,
            self.best_bnn_params, epochs, fit_seed + 1,
        )
        self.posterior_weights = self._sample_posterior_weights(
            self.network, self.posterior_samples
        )
        state = [
            {name: tensor.detach().cpu().numpy() for name, tensor in self.network.state_dict().items()},
            self.best_bnn_params,
            self.posterior_samples,
        ]
        self._finish(
            state,
            inference="citation_mean_field_bayesian_linear",
            architecture="BayesianNN",
            hidden_dims=self.best_bnn_params["hidden_dims"],
            activation=self.best_bnn_params["activation"],
            dropout_rate=self.best_bnn_params["dropout_rate"],
            optimizer="AdamW",
            weight_decay=self.weight_decay,
            scheduler="CosineAnnealingLR",
            kl_anneal_epochs=self.kl_anneal_epochs,
            epochs_requested=epochs,
            epochs_completed=len(train_losses),
            best_validation_mse=best_validation,
            batch_size=self.best_bnn_params["batch_size"],
            learning_rate=self.best_bnn_params["learning_rate"],
            prior_variance=self.best_bnn_params["prior_variance"],
            kl_weight=self.best_bnn_params["kl_weight"],
            best_cv_r2=self.best_bnn_params.get("best_cv_r2"),
            hyperparameter_search_calls=self.best_bnn_params.get("search_calls", 0),
            posterior_samples=self.posterior_samples,
            posterior_draws_frozen=True,
        )
        self.pdd_mean, self.pdd_variance, self.pdd_coefficients = self.estimate_pdd_moments()
        self.pdd_std = math.sqrt(max(self.pdd_variance, 0.0))
        self.pdd_moment_history.append((self.pdd_mean, self.pdd_std))
        self.training_log.update(
            pdd_mean=self.pdd_mean,
            pdd_variance=self.pdd_variance,
            pdd_std=self.pdd_std,
            pdd_order=self.pdd_order,
            pdd_n_terms=int(len(self.pdd_coefficients)),
            training_loss=float(train_losses[-1]),
            validation_loss=float(validation_losses[-1]),
            selected_hyperparameters={
                key: value for key, value in self.best_bnn_params.items()
                if key != "best_cv_r2" or value is not None
            },
        )

    def predict_moments(self, X):
        if self.snapshot is None:
            raise RuntimeError("Model is not fitted; call fit(X,Y) first")
        points = np.asarray(X, dtype=float)
        if points.ndim != 2 or points.shape[1] != self.dimension or not np.isfinite(points).all():
            raise ValueError(f"Expected finite input array of shape (n, {self.dimension})")
        means = np.empty(len(points), dtype=float)
        variances = np.empty(len(points), dtype=float)
        with torch.no_grad():
            for start in range(0, len(points), self.prediction_batch_size):
                stop = min(start + self.prediction_batch_size, len(points))
                scaled = (points[start:stop] - self.x_center) / self.x_scale
                tensor = torch.as_tensor(scaled, dtype=torch.float32, device=self.device)
                responses = self._posterior_responses_tensor(tensor)
                means[start:stop] = responses.mean(dim=0).cpu().numpy()
                variances[start:stop] = responses.var(dim=0, unbiased=True).cpu().numpy()
        return means, np.maximum(variances, 1e-12)

    def predict(self, x, gradient=False):
        point = self._input(x)
        scaled = (point - self.x_center) / self.x_scale
        tensor = torch.as_tensor(
            scaled[None], dtype=torch.float32, device=self.device
        ).requires_grad_(gradient)
        responses = self._posterior_responses_tensor(tensor).squeeze(1)
        mean = float(responses.mean().detach().cpu())
        variance = float(responses.var(unbiased=True).detach().cpu())
        mean_gradient = variance_gradient = None
        if gradient:
            response_gradients = []
            for response in responses:
                grad = torch.autograd.grad(
                    response, tensor, retain_graph=True, allow_unused=False
                )[0]
                response_gradients.append(grad.squeeze(0).detach().cpu().numpy() / self.x_scale)
            derivatives = np.asarray(response_gradients)
            response_values = responses.detach().cpu().numpy()
            mean_gradient = tuple(derivatives.mean(axis=0).tolist())
            variance_gradient = tuple((
                2.0 * ((response_values - mean)[:, None] * derivatives).sum(axis=0)
                / (self.posterior_samples - 1)
            ).tolist())
        return Prediction(
            mean=mean,
            epistemic_variance=max(variance, 1e-12),
            observation_noise_variance=0.0,
            posterior_responses=tuple(responses.detach().cpu().numpy().tolist()),
            mean_gradient=mean_gradient,
            epistemic_variance_gradient=variance_gradient,
        )
