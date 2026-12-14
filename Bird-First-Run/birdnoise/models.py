"""The three RBF SVM configurations and the scratch-trained log-mel CNN."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from .constants import GROUPS, MELS, NAMES

SVM_NAMES = ("layered", "ovr", "ovo")
MODEL_NAMES = (*SVM_NAMES, "cnn")
MODEL_LABELS = {
    "layered": "Layered SVM", "ovr": "One-vs-rest SVM", "ovo": "One-vs-one SVM",
    "cnn": "Log-mel CNN", "fusion": "Layered SVM + CNN",
}
GROUP = np.asarray(GROUPS)
BRANCH_CLASSES = [np.flatnonzero(GROUP == group) for group in range(2)]


@dataclass(frozen=True)
class Inference:
    labels: np.ndarray
    scores: np.ndarray
    routes: np.ndarray | None = None
    oracle: np.ndarray | None = None


def bound(x):
    return np.clip(x, -3, 3)


def classifier(ovr=False):
    # All binary classifiers in a one-vs-rest fit can share one kernel.
    if ovr:
        strategy = OneVsRestClassifier(SVC(C=10, kernel="precomputed", class_weight="balanced"))
    else:
        # Multiclass SVC fits one vs one internally, with margins to break ties.
        strategy = SVC(C=10, kernel="precomputed", class_weight="balanced", break_ties=True)
    return make_pipeline(StandardScaler(), FunctionTransformer(bound), Kernel(), strategy)


class Kernel(TransformerMixin, BaseEstimator):
    """RBF with one length scale per feature set, fitted within the branch."""

    def fit(self, x, y=None):
        self.reference_ = x.astype(np.float64)
        return self

    def transform(self, x):
        return rbf_kernel(x.astype(np.float64), self.reference_, gamma=1 / x.shape[1])


def svm(kind):
    if kind == "layered":
        return LayeredSVM()
    return FlatSVM(classifier(ovr=kind == "ovr"))


class FlatSVM:
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, x, y):
        self.estimator.fit(x, y)

    def predict(self, x):
        return self.estimator.predict(x)

    def evaluate(self, x, truth):
        scores = self.estimator.decision_function(x)
        return Inference(scores.argmax(axis=1), scores)


class LayeredSVM:
    def __init__(self):
        self.router = classifier()
        self.branches = [classifier() for _ in range(2)]

    def fit(self, x, y):
        group_labels = GROUP[y]
        self.router.fit(x, group_labels)
        for group, branch in enumerate(self.branches):
            in_group = group_labels == group
            branch.fit(x[in_group], y[in_group])

    def predict(self, x):
        routes = (self.router.decision_function(x) >= 0).astype(int)
        species = np.empty(len(x), dtype=int)
        for group, branch in enumerate(self.branches):
            take = routes == group
            if take.any():
                species[take] = branch.predict(x[take])
        return species

    def evaluate(self, x, truth):
        margin = self.router.decision_function(x)
        routes = (margin >= 0).astype(int)
        mass = np.column_stack((expit(-margin), expit(margin)))
        pred = np.empty(len(x), dtype=int)
        oracle = np.empty_like(pred)
        scores = np.empty((len(x), len(NAMES)), dtype=np.float64)
        true_group = GROUP[truth]
        for group, branch in enumerate(self.branches):
            classes = BRANCH_CLASSES[group]
            branch_scores = branch.decision_function(x)
            guess = classes[branch_scores.argmax(axis=1)]
            routed = routes == group
            actual = true_group == group
            pred[routed] = guess[routed]
            oracle[actual] = guess[actual]
            scores[:, classes] = mass[:, [group]] * softmax(branch_scores, axis=1)

        return Inference(pred, scores, routes, oracle)


def resolve_torch(device, threads):
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("The CNN requires PyTorch. See the installation commands in README.md.") from error
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu.")
    torch.set_num_threads(threads)
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    return torch


class LogMelCNN:
    def __init__(self, torch, device, epochs, seed):
        self.torch = torch
        self.device = torch.device(device)
        self.epochs = epochs
        self.seed = seed
        self.batch_size = 64
        torch.manual_seed(seed)
        nn = torch.nn

        class TemporalPool(nn.Module):
            def forward(self, x):
                # Retain pitch location while allowing calls anywhere in the clip.
                return torch.cat((x.mean(dim=-1), x.amax(dim=-1)), dim=1)

        self.model = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(), TemporalPool(),
            nn.Flatten(), nn.Dropout(0.30), nn.Linear(2 * 64 * (MELS // 8), len(NAMES)),
        ).to(self.device, memory_format=torch.channels_last)

    def fit(self, x, y):
        torch = self.torch
        features = torch.from_numpy(x[:, None]).to(self.device)
        labels = torch.as_tensor(y, dtype=torch.long, device=self.device)
        counts = np.bincount(y, minlength=len(NAMES))
        class_weights = torch.tensor(len(y) / (len(NAMES) * counts), device=self.device, dtype=torch.float32)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.04)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.002, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=0.0001)
        rng = np.random.default_rng(self.seed)
        self.model.train()
        for _ in range(self.epochs):
            batches = rng.permutation(len(y))
            for start in range(0, len(batches), self.batch_size):
                indices = batches[start:start + self.batch_size]
                inputs = features[indices]
                # Small pitch variation and a short time mask, only during training.
                shift = int(rng.integers(-1, 2))
                if shift:
                    inputs = inputs.roll(shift, dims=2)
                    edge = 0 if shift > 0 else -1
                    inputs[:, :, edge, :] = 0
                position = int(rng.integers(inputs.shape[-1] - 6 + 1))
                inputs[:, :, :, position:position + 6] = 0
                targets = labels[indices]
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.model(inputs), targets)
                loss.backward()
                optimizer.step()
            scheduler.step()
        self.synchronize()

    def synchronize(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)

    def logits(self, x):
        torch = self.torch
        self.model.eval()
        scores = []
        with torch.inference_mode():
            for start in range(0, len(x), self.batch_size):
                part = x[start:start + self.batch_size]
                inputs = torch.from_numpy(part[:, None]).to(self.device, memory_format=torch.channels_last)
                scores.append(self.model(inputs).cpu().numpy())
        return np.concatenate(scores)

    def predict(self, x):
        return self.logits(x).argmax(axis=1)

    def evaluate(self, x, truth):
        logits = self.logits(x)
        return Inference(logits.argmax(axis=1), softmax(logits, axis=1))


def benchmark(model, features):
    """Median warm wall-clock prediction time in milliseconds per clip."""
    model.predict(features)
    times = []
    for _ in range(3):
        started = perf_counter()
        model.predict(features)
        times.append((perf_counter() - started) * 1000 / len(features))
    return float(np.median(times))
