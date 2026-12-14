"""The three RBF SVM configurations and the scratch-trained log-mel CNN."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import expit, softmax
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .constants import GROUPS, NAMES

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


def rbf():
    return SVC(C=10.0, gamma="scale", kernel="rbf", class_weight="balanced", cache_size=160)


def svm(kind):
    if kind == "layered":
        return LayeredSVM()
    strategy = OneVsRestClassifier if kind == "ovr" else OneVsOneClassifier
    return FlatSVM(make_pipeline(StandardScaler(), strategy(rbf())))


class FlatSVM:
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, x, y):
        self.estimator.fit(x, y)

    def predict(self, x):
        return self.estimator.predict(x)

    def evaluate(self, x, truth):
        scores = self.estimator.decision_function(x)
        return Inference(self.predict(x), scores)


class LayeredSVM:
    def __init__(self):
        self.router = make_pipeline(StandardScaler(), rbf())
        self.branches = [make_pipeline(StandardScaler(), OneVsOneClassifier(rbf())) for _ in range(2)]

    def fit(self, x, y):
        group_labels = GROUP[y]
        self.router.fit(x, group_labels)
        for group, branch in enumerate(self.branches):
            in_group = group_labels == group
            branch.fit(x[in_group], y[in_group])

    def predict(self, x):
        routes = self.router.predict(x)
        species = np.empty(len(x), dtype=int)
        for group, branch in enumerate(self.branches):
            take = routes == group
            if take.any():
                species[take] = branch.predict(x[take])
        return species

    def evaluate(self, x, truth):
        margin = self.router.decision_function(x)
        routes = self.router.predict(x)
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
        self.batch_size = 48
        torch.manual_seed(seed)
        nn = torch.nn
        self.model = nn.Sequential(
            nn.AvgPool2d((1, 4), stride=(1, 4), ceil_mode=True, count_include_pad=False),
            nn.Conv2d(1, 12, kernel_size=5, stride=(2, 1), padding=2, bias=False),
            nn.BatchNorm2d(12), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 40, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(40), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 5)),
            nn.Flatten(), nn.Dropout(0.15), nn.Linear(40 * 4 * 5, len(NAMES)),
        ).to(self.device, memory_format=torch.channels_last)

    def fit(self, x, y):
        torch = self.torch
        x = x.astype(np.float32)
        self.mean = float(x.mean(dtype=np.float64))
        self.sd = max(float(x.std(dtype=np.float64, mean=self.mean)), 1e-6)
        x -= self.mean
        x /= self.sd
        features = torch.from_numpy(x[:, None])
        labels = torch.as_tensor(y, dtype=torch.long)
        counts = np.bincount(y, minlength=len(NAMES))
        class_weights = torch.tensor(len(y) / (len(NAMES) * counts), device=self.device, dtype=torch.float32)
        criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=0.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=0.0001)
        rng = np.random.default_rng(self.seed)
        self.model.train()
        for _ in range(self.epochs):
            batches = rng.permutation(len(y))
            for start in range(0, len(batches), self.batch_size):
                indices = batches[start:start + self.batch_size]
                inputs = features[indices].to(self.device, memory_format=torch.channels_last)
                targets = labels[indices].to(self.device)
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
                part = x[start:start + self.batch_size].astype(np.float32)
                part -= self.mean
                part /= self.sd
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
