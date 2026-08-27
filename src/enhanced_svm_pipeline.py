"""
Enhanced SVM/Kernel-Based Classification Pipeline
==================================================
Family 2: Margin-Based & Kernel Machine Classifiers for Railway Infrastructure

Enhancements over original pipeline:
1. Frequency-domain features (FFT, PSD, spectral flux)
2. SVM-RFE feature selection with correlation threshold 0.90
3. RobustScaler (median/IQR) for heavy-tailed vibration data
4. SMOTE comparison (with/without oversampling)
5. Optuna TPE Bayesian hyperparameter optimization
6. Nested cross-validation (5-fold outer, inner tuning)
7. SVM-specific analysis (support vectors, margins, calibration)
8. Friedman + Nemenyi statistical tests
9. Learning curves
10. DL models removed (SVM-only focus)
"""

import os
import glob
import warnings
import time
import json
import random
import psutil
from datetime import datetime
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import welch, stft, hilbert, coherence, find_peaks, correlate
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_predict, learning_curve
)
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import RFECV
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score, f1_score,
    precision_score, recall_score, balanced_accuracy_score, cohen_kappa_score,
    roc_auc_score, roc_curve, precision_recall_curve
)
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.svm import SVC, NuSVC, LinearSVC
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt
import seaborn as sns
import optuna
from optuna.samplers import TPESampler
import shap


def to_categorical(y, num_classes=None):
    """One-hot encode integer class labels.

    Kept dependency-free so the pipeline needs no deep-learning framework.
    """
    y = np.asarray(y, dtype=int).ravel()
    if num_classes is None:
        num_classes = int(y.max()) + 1
    return np.eye(num_classes, dtype=np.float32)[y]

# SMOTE for class imbalance
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False
    print("Warning: imbalanced-learn not installed. SMOTE comparison will be skipped.")

# Friedman + Nemenyi
try:
    from scipy.stats import friedmanchisquare
    import scikit_posthocs as sp
    HAS_POSTHOCS = True
except ImportError:
    HAS_POSTHOCS = False
    print("Warning: scikit-posthocs not installed. Nemenyi post-hoc test will use fallback.")

from docx import Document
from docx.shared import Inches

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ----------------------------
# Reproducibility
# ----------------------------
def set_global_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)

set_global_seed(42)

# ----------------------------
# Utility: Safe computations
# ----------------------------
def safe_std(x):
    return float(np.std(x)) if len(x) else 0.0

def safe_var(x):
    return float(np.var(x)) if len(x) else 0.0

def safe_skew(x):
    try:
        return float(stats.skew(x, bias=False, nan_policy='omit'))
    except Exception:
        return 0.0

def safe_kurtosis(x):
    try:
        return float(stats.kurtosis(x, bias=False, nan_policy='omit'))
    except Exception:
        return 0.0

def safe_percentile(x, q):
    try:
        return float(np.percentile(x, q))
    except Exception:
        return 0.0

def safe_entropy(p):
    p = np.asarray(p)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))

def zero_crossing_rate(x):
    if len(x) <= 1:
        return 0.0
    return float(np.sum((x[:-1] * x[1:]) < 0) / (len(x) - 1))

def waveform_length(x):
    if len(x) <= 1:
        return 0.0
    return float(np.sum(np.abs(np.diff(x))))

def crest_factor(x):
    rms = np.sqrt(np.mean(x**2)) if len(x) else 0.0
    if rms == 0.0:
        return 0.0
    return float(np.max(np.abs(x)) / rms)

def impulse_factor(x):
    mean_abs = np.mean(np.abs(x)) if len(x) else 0.0
    if mean_abs == 0.0:
        return 0.0
    return float(np.max(np.abs(x)) / mean_abs)

def shape_factor(x):
    mean_abs = np.mean(np.abs(x)) if len(x) else 0.0
    rms = np.sqrt(np.mean(x**2)) if len(x) else 0.0
    if mean_abs == 0.0:
        return 0.0
    return float(rms / mean_abs)

def margin_factor(x):
    rms = np.sqrt(np.mean(x**2)) if len(x) else 0.0
    mean_sqrt_abs = np.mean(np.sqrt(np.abs(x))) if len(x) else 0.0
    if mean_sqrt_abs == 0.0:
        return 0.0
    return float(np.max(np.abs(x)) / (mean_sqrt_abs**2 + 1e-12))

def hjorth_params(x):
    activity = np.var(x) if len(x) else 0.0
    if len(x) < 2:
        return float(activity), 0.0, 0.0
    dx = np.diff(x)
    var_dx = np.var(dx)
    mobility = np.sqrt(var_dx / (activity + 1e-12))
    if len(dx) < 2:
        return float(activity), float(mobility), 0.0
    ddx = np.diff(dx)
    mobility_dx = np.sqrt(np.var(ddx) / (var_dx + 1e-12))
    complexity = mobility_dx / (mobility + 1e-12)
    return float(activity), float(mobility), float(complexity)

def sample_entropy(x, m=2, r=None, max_len=5000):
    if len(x) > max_len:
        step = int(np.ceil(len(x)/max_len))
        x = x[::step]
    x = np.asarray(x, dtype=float)
    if r is None:
        r = 0.2 * np.std(x) if np.std(x) > 0 else 0.0
    if r == 0.0 or len(x) <= m + 1:
        return 0.0
    def _phi(m_):
        N = len(x) - m_ + 1
        if N <= 0:
            return 0
        X = np.array([x[i:i+m_] for i in range(N)])
        C = 0
        for i in range(N):
            d = np.max(np.abs(X - X[i]), axis=1)
            C += np.sum(d <= r) - 1
        return C / (N * (N - 1))
    try:
        phi_m = _phi(m)
        phi_m1 = _phi(m+1)
        if phi_m == 0:
            return 0.0
        return float(-np.log(phi_m1 / (phi_m + 1e-12) + 1e-12))
    except Exception:
        return 0.0

def permutation_entropy(x, order=3, delay=1, max_len=5000):
    if len(x) > max_len:
        step = int(np.ceil(len(x)/max_len))
        x = x[::step]
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < order * delay:
        return 0.0
    patterns = {}
    for i in range(n - (order - 1) * delay):
        window = x[i:(i + order * delay):delay]
        key = tuple(np.argsort(window))
        patterns[key] = patterns.get(key, 0) + 1
    counts = np.array(list(patterns.values()), dtype=float)
    p = counts / np.sum(counts)
    return safe_entropy(p)

def higuchi_fd(x, kmax=6, max_len=5000):
    if len(x) > max_len:
        step = int(np.ceil(len(x)/max_len))
        x = x[::step]
    x = np.asarray(x, dtype=float)
    N = len(x)
    if N < 2:
        return 0.0
    L = []
    k_vals = range(1, kmax+1)
    for k in k_vals:
        Lk = []
        for m in range(k):
            idxs = np.arange(m, N, k)
            if len(idxs) < 2:
                continue
            Lm = np.sum(np.abs(np.diff(x[idxs]))) * (N - 1) / (len(idxs) * k)
            Lk.append(Lm)
        if len(Lk):
            L.append(np.mean(Lk))
    if len(L) < 2:
        return 0.0
    logk = np.log(1.0 / np.array(list(k_vals))[:len(L)])
    logL = np.log(np.array(L))
    try:
        slope, _ = np.polyfit(logk, logL, 1)
        return float(slope)
    except Exception:
        return 0.0

def katz_fd(x):
    x = np.asarray(x, dtype=float)
    N = len(x)
    if N < 2:
        return 0.0
    L = np.sum(np.abs(np.diff(x)))
    d = np.max(np.abs(x - x[0]))
    if d == 0:
        return 0.0
    return float(np.log10(N) / (np.log10(N) + np.log10(L / d + 1e-12)))

def teager_energy(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 3:
        return 0.0, 0.0
    psi = x[1:-1]**2 - x[:-2] * x[2:]
    return float(np.mean(psi)), float(np.var(psi))

# ----------------------------
# Frequency-Domain Feature Functions (Enhancement 1)
# ----------------------------
def spectral_features_fft(x):
    """FFT-based spectral features"""
    if len(x) < 2:
        return {
            'fft_mean': 0.0, 'fft_std': 0.0, 'fft_max': 0.0,
            'spec_centroid': 0.0, 'spec_bandwidth': 0.0, 'spec_rolloff_85': 0.0,
            'spec_entropy': 0.0, 'spec_flatness': 0.0, 'spec_slope': 0.0,
            'dom_freq_bin': 0.0
        }
    X = np.fft.rfft(x)
    mag = np.abs(X)
    if np.sum(mag) == 0:
        mag = mag + 1e-12
    freqs = np.arange(len(mag))
    centroid = np.sum(freqs * mag) / np.sum(mag)
    spread = np.sqrt(np.sum(((freqs - centroid) ** 2) * mag) / np.sum(mag))
    cumsum = np.cumsum(mag)
    roll_idx = np.searchsorted(cumsum, 0.85 * cumsum[-1])
    rolloff = float(roll_idx)
    p = mag / np.sum(mag)
    spec_ent = safe_entropy(p)
    geom = np.exp(np.mean(np.log(mag + 1e-12)))
    arith = np.mean(mag)
    flatness = float(geom / (arith + 1e-12))
    valid = (freqs[1:] > 0) & (mag[1:] > 0)
    if np.any(valid):
        try:
            slope, _ = np.polyfit(np.log(freqs[1:][valid]), np.log(mag[1:][valid]), 1)
        except Exception:
            slope = 0.0
    else:
        slope = 0.0
    dom_bin = int(np.argmax(mag))
    return {
        'fft_mean': float(np.mean(mag)),
        'fft_std': float(np.std(mag)),
        'fft_max': float(np.max(mag)),
        'spec_centroid': float(centroid),
        'spec_bandwidth': float(spread),
        'spec_rolloff_85': rolloff,
        'spec_entropy': float(spec_ent),
        'spec_flatness': float(flatness),
        'spec_slope': float(slope),
        'dom_freq_bin': float(dom_bin)
    }

def welch_bandpowers(x, fs=1.0, nperseg=None, nbands=5):
    """Welch PSD band power features"""
    if len(x) < 8:
        return {f'bandpower_{i}': 0.0 for i in range(nbands)}
    if nperseg is None:
        nperseg = min(1024, len(x))
    f, Pxx = welch(x, fs=fs, nperseg=nperseg, scaling='density', noverlap=nperseg//2)
    if len(f) < 2:
        return {f'bandpower_{i}': 0.0 for i in range(nbands)}
    bands = np.linspace(f[0], f[-1], nbands + 1)
    features = {}
    for i in range(nbands):
        idx = (f >= bands[i]) & (f < bands[i+1]) if i < nbands-1 else (f >= bands[i]) & (f <= bands[i+1])
        bp = np.trapz(Pxx[idx], f[idx]) if np.any(idx) else 0.0
        features[f'bandpower_{i}'] = float(bp)
    return features

def stft_spectral_flux(x, fs=1.0, nperseg=None):
    """STFT-based spectral flux"""
    if len(x) < 8:
        return 0.0
    if nperseg is None:
        nperseg = min(256, len(x)//4 if len(x) >= 64 else len(x))
    nperseg = max(nperseg, 32)
    f, t, Zxx = stft(x, fs=fs, nperseg=nperseg)
    mag = np.abs(Zxx)
    if mag.shape[1] < 2:
        return 0.0
    flux = np.sqrt(np.sum((np.diff(mag, axis=1))**2, axis=0))
    return float(np.mean(flux))


# ----------------------------
# Custom Kernel Machine Implementations
# ----------------------------
class KernelLogisticRegression:
    """Kernel Logistic Regression using RBF kernel"""
    def __init__(self, gamma=1.0, C=1.0, max_iter=1000):
        self.gamma = gamma
        self.C = C
        self.max_iter = max_iter
        self.classes_ = None

    def _rbf_kernel(self, X1, X2):
        sq_dists = np.sum(X1**2, axis=1).reshape(-1, 1) + np.sum(X2**2, axis=1) - 2 * np.dot(X1, X2.T)
        return np.exp(-self.gamma * sq_dists)

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.classes_ = np.unique(y)
        self.n_classes = len(self.classes_)
        if self.n_classes == 2:
            y_binary = np.where(y == self.classes_[0], -1, 1)
            self.support_vectors_ = X
            self.alpha_ = self._fit_binary(X, y_binary)
        else:
            self.support_vectors_ = X
            self.alpha_ = {}
            for i, class_label in enumerate(self.classes_):
                y_binary = np.where(y == class_label, 1, -1)
                self.alpha_[class_label] = self._fit_binary(X, y_binary)
        return self

    def _fit_binary(self, X, y):
        n_samples = X.shape[0]
        K = self._rbf_kernel(X, X)
        alpha = np.random.normal(0, 0.01, n_samples)
        learning_rate = 0.01
        for iteration in range(self.max_iter):
            f = np.dot(K, alpha)
            prob = 1 / (1 + np.exp(-y * f))
            gradient = -np.dot(K, y * (1 - prob)) + self.C * alpha
            alpha -= learning_rate * gradient
            if iteration % 100 == 0:
                loss = np.sum(np.log(1 + np.exp(-y * f))) + 0.5 * self.C * np.dot(alpha, np.dot(K, alpha))
                if iteration > 0 and abs(prev_loss - loss) < 1e-6:
                    break
                prev_loss = loss
        return alpha

    def predict(self, X):
        X = np.array(X)
        if self.n_classes == 2:
            K = self._rbf_kernel(X, self.support_vectors_)
            scores = np.dot(K, self.alpha_)
            predictions = np.where(scores >= 0, self.classes_[1], self.classes_[0])
        else:
            scores_dict = {}
            for class_label in self.classes_:
                K = self._rbf_kernel(X, self.support_vectors_)
                scores_dict[class_label] = np.dot(K, self.alpha_[class_label])
            predictions = []
            for i in range(X.shape[0]):
                best_class = max(self.classes_, key=lambda c: scores_dict[c][i])
                predictions.append(best_class)
            predictions = np.array(predictions)
        return predictions

    def predict_proba(self, X):
        X = np.array(X)
        if self.n_classes == 2:
            K = self._rbf_kernel(X, self.support_vectors_)
            scores = np.dot(K, self.alpha_)
            prob_pos = 1 / (1 + np.exp(-scores))
            return np.column_stack([1 - prob_pos, prob_pos])
        else:
            scores_matrix = np.zeros((X.shape[0], self.n_classes))
            for i, class_label in enumerate(self.classes_):
                K = self._rbf_kernel(X, self.support_vectors_)
                scores_matrix[:, i] = np.dot(K, self.alpha_[class_label])
            exp_scores = np.exp(scores_matrix - np.max(scores_matrix, axis=1, keepdims=True))
            probabilities = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            return probabilities

    def get_params(self, deep=True):
        return {'gamma': self.gamma, 'C': self.C, 'max_iter': self.max_iter}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self


class LSSVM:
    """Least-Squares Support Vector Machine"""
    def __init__(self, gamma=1.0, kernel='rbf', sigma=1.0):
        self.gamma = gamma
        self.kernel = kernel
        self.sigma = sigma
        self.classes_ = None

    def _kernel_matrix(self, X1, X2):
        if self.kernel == 'rbf':
            sq_dists = np.sum(X1**2, axis=1).reshape(-1, 1) + np.sum(X2**2, axis=1) - 2 * np.dot(X1, X2.T)
            return np.exp(-sq_dists / (2 * self.sigma**2))
        elif self.kernel == 'linear':
            return np.dot(X1, X2.T)
        elif self.kernel == 'poly':
            return (np.dot(X1, X2.T) + 1)**2
        else:
            raise ValueError(f"Unsupported kernel: {self.kernel}")

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.classes_ = np.unique(y)
        self.n_classes = len(self.classes_)
        if self.n_classes == 2:
            y_binary = np.where(y == self.classes_[0], -1, 1)
            self.X_train = X
            self.alpha_, self.b_ = self._fit_binary(X, y_binary)
        else:
            self.X_train = X
            self.alpha_ = {}
            self.b_ = {}
            for class_label in self.classes_:
                y_binary = np.where(y == class_label, 1, -1)
                alpha, b = self._fit_binary(X, y_binary)
                self.alpha_[class_label] = alpha
                self.b_[class_label] = b
        return self

    def _fit_binary(self, X, y):
        n_samples = X.shape[0]
        K = self._kernel_matrix(X, X)
        A = np.zeros((n_samples + 1, n_samples + 1))
        A[0, 1:] = 1
        A[1:, 0] = 1
        A[1:, 1:] = K + np.eye(n_samples) / self.gamma
        b_vec = np.zeros(n_samples + 1)
        b_vec[1:] = y
        try:
            solution = np.linalg.solve(A, b_vec)
            b = solution[0]
            alpha = solution[1:]
        except np.linalg.LinAlgError:
            solution = np.linalg.lstsq(A, b_vec, rcond=None)[0]
            b = solution[0]
            alpha = solution[1:]
        return alpha, b

    def predict(self, X):
        X = np.array(X)
        if self.n_classes == 2:
            K = self._kernel_matrix(X, self.X_train)
            scores = np.dot(K, self.alpha_) + self.b_
            predictions = np.where(scores >= 0, self.classes_[1], self.classes_[0])
        else:
            scores_dict = {}
            for class_label in self.classes_:
                K = self._kernel_matrix(X, self.X_train)
                scores_dict[class_label] = np.dot(K, self.alpha_[class_label]) + self.b_[class_label]
            predictions = []
            for i in range(X.shape[0]):
                best_class = max(self.classes_, key=lambda c: scores_dict[c][i])
                predictions.append(best_class)
            predictions = np.array(predictions)
        return predictions

    def get_params(self, deep=True):
        return {'gamma': self.gamma, 'kernel': self.kernel, 'sigma': self.sigma}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self


class RelevanceVectorMachine:
    """Simplified Relevance Vector Machine implementation"""
    def __init__(self, kernel='rbf', gamma=1.0, alpha_init=1.0, beta_init=1.0, max_iter=100):
        self.kernel = kernel
        self.gamma = gamma
        self.alpha_init = alpha_init
        self.beta_init = beta_init
        self.max_iter = max_iter
        self.classes_ = None

    def _kernel_matrix(self, X1, X2):
        if self.kernel == 'rbf':
            sq_dists = np.sum(X1**2, axis=1).reshape(-1, 1) + np.sum(X2**2, axis=1) - 2 * np.dot(X1, X2.T)
            return np.exp(-self.gamma * sq_dists)
        elif self.kernel == 'linear':
            return np.dot(X1, X2.T)
        else:
            raise ValueError(f"Unsupported kernel: {self.kernel}")

    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.classes_ = np.unique(y)
        self.n_classes = len(self.classes_)
        if self.n_classes == 2:
            y_binary = np.where(y == self.classes_[0], 0, 1)
            self.X_train = X
            self.weights_, self.relevance_vectors_ = self._fit_binary(X, y_binary)
        else:
            self.X_train = X
            self.weights_ = {}
            self.relevance_vectors_ = {}
            for class_label in self.classes_:
                y_binary = np.where(y == class_label, 1, 0)
                weights, rv_indices = self._fit_binary(X, y_binary)
                self.weights_[class_label] = weights
                self.relevance_vectors_[class_label] = rv_indices
        return self

    def _fit_binary(self, X, y):
        n_samples = X.shape[0]
        phi = np.column_stack([np.ones(n_samples), self._kernel_matrix(X, X)])
        alpha = np.full(phi.shape[1], self.alpha_init)
        beta = self.beta_init
        for iteration in range(self.max_iter):
            S_inv = np.diag(alpha) + beta * np.dot(phi.T, phi)
            try:
                S = np.linalg.inv(S_inv)
                m = beta * np.dot(S, np.dot(phi.T, y))
            except np.linalg.LinAlgError:
                S = np.linalg.pinv(S_inv)
                m = beta * np.dot(S, np.dot(phi.T, y))
            gamma = 1 - alpha * np.diag(S)
            alpha_new = gamma / (m**2 + 1e-12)
            relevant = alpha_new < 1e6
            if np.sum(relevant) < 2:
                break
            alpha = alpha_new
            if iteration > 10 and np.allclose(alpha, alpha_new, rtol=1e-3):
                break
        relevant_indices = np.where(relevant)[0]
        return m[relevant], relevant_indices

    def predict(self, X):
        X = np.array(X)
        if self.n_classes == 2:
            phi = np.column_stack([np.ones(X.shape[0]), self._kernel_matrix(X, self.X_train)])
            scores = np.dot(phi[:, self.relevance_vectors_], self.weights_)
            predictions = np.where(scores >= 0, self.classes_[1], self.classes_[0])
        else:
            scores_dict = {}
            for class_label in self.classes_:
                phi = np.column_stack([np.ones(X.shape[0]), self._kernel_matrix(X, self.X_train)])
                scores_dict[class_label] = np.dot(phi[:, self.relevance_vectors_[class_label]],
                                                  self.weights_[class_label])
            predictions = []
            for i in range(X.shape[0]):
                best_class = max(self.classes_, key=lambda c: scores_dict[c][i])
                predictions.append(best_class)
            predictions = np.array(predictions)
        return predictions

    def get_params(self, deep=True):
        return {'kernel': self.kernel, 'gamma': self.gamma, 'alpha_init': self.alpha_init,
                'beta_init': self.beta_init, 'max_iter': self.max_iter}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self


# ----------------------------
# Main Classification Pipeline
# ----------------------------
class EnhancedSVMPipeline:
    def __init__(self, data_path, sampling_rate=1.0, output_root="outputs"):
        self.data_path = data_path
        self.data = []
        self.labels = []
        self.label_encoder = LabelEncoder()
        self.fs = float(sampling_rate)

        # Output dirs
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = os.path.join(output_root, f"run_{ts}")
        self.fig_dir = os.path.join(self.output_dir, "figures")
        self.tab_dir = os.path.join(self.output_dir, "tables")
        self.model_dir = os.path.join(self.output_dir, "models")

        os.makedirs(self.fig_dir, exist_ok=True)
        os.makedirs(self.tab_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)

        self.feature_names = None
        self.expected_classes = ['Bridge', 'Other', 'RailJoint', 'Turnout']

    def _save_df(self, df, name):
        path = os.path.join(self.tab_dir, f"{name}.csv")
        df.to_csv(path, index=False)
        print(f"Saved table: {path}")

    def _save_fig(self, fig, name):
        path = os.path.join(self.fig_dir, f"{name}.png")
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved figure: {path}")

    # ----------------------------
    # Data Loading
    # ----------------------------
    def explore_directory(self):
        print(f"Exploring directory: {self.data_path}")
        if not os.path.exists(self.data_path):
            print(f"ERROR: Directory {self.data_path} does not exist!")
            return None, None

        csv_files = glob.glob(os.path.join(self.data_path, "*.csv"))
        if not csv_files:
            print("No CSV files found in the directory!")
            return None, None

        print(f"Found {len(csv_files)} CSV files")

        file_groups = {cls: {'CH1': [], 'CH2': []} for cls in self.expected_classes}
        file_groups['Unknown'] = {'CH1': [], 'CH2': []}

        for file in csv_files:
            filename = os.path.basename(file)
            class_name = 'Unknown'
            if 'bridge' in filename.lower():
                class_name = 'Bridge'
            elif 'other' in filename.lower():
                class_name = 'Other'
            elif 'railjoint' in filename.lower():
                class_name = 'RailJoint'
            elif 'turnout' in filename.lower():
                class_name = 'Turnout'

            channel = 'CH1' if 'CH1' in filename else ('CH2' if 'CH2' in filename else None)
            if channel:
                file_groups[class_name][channel].append(filename)

        for category, channels in file_groups.items():
            if channels['CH1'] or channels['CH2']:
                print(f"\n{category}: CH1={len(channels['CH1'])}, CH2={len(channels['CH2'])}")

        return csv_files, file_groups

    def pair_ch1_ch2_files(self, file_groups):
        print("\nPairing CH1 and CH2 files...")
        paired_files = []

        for class_name, channels in file_groups.items():
            if class_name == 'Unknown':
                continue

            ch1_files = channels['CH1']
            ch2_files = channels['CH2']
            ch1_dict, ch2_dict = {}, {}

            for file in ch1_files:
                parts = file.replace('.csv', '').split('_CH1_')
                if len(parts) == 2:
                    identifier = parts[1]
                    ch1_dict[identifier] = file

            for file in ch2_files:
                parts = file.replace('.csv', '').split('_CH2_')
                if len(parts) == 2:
                    identifier = parts[1]
                    ch2_dict[identifier] = file

            common_identifiers = set(ch1_dict.keys()) & set(ch2_dict.keys())
            for identifier in sorted(common_identifiers):
                paired_files.append({
                    'class': class_name,
                    'identifier': identifier,
                    'ch1_file': ch1_dict[identifier],
                    'ch2_file': ch2_dict[identifier]
                })

        print(f"Total paired files: {len(paired_files)}")
        return paired_files

    def load_paired_data(self, paired_files):
        print("\nLoading paired CH1/CH2 data (Timestamp,Value format)...")
        loaded_count = 0

        for pair in paired_files:
            try:
                ch1_path = os.path.join(self.data_path, pair['ch1_file'])
                ch2_path = os.path.join(self.data_path, pair['ch2_file'])

                ch1_df = pd.read_csv(ch1_path)
                ch2_df = pd.read_csv(ch2_path)

                def extract_value_col(df):
                    for col in df.columns:
                        if col.lower() in ['value', 'values']:
                            return pd.to_numeric(df[col], errors='coerce').values
                    for col in df.columns:
                        if col.lower() in ['data', 'signal', 'amplitude']:
                            return pd.to_numeric(df[col], errors='coerce').values
                    if len(df.columns) >= 2:
                        return pd.to_numeric(df.iloc[:, 1], errors='coerce').values
                    return None

                ch1_data = extract_value_col(ch1_df)
                ch2_data = extract_value_col(ch2_df)

                if ch1_data is None or ch2_data is None:
                    continue

                v1, v2 = np.asarray(ch1_data, dtype=float), np.asarray(ch2_data, dtype=float)
                valid = np.isfinite(v1) & np.isfinite(v2)
                v1, v2 = v1[valid], v2[valid]

                if len(v1) == 0 or len(v2) == 0:
                    continue

                L = min(len(v1), len(v2))
                v1, v2 = v1[:L], v2[:L]

                time_series = np.column_stack([v1, v2]).astype(np.float64)
                self.data.append(time_series)
                self.labels.append(pair['class'])
                loaded_count += 1

                if loaded_count <= 3:
                    print(f" + {pair['class']} {pair['identifier']}: shape {time_series.shape}")

            except Exception as e:
                print(f" x Error loading {pair['class']} {pair['identifier']}: {e}")

        print(f"\nLoaded {loaded_count} paired samples")
        if loaded_count:
            unique_labels, counts = np.unique(self.labels, return_counts=True)
            print("Class distribution:", dict(zip(unique_labels, counts)))

        for cls in self.expected_classes:
            if cls not in self.labels:
                print(f"Note: No samples found for class '{cls}' in this segment.")

        return loaded_count > 0

    def load_data_segments(self):
        print("Loading segmented CH1/CH2 data...")
        csv_files, file_groups = self.explore_directory()
        if not csv_files:
            return False
        paired_files = self.pair_ch1_ch2_files(file_groups)
        if not paired_files:
            print("No paired files found!")
            return False
        return self.load_paired_data(paired_files)

    # ----------------------------
    # Feature Extraction (Enhancement 1: includes frequency-domain)
    # ----------------------------
    def _features_single_channel(self, x, prefix):
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        feats = {}

        if len(x) == 0:
            base = {
                'mean': 0, 'std': 0, 'var': 0, 'min': 0, 'max': 0, 'median': 0,
                'skew': 0, 'kurtosis': 0, 'p25': 0, 'p75': 0, 'iqr': 0,
                'zcr': 0, 'waveform_len': 0, 'rms': 0, 'energy': 0, 'peak2peak': 0,
                'num_peaks': 0, 'crest_factor': 0, 'impulse_factor': 0, 'shape_factor': 0,
                'margin_factor': 0, 'hjorth_activity': 0, 'hjorth_mobility': 0,
                'hjorth_complexity': 0, 'sampen': 0, 'perment': 0, 'higuchi_fd': 0,
                'katz_fd': 0, 'teager_mean': 0, 'teager_var': 0, 'acf_lag1': 0,
                'acf_max': 0, 'acf_max_lag': 0,
                # Frequency-domain features
                'fft_mean': 0, 'fft_std': 0, 'fft_max': 0,
                'spec_centroid': 0, 'spec_bandwidth': 0, 'spec_rolloff_85': 0,
                'spec_entropy': 0, 'spec_flatness': 0, 'spec_slope': 0,
                'dom_freq_bin': 0,
                'bandpower_0': 0, 'bandpower_1': 0, 'bandpower_2': 0,
                'bandpower_3': 0, 'bandpower_4': 0,
                'spectral_flux': 0,
            }
            return {f"{prefix}_{k}": float(v) for k, v in base.items()}

        # Time domain features
        feats['mean'] = float(np.mean(x))
        feats['std'] = safe_std(x)
        feats['var'] = safe_var(x)
        feats['min'] = float(np.min(x))
        feats['max'] = float(np.max(x))
        feats['median'] = float(np.median(x))
        feats['skew'] = safe_skew(x)
        feats['kurtosis'] = safe_kurtosis(x)
        feats['p25'] = safe_percentile(x, 25)
        feats['p75'] = safe_percentile(x, 75)
        feats['iqr'] = feats['p75'] - feats['p25']
        feats['zcr'] = zero_crossing_rate(x)
        feats['waveform_len'] = waveform_length(x)
        feats['rms'] = float(np.sqrt(np.mean(x**2)))
        feats['energy'] = float(np.sum(x**2))
        feats['peak2peak'] = float(np.ptp(x))

        peaks, _ = find_peaks(x, prominence=np.std(x) * 0.5 if np.std(x) > 0 else 0.0)
        feats['num_peaks'] = float(len(peaks))

        feats['crest_factor'] = crest_factor(x)
        feats['impulse_factor'] = impulse_factor(x)
        feats['shape_factor'] = shape_factor(x)
        feats['margin_factor'] = margin_factor(x)

        a, m, c = hjorth_params(x)
        feats['hjorth_activity'] = a
        feats['hjorth_mobility'] = m
        feats['hjorth_complexity'] = c

        feats['sampen'] = sample_entropy(x, m=2)
        feats['perment'] = permutation_entropy(x, order=3, delay=1)
        feats['higuchi_fd'] = higuchi_fd(x, kmax=6)
        feats['katz_fd'] = katz_fd(x)

        te_mean, te_var = teager_energy(x)
        feats['teager_mean'] = te_mean
        feats['teager_var'] = te_var

        # Autocorrelation features
        if len(x) >= 2:
            acf = np.correlate(x - np.mean(x), x - np.mean(x), mode='full')
            acf = acf[len(acf)//2:]
            if acf[0] != 0:
                acf = acf / (acf[0] + 1e-12)
            feats['acf_lag1'] = float(acf[1]) if len(acf) > 1 else 0.0
            if len(acf) > 1:
                lag = int(np.argmax(acf[1:]) + 1)
                feats['acf_max'] = float(np.max(acf[1:]))
                feats['acf_max_lag'] = float(lag)
            else:
                feats['acf_max'] = 0.0
                feats['acf_max_lag'] = 0.0
        else:
            feats['acf_lag1'] = 0.0
            feats['acf_max'] = 0.0
            feats['acf_max_lag'] = 0.0

        # --- Enhancement 1: Frequency-domain features ---
        fft_feats = spectral_features_fft(x)
        feats.update(fft_feats)

        bp_feats = welch_bandpowers(x, fs=self.fs, nperseg=None, nbands=5)
        feats.update(bp_feats)

        feats['spectral_flux'] = stft_spectral_flux(x, fs=self.fs)

        return {f"{prefix}_{k}": float(v) for k, v in feats.items()}

    def _features_cross_channel(self, x1, x2):
        feats = {}
        if len(x1) == 0 or len(x2) == 0:
            return {'ch_corr': 0.0, 'ch_xcorr_max': 0.0, 'ch_xcorr_lag': 0.0, 'energy_ratio': 0.0}

        x1 = x1 - np.mean(x1)
        x2 = x2 - np.mean(x2)

        num = np.dot(x1, x2)
        den = np.sqrt(np.dot(x1, x1) * np.dot(x2, x2) + 1e-12)
        feats['ch_corr'] = float(num / den)

        try:
            xcorr = correlate(x1, x2, mode='full')
            lags = np.arange(-len(x1)+1, len(x2))
            idx = int(np.argmax(np.abs(xcorr)))
            feats['ch_xcorr_max'] = float(xcorr[idx] / (np.sqrt(np.sum(x1**2)*np.sum(x2**2)) + 1e-12))
            feats['ch_xcorr_lag'] = float(lags[idx])
        except Exception:
            feats['ch_xcorr_max'] = 0.0
            feats['ch_xcorr_lag'] = 0.0

        e1 = float(np.sum(x1**2))
        e2 = float(np.sum(x2**2))
        feats['energy_ratio'] = float(e1 / (e2 + 1e-12))

        return feats

    def extract_features(self, time_series):
        ts = np.asarray(time_series, dtype=float)
        ts = ts[np.all(np.isfinite(ts), axis=1)]
        if len(ts) == 0:
            ch1 = np.array([])
            ch2 = np.array([])
        else:
            ch1 = ts[:, 0]
            ch2 = ts[:, 1]

        feats_ch1 = self._features_single_channel(ch1, "ch1")
        feats_ch2 = self._features_single_channel(ch2, "ch2")
        feats_cross = self._features_cross_channel(ch1, ch2)

        feats = {**feats_ch1, **feats_ch2, **{f"cross_{k}": v for k, v in feats_cross.items()}}

        for k, v in feats.items():
            if not np.isfinite(v):
                feats[k] = 0.0

        return feats

    # ----------------------------
    # Feature Selection (Enhancement 2: SVM-RFE with corr 0.90)
    # ----------------------------
    def remove_correlated_features(self, X, feature_names, threshold=0.90):
        """Remove features highly correlated with others (threshold 0.90)."""
        print(f"Removing features with correlation > {threshold}...")

        corr_matrix = np.corrcoef(X.T)
        corr_matrix = np.abs(corr_matrix)

        upper_tri = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
        high_corr_pairs = np.where((corr_matrix > threshold) & upper_tri)

        features_to_remove = set()
        for i, j in zip(high_corr_pairs[0], high_corr_pairs[1]):
            features_to_remove.add(j)

        features_to_keep = [i for i in range(len(feature_names)) if i not in features_to_remove]
        X_filtered = X[:, features_to_keep]
        feature_names_filtered = [feature_names[i] for i in features_to_keep]

        print(f"Removed {len(features_to_remove)} highly correlated features")
        print(f"Remaining features: {len(feature_names_filtered)}")

        removed_features = [feature_names[i] for i in features_to_remove]
        max_len = max(len(removed_features), len(feature_names_filtered))
        corr_analysis = pd.DataFrame({
            'removed_features': removed_features + [''] * (max_len - len(removed_features)),
            'remaining_features': feature_names_filtered + [''] * (max_len - len(feature_names_filtered))
        })
        self._save_df(corr_analysis, "correlation_analysis")

        return X_filtered, feature_names_filtered

    def svm_rfe_selection(self, X, y, feature_names, min_features=15):
        """SVM-RFE feature selection using linear SVM (Enhancement 2)."""
        print(f"Performing SVM-RFE feature selection...")

        try:
            svm_estimator = LinearSVC(C=1.0, class_weight='balanced', max_iter=5000, random_state=42, dual='auto')

            cv_folds = min(5, min(np.bincount(y)))
            cv_folds = max(2, cv_folds)

            rfecv = RFECV(
                estimator=svm_estimator,
                step=1,
                cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
                scoring='f1_macro',
                min_features_to_select=min_features,
                n_jobs=-1
            )

            rfecv.fit(X, y)

            selected_mask = rfecv.support_
            selected_indices = np.where(selected_mask)[0]
            X_selected = X[:, selected_mask]
            feature_names_selected = [feature_names[i] for i in selected_indices]
            rankings = rfecv.ranking_

            print(f"Optimal number of features: {rfecv.n_features_}")
            print(f"Selected {len(feature_names_selected)} features via SVM-RFE")

            # Save RFE results
            rfe_results = pd.DataFrame({
                'feature': feature_names,
                'ranking': rankings,
                'selected': selected_mask
            }).sort_values('ranking')
            self._save_df(rfe_results, "svm_rfe_feature_selection")

            # Plot RFE CV scores
            fig, ax = plt.subplots(figsize=(10, 6))
            n_features_range = range(min_features, len(feature_names) + 1)
            cv_scores = rfecv.cv_results_['mean_test_score']
            ax.plot(n_features_range, cv_scores, 'b-', linewidth=2)
            ax.fill_between(
                n_features_range,
                cv_scores - rfecv.cv_results_['std_test_score'],
                cv_scores + rfecv.cv_results_['std_test_score'],
                alpha=0.2
            )
            ax.axvline(x=rfecv.n_features_, color='r', linestyle='--',
                       label=f'Optimal: {rfecv.n_features_} features')
            ax.set_xlabel('Number of Features')
            ax.set_ylabel('F1 Macro (CV)')
            ax.set_title('SVM-RFE: Cross-Validation Score vs Number of Features')
            ax.legend()
            ax.grid(True, alpha=0.3)
            self._save_fig(fig, "svm_rfe_cv_scores")

            return X_selected, feature_names_selected

        except Exception as e:
            print(f"SVM-RFE failed: {e}. Using all features.")
            return X, feature_names

    def apply_feature_selection(self, X, y, feature_names):
        """Apply correlation filtering + SVM-RFE."""
        print("\n" + "="*50)
        print("APPLYING FEATURE SELECTION (Correlation + SVM-RFE)")
        print("="*50)

        # Step 1: Remove highly correlated features (threshold=0.90)
        X_filtered, feature_names_filtered = self.remove_correlated_features(
            X, feature_names, threshold=0.90
        )

        # Step 2: SVM-RFE on remaining features
        X_selected, feature_names_selected = self.svm_rfe_selection(
            X_filtered, y, feature_names_filtered, min_features=15
        )

        print(f"\nFinal feature set: {len(feature_names_selected)} features")
        print(f"Original feature set: {len(feature_names)} features")
        print(f"Reduction: {len(feature_names) - len(feature_names_selected)} features removed")

        return X_selected, feature_names_selected

    # ----------------------------
    # SHAP Analysis
    # ----------------------------
    def _compute_shap_values(self, model, X_train, X_test, model_name, max_samples=100):
        print(f"Computing SHAP values for {model_name}...")
        try:
            n_background = min(50, len(X_train))
            n_explain = min(max_samples, len(X_test))
            background_idx = np.random.choice(len(X_train), n_background, replace=False)
            explain_idx = np.random.choice(len(X_test), n_explain, replace=False)
            X_background = X_train[background_idx]
            X_explain = X_test[explain_idx]

            if hasattr(model, 'predict_proba'):
                def model_predict(X):
                    proba = model.predict_proba(X)
                    if proba.shape[1] < len(self.label_encoder.classes_):
                        padded_proba = np.zeros((proba.shape[0], len(self.label_encoder.classes_)))
                        padded_proba[:, :proba.shape[1]] = proba
                        return padded_proba
                    return proba
                explainer = shap.Explainer(model_predict, X_background)
            else:
                explainer = shap.Explainer(model.predict, X_background)

            shap_values = explainer(X_explain)
            return shap_values, X_explain
        except Exception as e:
            print(f"SHAP computation failed for {model_name}: {e}")
            return None, None

    def _plot_shap_summary(self, shap_values, X_explain, model_name):
        if shap_values is None:
            return
        try:
            class_names = list(self.label_encoder.classes_)

            plt.figure(figsize=(12, 10))
            shap.summary_plot(
                shap_values, X_explain, feature_names=self.feature_names,
                plot_type="bar", show=False, max_display=20
            )
            plt.title(f'{model_name} - SHAP Feature Importance', fontsize=14, fontweight='bold', pad=20)
            plt.xlabel('Mean |SHAP Value|', fontsize=12)
            plt.tight_layout()
            plt.subplots_adjust(bottom=0.15, left=0.3)
            self._save_fig(plt.gcf(), f"{model_name}_shap_summary_bar")

            plt.figure(figsize=(12, 10))
            if hasattr(shap_values, 'values') and len(shap_values.values.shape) == 3:
                n_classes = shap_values.values.shape[2]
                fig, axes = plt.subplots(2, 2, figsize=(20, 16))
                axes = axes.flatten()
                for class_idx in range(min(n_classes, 4)):
                    class_shap_values = shap_values.values[:, :, class_idx]
                    class_explanation = shap.Explanation(
                        values=class_shap_values,
                        base_values=shap_values.base_values[:, class_idx] if hasattr(shap_values, 'base_values') else None,
                        data=X_explain, feature_names=self.feature_names
                    )
                    plt.sca(axes[class_idx])
                    shap.summary_plot(class_explanation, show=False, max_display=15, plot_size=None)
                    axes[class_idx].set_title(f'{model_name} - SHAP: {class_names[class_idx]}',
                                              fontsize=12, fontweight='bold')
                for idx in range(n_classes, len(axes)):
                    axes[idx].set_visible(False)
                plt.tight_layout()
                self._save_fig(fig, f"{model_name}_shap_summary_multiclass")
            else:
                shap.summary_plot(shap_values, X_explain, feature_names=self.feature_names,
                                  show=False, max_display=20)
                plt.title(f'{model_name} - SHAP Summary Plot', fontsize=14, fontweight='bold', pad=20)
                plt.tight_layout()
                plt.subplots_adjust(left=0.3)
                self._save_fig(plt.gcf(), f"{model_name}_shap_summary_beeswarm")

            # Save SHAP values as CSV
            if hasattr(shap_values, 'values'):
                if len(shap_values.values.shape) == 3:
                    mean_abs_shap = np.abs(shap_values.values).mean(axis=(0, 2))
                    shap_df = pd.DataFrame({
                        'feature': self.feature_names,
                        'mean_abs_shap_value': mean_abs_shap
                    })
                    for class_idx, class_name in enumerate(class_names):
                        class_mean_shap = shap_values.values[:, :, class_idx].mean(axis=0)
                        shap_df[f'mean_shap_{class_name}'] = class_mean_shap
                        shap_df[f'abs_mean_shap_{class_name}'] = np.abs(class_mean_shap)
                else:
                    mean_shap = shap_values.values.mean(axis=0)
                    shap_df = pd.DataFrame({
                        'feature': self.feature_names,
                        'mean_shap_value': mean_shap,
                        'abs_mean_shap': np.abs(mean_shap)
                    })

                sort_col = 'mean_abs_shap_value' if 'mean_abs_shap_value' in shap_df.columns else 'abs_mean_shap'
                shap_df = shap_df.sort_values(sort_col, ascending=False)
                self._save_df(shap_df, f"{model_name}_shap_values")

        except Exception as e:
            print(f"SHAP plotting failed for {model_name}: {e}")
            import traceback
            traceback.print_exc()

    # ----------------------------
    # Model Definitions (Enhancement 3: RobustScaler, Enhancement 10: no DL)
    # ----------------------------
    def _define_ml_models(self):
        """Define margin-based and kernel machine models with RobustScaler."""
        models = []

        # C-Support Vector Classification with different kernels
        models.append(("C_SVC_Linear", SVC(kernel='linear', class_weight='balanced', probability=True, random_state=42),
                        {'C': (1e-3, 1e3)}))
        models.append(("C_SVC_RBF", SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42),
                        {'C': (1e-3, 1e3), 'gamma': (1e-4, 1e1)}))
        models.append(("C_SVC_Poly", SVC(kernel='poly', class_weight='balanced', probability=True, random_state=42),
                        {'C': (1e-3, 1e3), 'degree': [2, 3, 4, 5], 'gamma': (1e-4, 1e1)}))
        models.append(("C_SVC_Sigmoid", SVC(kernel='sigmoid', class_weight='balanced', probability=True, random_state=42),
                        {'C': (1e-3, 1e3), 'gamma': (1e-4, 1e1), 'coef0': (-1.0, 1.0)}))

        # Nu-SVC
        models.append(("Nu_SVC_RBF", NuSVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42),
                        {'nu': (0.01, 0.99), 'gamma': (1e-4, 1e1)}))
        models.append(("Nu_SVC_Linear", NuSVC(kernel='linear', class_weight='balanced', probability=True, random_state=42),
                        {'nu': (0.01, 0.99)}))
        models.append(("Nu_SVC_Poly", NuSVC(kernel='poly', class_weight='balanced', probability=True, random_state=42),
                        {'nu': (0.01, 0.99), 'degree': [2, 3, 4], 'gamma': (1e-4, 1e1)}))

        # Least-Squares SVM
        models.append(("LS_SVM_RBF", LSSVM(kernel='rbf'),
                        {'gamma': (1e-3, 1e3), 'sigma': (0.1, 10.0)}))
        models.append(("LS_SVM_Linear", LSSVM(kernel='linear'),
                        {'gamma': (1e-3, 1e3)}))
        models.append(("LS_SVM_Poly", LSSVM(kernel='poly'),
                        {'gamma': (1e-3, 1e3)}))

        # Kernel Logistic Regression
        models.append(("Kernel_LogReg_RBF", KernelLogisticRegression(),
                        {'gamma': (1e-3, 1e2), 'C': (1e-3, 1e2), 'max_iter': [500, 1000, 2000]}))

        # Relevance Vector Machine
        models.append(("RVM_RBF", RelevanceVectorMachine(kernel='rbf'),
                        {'gamma': (1e-3, 1e2), 'alpha_init': (1e-3, 1e1), 'max_iter': [50, 100, 200]}))
        models.append(("RVM_Linear", RelevanceVectorMachine(kernel='linear'),
                        {'alpha_init': (1e-3, 1e1), 'max_iter': [50, 100, 200]}))

        # Logistic Regression baselines
        models.append(("LogisticRegression_L2", LogisticRegression(penalty='l2', class_weight='balanced', max_iter=2000, random_state=42),
                        {'C': (1e-3, 1e2), 'solver': ['liblinear', 'saga']}))
        models.append(("LogisticRegression_L1", LogisticRegression(penalty='l1', class_weight='balanced', max_iter=2000, solver='saga', random_state=42),
                        {'C': (1e-3, 1e2)}))

        return models

    # ----------------------------
    # Optuna Hyperparameter Optimization (Enhancement 5)
    # ----------------------------
    def _optuna_tune(self, model_template, param_space, X_train, y_train, n_trials=50):
        """Use Optuna TPE for hyperparameter tuning with RobustScaler."""
        scaler = RobustScaler()

        def objective(trial):
            params = {}
            for param_name, param_range in param_space.items():
                if isinstance(param_range, tuple) and len(param_range) == 2:
                    if isinstance(param_range[0], float):
                        params[param_name] = trial.suggest_float(param_name, param_range[0], param_range[1], log=True)
                    else:
                        params[param_name] = trial.suggest_float(param_name, float(param_range[0]), float(param_range[1]), log=True)
                elif isinstance(param_range, list):
                    if all(isinstance(v, int) for v in param_range):
                        params[param_name] = trial.suggest_categorical(param_name, param_range)
                    else:
                        params[param_name] = trial.suggest_categorical(param_name, param_range)

            try:
                import copy
                model = copy.deepcopy(model_template)
                model.set_params(**params)

                pipe = Pipeline([("scaler", RobustScaler()), ("clf", model)])

                cv_folds = min(5, min(np.bincount(y_train)))
                cv_folds = max(2, cv_folds)
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

                scores = []
                for train_idx, val_idx in cv.split(X_train, y_train):
                    X_tr, X_val = X_train[train_idx], X_train[val_idx]
                    y_tr, y_val = y_train[train_idx], y_train[val_idx]
                    pipe.fit(X_tr, y_tr)
                    y_pred = pipe.predict(X_val)
                    scores.append(f1_score(y_val, y_pred, average='macro', zero_division=0))

                return np.mean(scores)

            except Exception as e:
                return 0.0

        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=42)
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        return study.best_params, study

    # ----------------------------
    # Metrics & Plotting Helpers
    # ----------------------------
    def _compute_metrics(self, y_true, y_pred, y_prob=None, labels=None):
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'kappa': cohen_kappa_score(y_true, y_pred)
        }
        if y_prob is not None and len(np.unique(y_true)) > 1:
            try:
                y_true_oh = to_categorical(y_true, num_classes=len(labels))
                auc_ovr = roc_auc_score(y_true_oh, y_prob, average='macro', multi_class='ovr')
                auc_ovo = roc_auc_score(y_true_oh, y_prob, average='macro', multi_class='ovo')
                metrics['roc_auc_ovr_macro'] = auc_ovr
                metrics['roc_auc_ovo_macro'] = auc_ovo
            except Exception:
                pass
        return metrics

    def _measure_computational_cost(self, func, *args, **kwargs):
        process = psutil.Process()
        initial_memory = process.memory_info().rss / 1024 / 1024
        initial_cpu_time = process.cpu_times()
        start_time = time.time()
        start_cpu_time = time.process_time()
        result = func(*args, **kwargs)
        end_time = time.time()
        end_cpu_time = time.process_time()
        final_memory = process.memory_info().rss / 1024 / 1024
        final_cpu_time = process.cpu_times()
        wall_time = end_time - start_time
        cpu_time = end_cpu_time - start_cpu_time
        memory_used = final_memory - initial_memory
        cost_metrics = {
            'wall_time_seconds': wall_time,
            'cpu_time_seconds': cpu_time,
            'memory_used_mb': memory_used,
            'peak_memory_mb': final_memory
        }
        return result, cost_metrics

    def _plot_computational_costs(self, df_costs, model_type):
        if df_costs.empty:
            return
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.flatten()

            ax1 = axes[0]
            ax1.bar(df_costs['model_name'], df_costs['training_time_seconds'], color='skyblue')
            ax1.set_title('Training Time Comparison')
            ax1.set_ylabel('Time (seconds)')
            ax1.tick_params(axis='x', rotation=45)

            ax2 = axes[1]
            ax2.bar(df_costs['model_name'], df_costs['prediction_time_seconds'], color='lightgreen')
            ax2.set_title('Prediction Time Comparison')
            ax2.set_ylabel('Time (seconds)')
            ax2.tick_params(axis='x', rotation=45)

            ax3 = axes[2]
            ax3.bar(df_costs['model_name'], df_costs['peak_memory_mb'], color='lightcoral')
            ax3.set_title('Peak Memory Usage Comparison')
            ax3.set_ylabel('Memory (MB)')
            ax3.tick_params(axis='x', rotation=45)

            ax4 = axes[3]
            ax4.bar(df_costs['model_name'], df_costs['total_time_seconds'], color='gold')
            ax4.set_title('Total Time Comparison')
            ax4.set_ylabel('Time (seconds)')
            ax4.tick_params(axis='x', rotation=45)

            plt.tight_layout()
            self._save_fig(fig, f"{model_type}_computational_costs")
        except Exception as e:
            print(f"Error plotting computational costs: {e}")

    def _plot_confusion(self, y_true, y_pred, title, fname):
        all_labels = list(range(len(self.label_encoder.classes_)))
        cm = confusion_matrix(y_true, y_pred, labels=all_labels)
        class_names = list(self.label_encoder.classes_)
        df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(df_cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar_kws={'label': 'Count'})
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=12)

        accuracy = accuracy_score(y_true, y_pred)
        ax.text(0.02, 0.98, f'Accuracy: {accuracy:.3f}', transform=ax.transAxes, fontsize=10,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        plt.tight_layout()
        self._save_fig(fig, fname)

        df_cm_save = df_cm.copy()
        df_cm_save.reset_index(inplace=True)
        df_cm_save.rename(columns={'index': 'True_Label'}, inplace=True)
        self._save_df(df_cm_save, f"{fname}_raw")

    def _plot_roc_pr_curves(self, y_true, y_prob, prefix):
        labels = self.label_encoder.classes_
        n_classes = len(labels)
        if y_prob is None or n_classes < 2:
            return
        if y_prob.shape[1] != n_classes:
            return

        y_true_oh = to_categorical(y_true, num_classes=n_classes)
        colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']

        # ROC
        fig, ax = plt.subplots(figsize=(10, 8))
        for i in range(n_classes):
            try:
                fpr, tpr, _ = roc_curve(y_true_oh[:, i], y_prob[:, i])
                auc_i = roc_auc_score(y_true_oh[:, i], y_prob[:, i])
                color = colors[i % len(colors)]
                ax.plot(fpr, tpr, label=f"{labels[i]} (AUC={auc_i:.3f})", color=color, linewidth=2)
            except Exception:
                continue
        try:
            fpr_micro, tpr_micro, _ = roc_curve(y_true_oh.ravel(), y_prob.ravel())
            auc_micro = roc_auc_score(y_true_oh, y_prob, average='micro', multi_class='ovr')
            ax.plot(fpr_micro, tpr_micro, label=f"Micro Average (AUC={auc_micro:.3f})",
                    color='black', linestyle='--', linewidth=2)
        except Exception:
            pass
        ax.plot([0, 1], [0, 1], 'k:', lw=1, alpha=0.5)
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves - One vs Rest', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        self._save_fig(fig, f"{prefix}_roc")

        # PR
        fig, ax = plt.subplots(figsize=(10, 8))
        for i in range(n_classes):
            try:
                prec, rec, _ = precision_recall_curve(y_true_oh[:, i], y_prob[:, i])
                ap = np.trapz(prec[::-1], rec[::-1])
                color = colors[i % len(colors)]
                ax.plot(rec, prec, label=f"{labels[i]} (AP={ap:.3f})", color=color, linewidth=2)
            except Exception:
                continue
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title('Precision-Recall Curves', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        self._save_fig(fig, f"{prefix}_pr")

    def _bootstrap_ci_accuracy(self, y_true, y_pred, B=1000):
        n = len(y_true)
        rng = np.random.default_rng(42)
        accs = []
        for _ in range(B):
            idx = rng.integers(0, n, n)
            accs.append(accuracy_score(y_true[idx], y_pred[idx]))
        lo, hi = np.percentile(accs, [2.5, 97.5])
        return float(np.mean(accs)), float(lo), float(hi)

    def train_test_split_stratified_safe(self, X, y, test_size=0.2, random_state=42):
        unique_classes, class_counts = np.unique(y, return_counts=True)
        min_samples_needed = int(1 / test_size) + 1
        classes_with_few_samples = unique_classes[class_counts < min_samples_needed]
        if len(classes_with_few_samples) > 0:
            print(f"Warning: Classes {[self.label_encoder.classes_[c] for c in classes_with_few_samples]} have few samples.")
            return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=None)
        else:
            return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)

    # ----------------------------
    # SVM-Specific Analysis (Enhancement 7)
    # ----------------------------
    def _analyze_svm_specifics(self, model, X_train, X_test, y_train, y_test, model_name):
        """Analyze SVM-specific properties: support vectors, margins, calibration."""
        print(f"  SVM-specific analysis for {model_name}...")
        svm_analysis = {}

        # 1. Support Vector Analysis
        clf = model.named_steps['clf'] if hasattr(model, 'named_steps') else model
        if hasattr(clf, 'support_vectors_'):
            n_sv = clf.n_support_ if hasattr(clf, 'n_support_') else len(clf.support_vectors_)
            total_samples = len(X_train)
            sv_ratio = np.sum(n_sv) / total_samples if isinstance(n_sv, np.ndarray) else n_sv / total_samples

            svm_analysis['n_support_vectors'] = int(np.sum(n_sv)) if isinstance(n_sv, np.ndarray) else int(n_sv)
            svm_analysis['sv_ratio'] = float(sv_ratio)
            svm_analysis['n_support_per_class'] = n_sv.tolist() if isinstance(n_sv, np.ndarray) else [int(n_sv)]

            print(f"    Support vectors: {svm_analysis['n_support_vectors']} ({sv_ratio:.1%} of training data)")
            if isinstance(n_sv, np.ndarray):
                for i, count in enumerate(n_sv):
                    class_name = self.label_encoder.classes_[i] if i < len(self.label_encoder.classes_) else f"Class_{i}"
                    print(f"      {class_name}: {count} SVs")

        # 2. Margin Width Analysis (for linear kernels)
        if hasattr(clf, 'coef_'):
            try:
                w = clf.coef_
                margin_width = 2.0 / np.linalg.norm(w, axis=1)
                svm_analysis['margin_widths'] = margin_width.tolist()
                print(f"    Margin widths: {[f'{m:.4f}' for m in margin_width[:5]]}")
            except Exception:
                pass

        # 3. Decision Function Values (for distance-to-boundary analysis)
        if hasattr(clf, 'decision_function'):
            try:
                scaler = model.named_steps['scaler'] if hasattr(model, 'named_steps') else None
                X_test_scaled = scaler.transform(X_test) if scaler else X_test
                decision_values = clf.decision_function(X_test_scaled)
                svm_analysis['decision_function_mean'] = float(np.mean(np.abs(decision_values)))
                svm_analysis['decision_function_std'] = float(np.std(np.abs(decision_values)))
            except Exception:
                pass

        # 4. Calibration Curve (Enhancement 7c)
        if hasattr(model, 'predict_proba'):
            try:
                y_prob = model.predict_proba(X_test)
                n_classes = y_prob.shape[1]
                class_names = list(self.label_encoder.classes_)

                fig, ax = plt.subplots(figsize=(10, 8))
                for i in range(n_classes):
                    y_binary = (y_test == i).astype(int)
                    if np.sum(y_binary) < 2:
                        continue
                    prob_true, prob_pred = calibration_curve(y_binary, y_prob[:, i], n_bins=10, strategy='uniform')
                    ax.plot(prob_pred, prob_true, marker='o', label=f'{class_names[i]}', linewidth=2)

                ax.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
                ax.set_xlabel('Mean Predicted Probability', fontsize=12)
                ax.set_ylabel('Fraction of Positives', fontsize=12)
                ax.set_title(f'{model_name} - Calibration Curve', fontsize=14, fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                self._save_fig(fig, f"{model_name}_calibration_curve")
            except Exception as e:
                print(f"    Calibration curve failed: {e}")

        # Save SVM analysis
        if svm_analysis:
            svm_df = pd.DataFrame([svm_analysis])
            svm_df['model_name'] = model_name
            self._save_df(svm_df, f"{model_name}_svm_analysis")

        return svm_analysis

    # ----------------------------
    # Learning Curves (Enhancement 9)
    # ----------------------------
    def _plot_learning_curves(self, model, X, y, model_name):
        """Plot learning curves showing data efficiency."""
        print(f"  Computing learning curves for {model_name}...")
        try:
            cv_folds = min(5, min(np.bincount(y)))
            cv_folds = max(2, cv_folds)

            train_sizes, train_scores, val_scores = learning_curve(
                model, X, y,
                train_sizes=np.linspace(0.1, 1.0, 10),
                cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
                scoring='f1_macro',
                n_jobs=-1,
                random_state=42
            )

            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)

            fig, ax = plt.subplots(figsize=(10, 7))
            ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
            ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='orange')
            ax.plot(train_sizes, train_mean, 'o-', color='blue', label='Training score', linewidth=2)
            ax.plot(train_sizes, val_mean, 'o-', color='orange', label='Validation score', linewidth=2)
            ax.set_xlabel('Training Set Size', fontsize=12)
            ax.set_ylabel('F1 Macro Score', fontsize=12)
            ax.set_title(f'{model_name} - Learning Curve', fontsize=14, fontweight='bold')
            ax.legend(loc='lower right', fontsize=11)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            self._save_fig(fig, f"{model_name}_learning_curve")

            # Save learning curve data
            lc_df = pd.DataFrame({
                'train_size': train_sizes,
                'train_mean': train_mean,
                'train_std': train_std,
                'val_mean': val_mean,
                'val_std': val_std
            })
            self._save_df(lc_df, f"{model_name}_learning_curve_data")

        except Exception as e:
            print(f"    Learning curve failed for {model_name}: {e}")

    # ----------------------------
    # Data Preparation
    # ----------------------------
    def prepare_data_for_ml(self):
        print("Extracting features for ML models...")

        X_rows, y = [], []
        feat_names_ref = None

        for i, ts in enumerate(self.data):
            fdict = self.extract_features(ts)
            if feat_names_ref is None:
                feat_names_ref = list(fdict.keys())
            X_rows.append([fdict[n] for n in feat_names_ref])
            y.append(self.labels[i])

        X = np.array(X_rows, dtype=np.float64)

        all_possible_labels = list(set(self.expected_classes + y))
        self.label_encoder.fit(all_possible_labels)
        y_enc = self.label_encoder.transform(y)

        self.feature_names = feat_names_ref

        print(f"Feature matrix shape: {X.shape}, classes: {list(self.label_encoder.classes_)}")

        # Save raw features
        df_feat = pd.DataFrame(X, columns=self.feature_names)
        df_feat['label'] = y
        self._save_df(df_feat, "features_raw")

        # Apply feature selection (Enhancement 2: corr 0.90 + SVM-RFE)
        X, self.feature_names = self.apply_feature_selection(X, y_enc, self.feature_names)

        # Save selected features
        df_feat_selected = pd.DataFrame(X, columns=self.feature_names)
        df_feat_selected['label'] = y
        self._save_df(df_feat_selected, "features_selected")

        print(f"Final feature matrix shape after selection: {X.shape}")

        return X, y_enc

    # ----------------------------
    # Main Training Loop (Enhancements 4, 5, 6, 7, 8, 9)
    # ----------------------------
    def train_ml_models(self, X, y):
        """Train models with nested CV, Optuna, SMOTE comparison."""
        print("\n" + "="*70)
        print("TRAINING ML MODELS")
        print("Enhancement 4: SMOTE comparison | Enhancement 5: Optuna TPE")
        print("Enhancement 6: Nested CV | Enhancement 7: SVM analysis")
        print("="*70)

        labels = self.label_encoder.classes_
        X_train, X_test, y_train, y_test = self.train_test_split_stratified_safe(X, y)

        models = self._define_ml_models()
        results = []
        best_models = {}
        computational_costs = []
        all_cv_predictions = {}  # For Friedman test

        for name, model_template, param_space in models:
            print(f"\n{'='*20} {name} {'='*20}")

            # --- Enhancement 5: Optuna HPO ---
            def train_with_optuna():
                best_params, study = self._optuna_tune(
                    model_template, param_space, X_train, y_train, n_trials=50
                )
                print(f"  Best params (Optuna): {best_params}")

                # Save Optuna study
                study_df = study.trials_dataframe()
                self._save_df(study_df, f"{name}_optuna_trials")

                # Plot Optuna optimization history
                try:
                    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                    # Optimization history
                    trials = study.trials
                    values = [t.value for t in trials if t.value is not None]
                    axes[0].plot(range(len(values)), values, 'b-', alpha=0.5)
                    axes[0].scatter(range(len(values)), values, c='blue', s=20, alpha=0.7)
                    best_so_far = np.maximum.accumulate(values)
                    axes[0].plot(range(len(best_so_far)), best_so_far, 'r-', linewidth=2, label='Best so far')
                    axes[0].set_xlabel('Trial')
                    axes[0].set_ylabel('F1 Macro')
                    axes[0].set_title(f'{name} - Optuna Optimization History')
                    axes[0].legend()
                    axes[0].grid(True, alpha=0.3)

                    # Parameter importance
                    if len(study.trials) > 10:
                        importances = optuna.importance.get_param_importances(study)
                        param_names = list(importances.keys())
                        param_values = list(importances.values())
                        axes[1].barh(param_names, param_values, color='teal')
                        axes[1].set_xlabel('Importance')
                        axes[1].set_title(f'{name} - Hyperparameter Importance')
                    else:
                        axes[1].text(0.5, 0.5, 'Not enough trials\nfor importance', ha='center', va='center')
                        axes[1].set_title(f'{name} - Hyperparameter Importance')

                    plt.tight_layout()
                    self._save_fig(fig, f"{name}_optuna_history")
                except Exception as e:
                    print(f"  Optuna plot failed: {e}")

                import copy
                best_model = copy.deepcopy(model_template)
                best_model.set_params(**best_params)
                return best_model, best_params

            (tuned_model, best_params), train_cost = self._measure_computational_cost(train_with_optuna)

            # --- Enhancement 6: Nested CV ---
            print(f"  Running nested cross-validation...")
            cv_folds = min(5, min(np.bincount(y_train)))
            cv_folds = max(2, cv_folds)
            outer_cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

            # Create pipeline with RobustScaler
            pipe = Pipeline([("scaler", RobustScaler()), ("clf", tuned_model)])

            # Nested CV predictions
            try:
                cv_preds = cross_val_predict(pipe, X_train, y_train, cv=outer_cv, method='predict')
                cv_metrics = self._compute_metrics(y_train, cv_preds, labels=labels)
                print(f"  Nested CV F1 macro: {cv_metrics['f1_macro']:.4f}")
                all_cv_predictions[name] = cv_preds
            except Exception as e:
                print(f"  Nested CV failed: {e}")
                cv_metrics = {}

            # --- Train final model on full training set ---
            pipe_final = Pipeline([("scaler", RobustScaler()), ("clf", tuned_model)])

            def train_final():
                pipe_final.fit(X_train, y_train)
                return pipe_final

            pipe_final, _ = self._measure_computational_cost(train_final)

            # --- Prediction ---
            def predict_model():
                y_pred = pipe_final.predict(X_test)
                y_prob = None
                if hasattr(pipe_final, "predict_proba"):
                    try:
                        y_prob = pipe_final.predict_proba(X_test)
                        if y_prob.shape[1] != len(labels):
                            y_prob_full = np.zeros((len(y_test), len(labels)))
                            clf = pipe_final.named_steps['clf']
                            classes_in_model = clf.classes_ if hasattr(clf, 'classes_') else np.unique(y_train)
                            for i, cls in enumerate(classes_in_model):
                                if cls < len(labels):
                                    y_prob_full[:, cls] = y_prob[:, i]
                            y_prob = y_prob_full
                    except Exception as e:
                        print(f"  Error getting probabilities: {e}")
                        y_prob = None
                return y_pred, y_prob

            (y_pred, y_prob), predict_cost = self._measure_computational_cost(predict_model)

            # Computational costs
            total_cost = {
                'training_time_seconds': train_cost['wall_time_seconds'],
                'training_cpu_time_seconds': train_cost['cpu_time_seconds'],
                'training_memory_mb': train_cost['memory_used_mb'],
                'prediction_time_seconds': predict_cost['wall_time_seconds'],
                'prediction_cpu_time_seconds': predict_cost['cpu_time_seconds'],
                'prediction_memory_mb': predict_cost['memory_used_mb'],
                'total_time_seconds': train_cost['wall_time_seconds'] + predict_cost['wall_time_seconds'],
                'peak_memory_mb': max(train_cost['peak_memory_mb'], predict_cost['peak_memory_mb']),
                'model_name': name
            }
            computational_costs.append(total_cost)

            # Metrics
            met = self._compute_metrics(y_test, y_pred, y_prob, labels)
            acc_mean, acc_lo, acc_hi = self._bootstrap_ci_accuracy(y_test, y_pred, B=1000)
            met['acc_bootstrap_mean'] = acc_mean
            met['acc_bootstrap_lo'] = acc_lo
            met['acc_bootstrap_hi'] = acc_hi
            met.update(total_cost)

            # Add nested CV metrics
            for k, v in cv_metrics.items():
                met[f'nested_cv_{k}'] = v

            # Classification report
            report = classification_report(y_test, y_pred, target_names=list(labels),
                                           zero_division=0, output_dict=True,
                                           labels=list(range(len(labels))))
            df_report = pd.DataFrame(report).transpose().reset_index()
            self._save_df(df_report, f"{name}_classification_report")

            # Confusion matrix
            self._plot_confusion(y_test, y_pred, f"{name} Confusion Matrix", f"{name}_confusion")

            # ROC/PR
            self._plot_roc_pr_curves(y_test, y_prob, prefix=name)

            # Permutation importance
            try:
                r = permutation_importance(pipe_final, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1)
                importances = pd.DataFrame({
                    'feature': self.feature_names,
                    'importance_mean': r.importances_mean,
                    'importance_std': r.importances_std
                }).sort_values('importance_mean', ascending=False)
                self._save_df(importances, f"{name}_perm_importance")

                top = importances.head(20).sort_values('importance_mean', ascending=True)
                fig, ax = plt.subplots(figsize=(7, 8))
                ax.barh(top['feature'], top['importance_mean'], xerr=top['importance_std'], color='teal')
                ax.set_title(f"{name} Permutation Importance (Top 20)")
                ax.set_xlabel('Mean Importance (Decrease in Score)')
                self._save_fig(fig, f"{name}_perm_importance_top20")
            except Exception as e:
                print(f"  Permutation importance skipped: {e}")

            # SHAP Analysis
            try:
                shap_values, X_explain = self._compute_shap_values(pipe_final, X_train, X_test, name)
                if shap_values is not None:
                    self._plot_shap_summary(shap_values, X_explain, name)
                    print(f"  SHAP analysis completed for {name}")
            except Exception as e:
                print(f"  SHAP analysis failed for {name}: {e}")

            # --- Enhancement 7: SVM-specific analysis ---
            try:
                self._analyze_svm_specifics(pipe_final, X_train, X_test, y_train, y_test, name)
            except Exception as e:
                print(f"  SVM analysis failed: {e}")

            # --- Enhancement 9: Learning curves ---
            try:
                self._plot_learning_curves(pipe_final, X_train, y_train, name)
            except Exception as e:
                print(f"  Learning curves failed: {e}")

            met['model_name'] = name
            best_models[name] = pipe_final

            # Save model
            try:
                import joblib
                joblib.dump(pipe_final, os.path.join(self.model_dir, f"{name}.joblib"))
            except Exception:
                pass

            print(f"  Accuracy: {met['accuracy']:.4f} | F1 macro: {met['f1_macro']:.4f}")
            print(f"  Training time: {total_cost['training_time_seconds']:.2f}s")

            results.append({**met, **{f"param_{k}": v for k, v in best_params.items()}})

        # --- Enhancement 4: SMOTE Comparison ---
        if HAS_IMBLEARN:
            print("\n" + "="*50)
            print("SMOTE COMPARISON (Enhancement 4)")
            print("="*50)
            self._smote_comparison(X_train, y_train, X_test, y_test, models, labels)

        # --- Enhancement 8: Friedman + Nemenyi ---
        print("\n" + "="*50)
        print("STATISTICAL TESTS (Enhancement 8)")
        print("="*50)
        self._friedman_nemenyi_test(all_cv_predictions, y_train, labels)

        # Save computational costs
        df_costs = pd.DataFrame(computational_costs)
        self._save_df(df_costs, "ML_computational_costs")
        self._plot_computational_costs(df_costs, "ML")

        # Results table
        df_results = pd.DataFrame(results).sort_values('accuracy', ascending=False).reset_index(drop=True)
        self._save_df(df_results, "ML_results_summary")

        # Accuracy bar plot
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.bar(df_results['model_name'], df_results['accuracy'], color='skyblue')
        ax.set_ylim(0, 1)
        for i, v in enumerate(df_results['accuracy']):
            ax.text(i, v + 0.01, f"{v:.3f}", ha='center', va='bottom', fontsize=8)
        ax.set_title("ML Model Accuracy (Test Set)")
        ax.set_ylabel("Accuracy")
        ax.set_xticklabels(df_results['model_name'], rotation=45, ha='right')
        plt.tight_layout()
        self._save_fig(fig, "ML_accuracy_comparison")

        return best_models, df_results

    # ----------------------------
    # SMOTE Comparison (Enhancement 4)
    # ----------------------------
    def _smote_comparison(self, X_train, y_train, X_test, y_test, models, labels):
        """Run top-3 models with SMOTE and compare to without."""
        try:
            smote = SMOTE(random_state=42, k_neighbors=min(5, min(np.bincount(y_train)) - 1))
            X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
            print(f"  Original distribution: {dict(zip(*np.unique(y_train, return_counts=True)))}")
            print(f"  SMOTE distribution: {dict(zip(*np.unique(y_resampled, return_counts=True)))}")

            smote_results = []

            # Test top 3 models with SMOTE
            for name, model_template, param_space in models[:3]:
                print(f"  Testing {name} with SMOTE...")
                try:
                    import copy
                    model = copy.deepcopy(model_template)
                    pipe = Pipeline([("scaler", RobustScaler()), ("clf", model)])
                    pipe.fit(X_resampled, y_resampled)

                    y_pred = pipe.predict(X_test)
                    y_prob = None
                    if hasattr(pipe, 'predict_proba'):
                        try:
                            y_prob = pipe.predict_proba(X_test)
                            if y_prob.shape[1] != len(labels):
                                y_prob_full = np.zeros((len(y_test), len(labels)))
                                clf = pipe.named_steps['clf']
                                classes_in_model = clf.classes_ if hasattr(clf, 'classes_') else np.unique(y_resampled)
                                for i, cls in enumerate(classes_in_model):
                                    if cls < len(labels):
                                        y_prob_full[:, cls] = y_prob[:, i]
                                y_prob = y_prob_full
                        except Exception:
                            y_prob = None

                    met = self._compute_metrics(y_test, y_pred, y_prob, labels)
                    met['model_name'] = f"{name}_SMOTE"
                    smote_results.append(met)
                    print(f"    {name} with SMOTE: accuracy={met['accuracy']:.4f}, f1_macro={met['f1_macro']:.4f}")

                except Exception as e:
                    print(f"    {name} with SMOTE failed: {e}")

            if smote_results:
                df_smote = pd.DataFrame(smote_results)
                self._save_df(df_smote, "SMOTE_comparison_results")

        except Exception as e:
            print(f"  SMOTE comparison failed: {e}")

    # ----------------------------
    # Friedman + Nemenyi Test (Enhancement 8)
    # ----------------------------
    def _friedman_nemenyi_test(self, all_cv_predictions, y_true, labels):
        """Friedman test + Nemenyi post-hoc for multi-model comparison."""
        if len(all_cv_predictions) < 3:
            print("  Need at least 3 models for Friedman test. Skipping.")
            return

        try:
            model_names = list(all_cv_predictions.keys())

            # Compute per-fold accuracy for each model
            cv_folds = min(5, min(np.bincount(y_true)))
            cv_folds = max(2, cv_folds)
            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

            fold_accuracies = {name: [] for name in model_names}
            for fold_idx, (_, test_idx) in enumerate(skf.split(np.zeros(len(y_true)), y_true)):
                for name in model_names:
                    preds = all_cv_predictions[name]
                    fold_acc = accuracy_score(y_true[test_idx], preds[test_idx])
                    fold_accuracies[name].append(fold_acc)

            # Friedman test
            accuracy_arrays = [fold_accuracies[name] for name in model_names]
            stat, p_value = friedmanchisquare(*accuracy_arrays)
            print(f"  Friedman test: chi2={stat:.4f}, p={p_value:.6f}")

            friedman_df = pd.DataFrame({
                'test': ['Friedman'],
                'statistic': [stat],
                'p_value': [p_value],
                'significant_005': [p_value < 0.05]
            })
            self._save_df(friedman_df, "friedman_test_results")

            # Nemenyi post-hoc (if significant)
            if p_value < 0.05:
                print("  Friedman test significant. Running Nemenyi post-hoc...")
                try:
                    # Build data matrix for Nemenyi
                    data_matrix = np.array(accuracy_arrays).T  # shape: (n_folds, n_models)
                    data_df = pd.DataFrame(data_matrix, columns=model_names)

                    if HAS_POSTHOCS:
                        nemenyi_result = sp.posthoc_nemenyi_friedman(data_df)
                        self._save_df(nemenyi_result.reset_index(), "nemenyi_posthoc_results")

                        # Plot Nemenyi heatmap
                        fig, ax = plt.subplots(figsize=(14, 12))
                        mask = np.triu(np.ones_like(nemenyi_result, dtype=bool), k=1)
                        sns.heatmap(nemenyi_result, annot=True, fmt='.3f', cmap='RdYlGn',
                                    mask=mask, ax=ax, vmin=0, vmax=1,
                                    cbar_kws={'label': 'p-value'})
                        ax.set_title('Nemenyi Post-Hoc Test (p-values)', fontsize=14, fontweight='bold')
                        plt.tight_layout()
                        self._save_fig(fig, "nemenyi_posthoc_heatmap")
                        print("  Nemenyi post-hoc completed.")
                    else:
                        # Fallback: pairwise Wilcoxon
                        print("  scikit-posthocs not available. Using pairwise comparison fallback.")
                        pairwise_results = []
                        for i in range(len(model_names)):
                            for j in range(i+1, len(model_names)):
                                try:
                                    stat_w, p_w = stats.wilcoxon(accuracy_arrays[i], accuracy_arrays[j])
                                    pairwise_results.append({
                                        'model_A': model_names[i],
                                        'model_B': model_names[j],
                                        'wilcoxon_stat': stat_w,
                                        'p_value': p_w
                                    })
                                except Exception:
                                    pass
                        if pairwise_results:
                            self._save_df(pd.DataFrame(pairwise_results), "pairwise_wilcoxon_results")

                except Exception as e:
                    print(f"  Nemenyi post-hoc failed: {e}")
            else:
                print("  Friedman test NOT significant. No post-hoc needed.")

            # Save fold accuracies
            fold_acc_df = pd.DataFrame(fold_accuracies)
            fold_acc_df.index.name = 'fold'
            self._save_df(fold_acc_df.reset_index(), "fold_accuracies_all_models")

        except Exception as e:
            print(f"  Friedman/Nemenyi test failed: {e}")

    # ----------------------------
    # Full Pipeline
    # ----------------------------
    def run_full_pipeline(self, data_path):
        print("="*70)
        print("ENHANCED SVM CLASSIFICATION PIPELINE")
        print("Enhancements: Freq features, SVM-RFE, RobustScaler, SMOTE,")
        print("              Optuna, Nested CV, SVM analysis, Friedman/Nemenyi,")
        print("              Learning curves")
        print("="*70)

        self.data_path = data_path
        success = self.load_data_segments()
        if not success:
            print("No data loaded. Please check your file paths.")
            return None

        # Fit label encoder
        self.label_encoder.fit(self.labels)

        # Prepare ML data (with freq features + SVM-RFE selection)
        X_ml, y_ml = self.prepare_data_for_ml()

        # Train ML models (no DL - Enhancement 10)
        ml_models, ml_df = self.train_ml_models(X_ml, y_ml)

        # Save metadata
        meta = {
            "data_path": self.data_path,
            "sampling_rate": self.fs,
            "n_samples": len(self.data),
            "n_classes": len(self.label_encoder.classes_),
            "classes": list(self.label_encoder.classes_),
            "n_features_raw": len(self.feature_names) if self.feature_names else 0,
            "enhancements": [
                "frequency_domain_features",
                "svm_rfe_feature_selection_corr_0.90",
                "robust_scaler",
                "smote_comparison",
                "optuna_tpe_optimization",
                "nested_cross_validation",
                "svm_specific_analysis",
                "friedman_nemenyi_test",
                "learning_curves",
                "dl_models_removed"
            ],
            "timestamp": datetime.now().isoformat()
        }
        with open(os.path.join(self.output_dir, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

        print(f"\nPipeline finished. All outputs saved to: {self.output_dir}")
        return ml_models


# ----------------------------
# Multi-Segment Runner
# ----------------------------
class MultiSegmentRunner:
    def __init__(self, base_data_path, segments=None, sampling_rate=5000, output_root="multi_segment_outputs"):
        self.base_data_path = base_data_path
        self.segments = segments or ['3s', '1s', '0.8s', '0.4s', '0.2s']
        self.sampling_rate = sampling_rate
        self.output_root = output_root

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.main_output_dir = os.path.join(output_root, f"multi_segment_run_{ts}")
        os.makedirs(self.main_output_dir, exist_ok=True)

        self.all_results = []

    def run_all_segments(self):
        print("="*80)
        print("MULTI-SEGMENT ENHANCED SVM CLASSIFICATION")
        print("="*80)

        for segment in self.segments:
            print(f"\n{'='*20} PROCESSING SEGMENT: {segment} {'='*20}")

            segment_data_path = os.path.join(self.base_data_path, segment)

            if not os.path.exists(segment_data_path):
                print(f"WARNING: Directory {segment_data_path} does not exist! Skipping {segment}")
                continue

            segment_output_dir = os.path.join(self.main_output_dir, f"segment_{segment}")

            classifier = EnhancedSVMPipeline(
                data_path=segment_data_path,
                sampling_rate=self.sampling_rate,
                output_root=segment_output_dir
            )

            try:
                ml_models = classifier.run_full_pipeline(segment_data_path)

                results_path = os.path.join(classifier.output_dir, "tables", "ML_results_summary.csv")
                if os.path.exists(results_path):
                    df_results = pd.read_csv(results_path)
                    df_results['segment'] = segment
                    self.all_results.append(df_results)
                    print(f"Successfully processed segment {segment}")

            except Exception as e:
                print(f"Error processing segment {segment}: {e}")
                import traceback
                traceback.print_exc()
                continue

        self.create_word_summary()
        self.create_shap_comparison_summary()

        print(f"\n{'='*80}")
        print("MULTI-SEGMENT ANALYSIS COMPLETE")
        print(f"All results saved to: {self.main_output_dir}")
        print(f"{'='*80}")

    def create_word_summary(self):
        if not self.all_results:
            print("No results to summarize")
            return

        combined_df = pd.concat(self.all_results, ignore_index=True)

        doc = Document()
        doc.add_heading('Enhanced SVM Multi-Segment Classification Results', 0)
        doc.add_paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        doc.add_paragraph(f"Base data path: {self.base_data_path}")
        doc.add_paragraph(f"Segments analyzed: {', '.join(self.segments)}")
        doc.add_paragraph("Enhancements: Frequency features, SVM-RFE (corr 0.90), RobustScaler, "
                          "SMOTE comparison, Optuna TPE, Nested CV, SVM analysis, "
                          "Friedman+Nemenyi, Learning curves")

        doc.add_heading('Best Model per Segment', level=1)
        best_per_segment = combined_df.loc[combined_df.groupby('segment')['accuracy'].idxmax()]

        table = doc.add_table(rows=1, cols=5)
        table.style = 'Table Grid'
        hdr = table.rows[0].cells
        hdr[0].text = 'Segment'
        hdr[1].text = 'Best Model'
        hdr[2].text = 'Accuracy'
        hdr[3].text = 'F1 Macro'
        hdr[4].text = 'Balanced Accuracy'

        for _, row in best_per_segment.iterrows():
            cells = table.add_row().cells
            cells[0].text = str(row['segment'])
            cells[1].text = str(row['model_name'])
            cells[2].text = f"{row['accuracy']:.4f}"
            cells[3].text = f"{row['f1_macro']:.4f}"
            cells[4].text = f"{row['balanced_accuracy']:.4f}"

        doc.add_heading('Top 10 Overall Best Models', level=1)
        top_models = combined_df.nlargest(10, 'accuracy')

        table2 = doc.add_table(rows=1, cols=6)
        table2.style = 'Table Grid'
        hdr2 = table2.rows[0].cells
        hdr2[0].text = 'Rank'
        hdr2[1].text = 'Segment'
        hdr2[2].text = 'Model'
        hdr2[3].text = 'Accuracy'
        hdr2[4].text = 'F1 Macro'
        hdr2[5].text = 'Balanced Accuracy'

        for idx, (_, row) in enumerate(top_models.iterrows(), 1):
            cells = table2.add_row().cells
            cells[0].text = str(idx)
            cells[1].text = str(row['segment'])
            cells[2].text = str(row['model_name'])
            cells[3].text = f"{row['accuracy']:.4f}"
            cells[4].text = f"{row['f1_macro']:.4f}"
            cells[5].text = f"{row['balanced_accuracy']:.4f}"

        doc.add_heading('Detailed Results by Segment', level=1)
        for segment in self.segments:
            segment_data = combined_df[combined_df['segment'] == segment]
            if segment_data.empty:
                continue
            doc.add_heading(f'Segment: {segment}', level=2)

            table3 = doc.add_table(rows=1, cols=7)
            table3.style = 'Table Grid'
            hdr3 = table3.rows[0].cells
            hdr3[0].text = 'Model'
            hdr3[1].text = 'Accuracy'
            hdr3[2].text = 'F1 Macro'
            hdr3[3].text = 'F1 Weighted'
            hdr3[4].text = 'Precision'
            hdr3[5].text = 'Recall'
            hdr3[6].text = 'Kappa'

            for _, row in segment_data.sort_values('accuracy', ascending=False).iterrows():
                cells = table3.add_row().cells
                cells[0].text = str(row['model_name'])
                cells[1].text = f"{row['accuracy']:.4f}"
                cells[2].text = f"{row['f1_macro']:.4f}"
                cells[3].text = f"{row['f1_weighted']:.4f}"
                cells[4].text = f"{row['precision_macro']:.4f}"
                cells[5].text = f"{row['recall_macro']:.4f}"
                cells[6].text = f"{row['kappa']:.4f}"

        word_path = os.path.join(self.main_output_dir, "Enhanced_SVM_Results_Summary.docx")
        doc.save(word_path)
        print(f"Word document saved: {word_path}")

        csv_path = os.path.join(self.main_output_dir, "Combined_Results_All_Segments.csv")
        combined_df.to_csv(csv_path, index=False)
        print(f"Combined CSV saved: {csv_path}")

    def create_shap_comparison_summary(self):
        print("Creating SHAP comparison summary...")
        try:
            shap_summary_data = []
            for segment in self.segments:
                segment_output_dir = os.path.join(self.main_output_dir, f"segment_{segment}")
                tables_dir = os.path.join(segment_output_dir, "run_*", "tables")
                run_dirs = glob.glob(tables_dir)
                if not run_dirs:
                    continue
                tables_dir = run_dirs[0]
                shap_files = glob.glob(os.path.join(tables_dir, "*_shap_values.csv"))
                for shap_file in shap_files:
                    try:
                        model_name = os.path.basename(shap_file).replace("_shap_values.csv", "")
                        shap_df = pd.read_csv(shap_file)
                        shap_df['segment'] = segment
                        shap_df['model'] = model_name
                        shap_summary_data.append(shap_df)
                    except Exception:
                        continue

            if not shap_summary_data:
                print("No SHAP data found to summarize")
                return

            all_shap_df = pd.concat(shap_summary_data, ignore_index=True)
            shap_combined_path = os.path.join(self.main_output_dir, "Combined_SHAP_Analysis.csv")
            all_shap_df.to_csv(shap_combined_path, index=False)
            print(f"Combined SHAP analysis saved: {shap_combined_path}")

            # Top features plot
            sort_col = 'mean_abs_shap_value' if 'mean_abs_shap_value' in all_shap_df.columns else 'abs_mean_shap'
            if sort_col in all_shap_df.columns:
                feature_importance = all_shap_df.groupby('feature')[sort_col].mean().sort_values(ascending=False)
                top_features = feature_importance.head(20)

                fig, ax = plt.subplots(figsize=(12, 8))
                top_features.plot(kind='barh', ax=ax, color='lightblue')
                ax.set_title('Top 20 Features by Mean |SHAP| (All Segments & Models)')
                ax.set_xlabel('Mean |SHAP Value|')
                plt.tight_layout()
                fig.savefig(os.path.join(self.main_output_dir, "SHAP_Top_Features_Overall.png"),
                            dpi=300, bbox_inches='tight')
                plt.close(fig)

        except Exception as e:
            print(f"Error creating SHAP comparison: {e}")


# ----------------------------


# ---------------------------------------------------------------------------
# Command-line entry point
# ---------------------------------------------------------------------------
def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Enhanced SVM / kernel-machine benchmark for railway "
                    "vibration segments.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir", required=True,
        help="Directory holding one subdirectory per segment length "
             "(e.g. 0.2s, 0.4s, 0.8s, 1s, 3s)",
    )
    parser.add_argument(
        "--output-dir", default="outputs",
        help="Directory for figures, tables, and models",
    )
    parser.add_argument(
        "--segments", nargs="+",
        default=["0.2s", "0.4s", "0.8s", "1s", "3s"],
        help="Segment subdirectories to process, in order",
    )
    parser.add_argument(
        "--sampling-rate", type=int, default=5000,
        help="Sampling rate of the vibration recordings, in Hz",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.isdir(args.data_dir):
        raise SystemExit(
            f"Data directory not found: {args.data_dir}\n"
            f"It should contain one subdirectory per segment length, "
            f"e.g. {args.data_dir}{os.sep}1s"
        )

    runner = MultiSegmentRunner(
        base_data_path=args.data_dir,
        segments=args.segments,
        sampling_rate=args.sampling_rate,
        output_root=args.output_dir,
    )
    runner.run_all_segments()


if __name__ == "__main__":
    main()
