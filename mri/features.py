"""Baseline B1: handcrafted intensity / texture / HOG features (label-free, so
they can be computed once for all slices without leakage)."""
import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from skimage.feature import graycomatrix, graycoprops, hog
from skimage.transform import resize

_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]


def handcrafted_one(x512):
    x = np.asarray(x512, dtype=np.float32)
    s = resize(x, (128, 128), anti_aliasing=True)
    hist = np.histogram(s, bins=32, range=(0, 1))[0] / s.size
    first = [s.mean(), s.std(), stats.skew(s.ravel()), stats.kurtosis(s.ravel()),
             -(hist[hist > 0] * np.log2(hist[hist > 0])).sum(), *np.percentile(s, [10, 25, 50, 75, 90])]
    q = np.clip((s * 31).astype(np.uint8), 0, 31)
    glcm = graycomatrix(q, [1, 3], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32,
                        symmetric=True, normed=True)
    tex = [graycoprops(glcm, p).mean(axis=1) for p in _PROPS]  # mean over angles
    h = hog(resize(x, (64, 64), anti_aliasing=True), orientations=9,
            pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    return np.concatenate([first, np.concatenate(tex), h]).astype(np.float32)


def handcrafted_all(x512, n_jobs=-1):
    return np.stack(Parallel(n_jobs=n_jobs)(delayed(handcrafted_one)(x512[i]) for i in range(len(x512))))
