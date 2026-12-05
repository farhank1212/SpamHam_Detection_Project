"""GaussianNB cannot read sparse matrices. This step turns the sparse TF-IDF output into a
dense array. It is only used for that one model, which therefore gets a small vocabulary
(see config/model.yaml) so the dense matrix stays a few hundred MB instead of many GB.
Must stay a module-level class so the pipeline can be unpickled.
"""
from sklearn.base import BaseEstimator, TransformerMixin


class ToDense(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.toarray() if hasattr(X, "toarray") else X
