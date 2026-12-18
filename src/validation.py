
from sklearn.model_selection import train_test_split


def create_eta_validation_split(X, y):
    """
    Create the fixed validation split used throughout
    Part B ETA model experiments.

    80% of the training data is used for model fitting.
    20% is reserved for validation.

    The random state ensures that the same rows are
    selected whenever this function is reused.
    """

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )
