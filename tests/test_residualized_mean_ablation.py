import numpy as np

from benchmarks.studies.run_ablation import _scores
from benchmarks.studies.run_residualized_mean_ablation import _mean_scores


def test_residual_scoring_equals_scoring_translated_predictive_atoms():
    from scipy.sparse import csr_matrix

    weights = csr_matrix(np.array([[0.25, 0.75], [0.6, 0.4]]))
    residual_train = np.array([[-1.0], [2.0]])
    test_mean = np.array([[5.0], [-3.0]])
    Y_test = np.array([[6.0], [-4.0]])
    residual_scores = _scores(weights, residual_train, Y_test - test_mean)

    predicted_mean = np.asarray(weights @ residual_train) + test_mean
    translated_rmse = np.sqrt(np.mean((Y_test - predicted_mean) ** 2))
    translated_crps = []
    dense_weights = weights.toarray()
    for row in range(weights.shape[0]):
        atoms = residual_train[:, 0] + test_mean[row, 0]
        truth = Y_test[row, 0]
        first = np.sum(dense_weights[row] * np.abs(atoms - truth))
        pairwise = np.abs(atoms[:, None] - atoms[None, :])
        second = 0.5 * np.sum(dense_weights[row, :, None] * dense_weights[row, None, :] * pairwise)
        translated_crps.append(first - second)

    assert np.isclose(residual_scores["RMSE"], translated_rmse)
    assert np.isclose(residual_scores["CRPS"], np.mean(translated_crps))
    assert np.isclose(residual_scores["energy"], np.mean(translated_crps))


def test_point_mean_scores_match_point_distribution_losses():
    Y_true = np.array([[1.0, 2.0], [4.0, 8.0]])
    Y_pred = np.array([[0.0, 4.0], [7.0, 4.0]])

    scores = _mean_scores(Y_pred, Y_true)
    error = Y_pred - Y_true

    assert np.isclose(scores["RMSE"], np.sqrt(np.mean(error**2)))
    assert np.isclose(scores["CRPS"], np.mean(np.abs(error)))
    assert np.isclose(scores["energy"], np.mean(np.linalg.norm(error, axis=1)))
