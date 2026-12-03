from predict import predict

VALID_SPECIES = {"setosa", "versicolor", "virginica"}


def test_predict_returns_valid_species():
    result = predict([5.1, 3.5, 1.4, 0.2])
    assert str(result) in VALID_SPECIES
