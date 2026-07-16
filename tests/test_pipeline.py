import pytest

from iris_prediction import config
from iris_prediction.data import load_data, split_data
from iris_prediction.models import get_models
from iris_prediction.predict import predict
from iris_prediction.train import train


def test_data_shape():
    df = load_data()
    assert df.shape == (150, 5)
    assert set(df["species"].unique()) == {0, 1, 2}


def test_split_is_stratified():
    X_train, X_test, y_train, y_test = split_data(load_data())
    assert len(X_train) == 120 and len(X_test) == 30
    assert y_test.value_counts().nunique() == 1


def test_models_fit_and_predict():
    X_train, X_test, y_train, y_test = split_data(load_data())
    for name, model in get_models().items():
        model.fit(X_train, y_train)
        assert model.score(X_test, y_test) > 0.85, name


def test_train_and_predict():
    train(verbose=False)
    assert config.MODEL_PATH.exists()
    assert predict([5.1, 3.5, 1.4, 0.2])["species"] == "setosa"
    assert predict([6.7, 3.0, 5.2, 2.3])["species"] == "virginica"


def test_predict_invalid_input():
    with pytest.raises(ValueError):
        predict([1.0, 2.0])
