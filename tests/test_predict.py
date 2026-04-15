import pytest
import numpy as np
from app.predict import validate_features, predict, get_model, FEATURE_NAMES

class TestValidateFeatures:
    def test_valid_dict_features(self):
        data = {"features": {"MedInc":8.3252,"HouseAge":41.0,"AveRooms":6.984,"AveBedrms":1.024,"Population":322.0,"AveOccup":2.556,"Latitude":37.88,"Longitude":-122.23}}
        arr, errors = validate_features(data)
        assert errors is None and arr.shape == (1, 8)
    def test_valid_list_features(self):
        arr, errors = validate_features({"features": [8.3252,41.0,6.984,1.024,322.0,2.556,37.88,-122.23]})
        assert errors is None and arr.shape == (1, 8)
    def test_missing_features_key(self):
        arr, errors = validate_features({"data": [1,2,3]})
        assert arr is None and len(errors) > 0
    def test_wrong_list_length(self):
        arr, errors = validate_features({"features": [1.0, 2.0, 3.0]})
        assert arr is None and errors is not None
    def test_missing_dict_keys(self):
        arr, errors = validate_features({"features": {"MedInc": 8.0, "HouseAge": 41.0}})
        assert arr is None and errors is not None
    def test_invalid_features_type(self):
        arr, errors = validate_features({"features": "invalid"})
        assert arr is None and errors is not None

class TestPredict:
    def test_predict_returns_result(self):
        result, errors = predict({"features": [8.3252,41.0,6.984,1.024,322.0,2.556,37.88,-122.23]})
        assert errors is None and isinstance(result["prediction"], float) and result["prediction"] > 0
    def test_predict_result_format(self):
        result, errors = predict({"features": [5.0,30.0,5.5,1.1,1200.0,3.0,34.05,-118.25]})
        assert errors is None
        assert all(k in result for k in ["unit","description","features_used","input_values"])
        assert len(result["features_used"]) == 8
    def test_predict_with_invalid_data(self):
        result, errors = predict({"features": [1.0]})
        assert result is None and errors is not None

class TestGetModel:
    def test_model_loads_successfully(self):
        assert get_model() is not None
    def test_model_has_predict_method(self):
        assert hasattr(get_model(), "predict")
    def test_model_predicts_array(self):
        pred = get_model().predict(np.array([[8.3252,41.0,6.984,1.024,322.0,2.556,37.88,-122.23]]))
        assert len(pred) == 1 and pred[0] > 0

class TestFeatureNames:
    def test_feature_names_count(self):
        assert len(FEATURE_NAMES) == 8
    def test_feature_names_content(self):
        assert FEATURE_NAMES == ["MedInc","HouseAge","AveRooms","AveBedrms","Population","AveOccup","Latitude","Longitude"]
