import pytest
import re
from profuse.evaluation.cafa_configs import CafaConfigs, CAFA_DEFAULTS

class TestCafaConfigs:

    def test_validate_cafa_metrics_all_supported(self):
        # Should not raise for all supported metrics
        metrics = list(CafaConfigs.CAFA_METRIC_CHOICES.keys())
        CafaConfigs.validate_cafa_metrics(metrics, cafa_param={"ia": str(CAFA_DEFAULTS.IA_PATH)})

    @pytest.mark.parametrize(
        "cafa_param, metrics, raises_error",
        [
            ({}, ["Smin"], True),
            ({"th_step": 0.01}, ["wSmin"], True),
            ({"norm": "cafa"}, ["wFmax"], True),
            ({"prop": "max"}, ["Smin"], True),
            ({"ia": str(CAFA_DEFAULTS.IA_PATH)}, ["Smin","wFmax"], False),
            ({}, ["Fmax"], False),
            ({"th_step": 0.01}, ["Fmax","AUPR","Coverage","Threshold"], False),
            ({"ia": str(CAFA_DEFAULTS.IA_PATH)}, ["Fmax","AUPR","Coverage","Threshold"], False),
        ]
    )
    def test_validate_cafa_metrics_parametrized(self, cafa_param, metrics, raises_error):
        error_msg = "'w'(wFmax etc.)  and 's'(smin etc.) metrics require an IA file. Please provide the 'IA' file parameter in CAFA parameters."
        if raises_error:
            with pytest.raises(ValueError, match=re.escape(error_msg)):
                CafaConfigs.validate_cafa_metrics(metrics, cafa_param=cafa_param)
        else:
            CafaConfigs.validate_cafa_metrics(metrics, cafa_param=cafa_param)

    def test_validate_cafa_metrics_unsupported_metric(self):
        metrics = ["NotAMetric"]
        pattern = re.escape(f"Unsupported CAFA metric: '{metrics[0]}'. Valid options are: {list(CafaConfigs.CAFA_METRIC_CHOICES.keys())}")
        with pytest.raises(ValueError, match=pattern):
            CafaConfigs.validate_cafa_metrics(metrics, cafa_param={})

    def test_validate_cafa_param_valid(self):
        param_list = ["th_step=0.01", "norm=cafa", "prop=max", f"ia={str(CAFA_DEFAULTS.IA_PATH)}"]
        result = CafaConfigs.validate_cafa_param(param_list)
        assert result["th_step"] == 0.01
        assert result["norm"] == "cafa"
        assert result["prop"] == "max"
        assert result["ia"] == str(CAFA_DEFAULTS.IA_PATH)

    @pytest.mark.parametrize("param_list, expected_msg", [
        (["th_step", "norm=cafa", "prop=max"], "Invalid format: 'th_step'. Use key=value"),
        (["threads", "norm=cafa"], "Invalid format: 'threads'. Use key=value"),
    ])
    def test_validate_cafa_param_invalid_format(self, param_list, expected_msg):
        with pytest.raises(ValueError, match=expected_msg):
            CafaConfigs.validate_cafa_param(param_list)

    @pytest.mark.parametrize("param_list", [
        (["foo=bar"]),
        (["bar=baz"]),
    ])
    def test_validate_cafa_param_unsupported_param(self, param_list):
        with pytest.raises(ValueError, match="Unsupported CAFA parameter"):
            CafaConfigs.validate_cafa_param(param_list)

    @pytest.mark.parametrize("param_list, expected_msg", [
        (["norm=invalid"], f"Invalid value for 'norm'. Must be one of: {CafaConfigs.VALID_CHOICES['norm']}"),
        (["prop=unknown"], f"Invalid value for 'prop'. Must be one of: {CafaConfigs.VALID_CHOICES['prop']}"),
    ])
    def test_validate_cafa_param_invalid_value(self, param_list, expected_msg):
        with pytest.raises(ValueError, match=expected_msg):
            CafaConfigs.validate_cafa_param(param_list)

    @pytest.mark.parametrize("param_list, expected", [
        (["threads=2"], 2),
        (["max_terms=5"], 5),
    ])
    def test_validate_cafa_param_type_cast(self, param_list, expected):
        result = CafaConfigs.validate_cafa_param(param_list)
        assert list(result.values())[0] == expected

    @pytest.mark.parametrize(
        "metrics, cafa_param",
        [
            ([], {}),
            (["Fmax"], {}),
        ]
    )
    def test_check_weighted_s_metrics_requires_ia_edge_cases(self, metrics, cafa_param):
        # Should not raise for empty metrics or no cafa_param
        CafaConfigs.check_weighted_s_metrics_requires_ia(metrics, cafa_param=cafa_param)

    def test_validate_cafa_metrics_empty(self):
        # Should not raise
        CafaConfigs.validate_cafa_metrics([], cafa_param={})

    def test_validate_all_cafa_metrics_supported(self):
        """Test that all supported CAFA metrics are validated without error when required parameters are present."""
        metrics = list(CafaConfigs.CAFA_METRIC_CHOICES.keys())
        # Provide IA file for weighted metrics
        cafa_param = {"ia": str(CAFA_DEFAULTS.IA_PATH)}
        CafaConfigs.validate_cafa_metrics(metrics, cafa_param=cafa_param)
