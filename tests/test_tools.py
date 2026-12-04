"""工具层单测：注册、校验、执行、异常隔离。"""
import pytest

from src.tools import build_default_registry


@pytest.fixture()
def registry():
    return build_default_registry()


def test_default_tools_registered(registry):
    assert set(registry.names) == {"calculator", "weather_mock", "search_mock", "unit_convert"}


def test_calculator_basic(registry):
    result = registry.execute("calculator", {"expression": "(3+4)*5"})
    assert result.ok and result.data == "35"


def test_calculator_rejects_code_injection(registry):
    result = registry.execute("calculator", {"expression": "__import__('os').system('ls')"})
    assert not result.ok
    assert "不支持的表达式结构" in result.error


def test_unknown_tool_returns_error(registry):
    result = registry.execute("no_such_tool", {})
    assert not result.ok
    assert "工具不存在" in result.error


def test_missing_required_argument(registry):
    result = registry.execute("weather_mock", {})
    assert not result.ok
    assert "参数" in result.error


def test_weather_supported_city(registry):
    result = registry.execute("weather_mock", {"city": "南京"})
    assert result.ok and "18" in result.data


def test_weather_unsupported_city(registry):
    result = registry.execute("weather_mock", {"city": "拉萨"})
    assert not result.ok and "没有" in result.error


def test_unit_convert_temperature(registry):
    assert registry.execute("unit_convert", {"value": 100, "from_unit": "C", "to_unit": "F"}).data == "212F"
    assert registry.execute("unit_convert", {"value": 212, "from_unit": "F", "to_unit": "C"}).data == "100C"


def test_describe_contains_schema(registry):
    text = registry.describe()
    assert "calculator" in text and "expression" in text
