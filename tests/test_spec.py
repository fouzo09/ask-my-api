from pathlib import Path

import pytest

from ask_my_api.spec import SpecError, load_spec, parse

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def shop():
    info, operations = parse(load_spec(FIXTURES / "shop.yaml"))
    return info, {op.id: op for op in operations}


def test_loads_yaml_and_reads_info(shop):
    info, _ = shop
    assert info.title == "Shop API"
    assert info.version == "2.0"
    assert info.servers == ["https://api.shop.test"]
    assert info.security_schemes == {"ApiKey": "API key in header 'X-API-KEY'"}
    assert "Base URLs: https://api.shop.test" in info.text()


def test_one_operation_per_method_and_path(shop):
    _, ops = shop
    assert set(ops) == {"GET /orders/{orderId}", "POST /refunds"}


def test_operation_parameter_overrides_path_parameter(shop):
    _, ops = shop
    params = ops["GET /orders/{orderId}"].parameters
    assert "- orderId [path, string, required]" in params
    expand = [p for p in params if p.startswith("- expand")]
    assert expand == ["- expand [query, boolean, optional]: operation level"]


def test_nested_ref_array_and_enum(shop):
    _, ops = shop
    text = ops["GET /orders/{orderId}"].full_text()
    assert "- id [string, required]" in text
    assert "- status [string one of paid, refunded, optional]" in text
    assert "- lines [array, optional]" in text
    assert "- sku [string, optional]" in text


def test_openapi_31_type_list_and_30_nullable(shop):
    _, ops = shop
    text = ops["GET /orders/{orderId}"].full_text()
    assert "- note [string | null, optional]" in text
    assert "- qty [integer | null, optional]" in text


def test_circular_ref_does_not_loop(shop):
    _, ops = shop
    text = ops["GET /orders/{orderId}"].full_text()
    assert "(recursive: same structure as Order)" in text


def test_one_of_lists_each_shape(shop):
    _, ops = shop
    text = ops["GET /orders/{orderId}"].full_text()
    assert "oneOf (one of these shapes):" in text
    assert "- card [string, optional]" in text
    assert "- iban [string, optional]" in text


def test_only_success_responses_are_detailed(shop):
    _, ops = shop
    text = ops["GET /orders/{orderId}"].full_text()
    assert "- 404: Not found" in text
    assert "- code [" not in text


def test_security_global_and_overridden(shop):
    _, ops = shop
    assert ops["GET /orders/{orderId}"].security == ["ApiKey"]
    assert ops["POST /refunds"].security == ["none"]


def test_non_json_request_body_keeps_its_content_type(shop):
    _, ops = shop
    refund = ops["POST /refunds"]
    assert refund.request_body_type == "multipart/form-data"
    assert "- proof [string (binary), optional]" in refund.request_body


def test_search_text_is_header_only(shop):
    _, ops = shop
    search = ops["GET /orders/{orderId}"].search_text()
    assert search.startswith("GET /orders/{orderId}")
    assert "Summary: Get an order" in search
    assert "Parameters:" not in search
    assert "Responses:" not in search


def test_swagger_2_is_refused():
    with pytest.raises(SpecError, match="Swagger 2.0"):
        parse(load_spec(FIXTURES / "swagger2.json"))


def test_unresolvable_ref_names_the_ref():
    with pytest.raises(SpecError, match="#/components/schemas/Missing"):
        parse(load_spec(FIXTURES / "broken_ref.json"))


def test_external_ref_is_reported():
    spec = {
        "openapi": "3.0.3",
        "info": {"title": "T", "version": "1"},
        "paths": {"/x": {"post": {"requestBody": {"content": {"application/json": {
            "schema": {"$ref": "other.yaml#/Thing"}}}}, "responses": {}}}},
    }
    _, [op] = parse(spec)
    assert op.request_body == ["- (external reference, not included: other.yaml#/Thing)"]


def test_missing_file():
    with pytest.raises(SpecError, match="not found"):
        load_spec(FIXTURES / "nope.json")


def test_invalid_content(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("- just\n- a list\n")
    with pytest.raises(SpecError, match="object"):
        load_spec(bad)
