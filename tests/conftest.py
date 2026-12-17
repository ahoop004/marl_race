import pytest


def pytest_collection_modifyitems(items):
    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        if any(str(value).startswith("cuda") for value in params.values()):
            item.add_marker(pytest.mark.gpu)
