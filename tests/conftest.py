# Tests marked ``menagerie`` download models of MuJoCo Menagerie
# (benchmarks/common/menagerie.py). They are deselected unless pytest runs with
# --menagerie, for example:
#
#     python -m pytest --menagerie -m menagerie tests/parity/test_mjcf_menagerie.py

import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--menagerie",
        action="store_true",
        help="run the tests marked menagerie, which download MuJoCo Menagerie models",
    )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if config.getoption("--menagerie"):
        return
    deselected = [item for item in items if item.get_closest_marker("menagerie")]
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = [item for item in items if not item.get_closest_marker("menagerie")]
