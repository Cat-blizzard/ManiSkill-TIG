"""Check section selection before running costly simulations."""

import pytest

from benchmarks.report import main


@pytest.mark.parametrize(
    "selection", [[], ["usd-import"], ["usd_import", "wrong"], ["contact_frequency"]]
)
def test_only_requires_valid_sections_for_the_selected_suite(
    selection: list[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--suite", "quick", "--only", *selection])
    assert error.value.code == 2
