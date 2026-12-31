import pytest

from src.model_store import load_model, save_model


def test_save_and_load(tmp_path):
    save_model({"a": 1}, {"threshold": 0.5}, "v1", root=tmp_path)

    model, info = load_model("v1", root=tmp_path)

    assert model == {"a": 1}
    assert info == {"version": "v1", "threshold": 0.5}


def test_existing_version_is_not_overwritten(tmp_path):
    save_model({"a": 1}, {}, "v1", root=tmp_path)

    with pytest.raises(FileExistsError):
        save_model({"a": 2}, {}, "v1", root=tmp_path)