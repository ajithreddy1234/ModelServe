import os

import pytest


@pytest.mark.skipif(not os.getenv("TEST_MLFLOW"), reason="Enable MLflow round-trip in CI")
def test_registry(tmp_path, monkeypatch):
    import mlflow
    import pandas as pd
    from model import Bundle, Features, ROOT, SAMPLE, VERSIONS
    from register import main
    monkeypatch.chdir(tmp_path)
    # register.py packages source and dependency paths from the project directory.
    for name in ("model.py", "register.py", "requirements.txt"):
        (tmp_path/name).symlink_to(ROOT.parent/name)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/tracking.db")
    main()
    main()
    client = mlflow.MlflowClient()
    assert len(client.search_model_versions("name='ModelServe'")) == 2
    for version in VERSIONS:
        loaded = mlflow.pyfunc.load_model(f"models:/ModelServe@release-{version}")
        expected, _ = Bundle(ROOT/version).predict(Features(**SAMPLE))
        assert loaded.predict(pd.DataFrame([SAMPLE]))[0] == pytest.approx(expected)
