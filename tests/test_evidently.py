import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def test_drift_report_on_shifted_sample():
    reference = pd.DataFrame({"amount": range(100)})
    current = pd.DataFrame({"amount": range(200, 300)})

    snapshot = Report([DataDriftPreset()]).run(
        reference_data=reference, current_data=current
    )
    metrics = snapshot.dict()["metrics"]
    assert any(
        metric["value"] == {"count": 1.0, "share": 1.0}
        for metric in metrics
    )
