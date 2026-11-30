import json
import time
from urllib import error, parse, request
from model import dataset


def get(url):
    with request.urlopen(url, timeout=5) as response:
        return json.load(response)


def wait(check):
    for _ in range(60):
        try:
            if check():
                return
        except (OSError, KeyError, IndexError, ValueError):
            pass
        time.sleep(2)
    raise RuntimeError("monitoring condition never reached")


def query(expression):
    url = "http://prometheus:9090/api/v1/query?" + parse.urlencode({"query": expression})
    return get(url)["data"]["result"]


def value(expression):
    return float(query(expression)[0]["value"][1])


def send(rows):
    for i in range(0, len(rows), 25):
        data = json.dumps({"instances": rows[i:i+25]}).encode()
        with request.urlopen(request.Request("http://model:8080/v1/models/synthetic-fraud:predict", data=data), timeout=5) as response:
            assert len(json.load(response)["predictions"]) == len(rows[i:i+25])


def active():
    return [a["labels"].get("feature") for a in get("http://prometheus:9090/api/v1/alerts")["data"]["alerts"] if a["state"] == "firing" and a["labels"]["alertname"] == "SyntheticFeatureDrift"]


wait(lambda: get("http://model:8080/healthz")["status"] == "ok")
wait(lambda: value("fraud_drift_window_ready") == 0)
baseline = [row for row, _ in dataset(42)[:200]]
shifted = [[min(1, row[0] + .35), row[1], row[2]] for row in baseline]
send(baseline)
wait(lambda: value("fraud_drift_windows_total") == 1 and value("max(fraud_feature_psi)") == 0)
assert not active()
try:
    request.urlopen(request.Request("http://model:8080/v1/models/synthetic-fraud:predict", data=b'{"instances":[[0.2,0.3,0.4],[]]}'), timeout=5)
except error.HTTPError as exc:
    assert exc.code == 400
    exc.close()
else:
    raise AssertionError("invalid batch accepted")
send(shifted)
wait(lambda: value("fraud_drift_windows_total") == 2 and active() == ["normalized_amount"])
assert value('fraud_feature_psi{feature="velocity"}') == 0
assert value('fraud_feature_psi{feature="distance"}') == 0
send(baseline)
wait(lambda: value("fraud_drift_windows_total") == 3 and value("max(fraud_feature_psi)") == 0 and not active())
assert value("fraud_drift_pending_rows") == 0 and value("fraud_invalid_requests_total") == 1
assert value("fraud_predictions_total") == 24
print("PASS: three 200-row windows; one feature alert fired then resolved; invalid batch excluded; 24 valid requests")
