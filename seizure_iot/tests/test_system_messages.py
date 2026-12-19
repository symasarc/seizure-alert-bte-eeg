import pytest

from seizure_iot.system import messages as m


def test_roundtrip_all_types():
    samples = [m.Alarm("p7", t_dev=123.0, prob=0.8, threshold=0.5), m.Heartbeat("p7", prob_max=0.2),
               m.Conn("p7", state="offline"), m.Config("p7", threshold=0.62, version=3, reason="feedback"),
               m.Incident("p7", n_alarms=2, alarm_ids=["a", "b"]), m.Ack("p7", incident_id="x", by="anne"),
               m.Feedback("p7", incident_id="x", label="false"),
               m.Summary("p7", t_start=0, t_end=3600, thresholds=[0.1, 0.2], edges=[[1.0, 2.0], [2.0]])]
    for msg in samples:
        back = m.decode(msg.topic, msg.to_json())
        assert back == msg and type(back) is type(msg)


def test_topics_and_flags():
    assert m.Alarm("p1").topic == "patient/p1/alarm"
    assert m.parse_topic("patient/p1/config") == ("p1", "config")
    assert m.Config.RETAIN and m.Conn.RETAIN and not m.Alarm.RETAIN
    assert m.Alarm.QOS == 1 and m.Heartbeat.QOS == 0


def test_rejects_bad_messages():
    msg = m.Alarm("p1")
    with pytest.raises(ValueError):
        m.decode("patient/p2/alarm", msg.to_json())
    with pytest.raises(ValueError):
        m.decode("other/p1/alarm", msg.to_json())
    with pytest.raises(ValueError):
        m.Alarm.from_json(msg.to_json().replace('"v":1', '"v":9'))
