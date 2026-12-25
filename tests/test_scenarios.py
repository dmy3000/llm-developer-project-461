from unittest.mock import Mock, patch

import httpx
import pytest

from scripts import run_scenarios as runner


def test_background_waits_for_current_turn(monkeypatch):
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    api = Mock()
    old = {"turn_id": "old", "kind": "background"}
    target = {"turn_id": "now", "kind": "background"}
    api.get.side_effect = [
        httpx.Response(200, json=messages, request=httpx.Request("GET", "http://test"))
        for messages in ([old], [old, target])
    ]
    assert runner.background(api, "s", "now") == target
    assert api.get.call_count == 2


def test_background_timeout(monkeypatch):
    monkeypatch.setattr(runner, "WAIT_SECONDS", 0)
    with pytest.raises(TimeoutError):
        runner.background(Mock(), "s", "now")


def test_scenario_metrics_use_actual_sources_and_only_generated_tokens(capsys):
    api, stand = Mock(), Mock()
    stand.get.return_value.raise_for_status.return_value.json.return_value = []
    turns = [{"audio": "a.wav", "source": "template", "wav": b"wav"} for _ in range(3)]

    def response(data):
        return httpx.Response(200, json=data, request=httpx.Request("GET", "http://test"))

    replies, journals = [], []
    for i, source in enumerate(["template", "generated", "generated"]):
        replies.append(
            response(
                dict(
                    session_id="scenario-s",
                    turn_id=str(i),
                    source=source,
                    text="ответ",
                    background_expected=False,
                )
            )
        )
        journals.append(
            response(
                dict(
                    source=source,
                    text="ответ",
                    score=0.5,
                    transcript="текст",
                    llm_tokens=[0, 10, 20][i],
                    latency_ms=dict(asr=1, route=2, llm=0, tts=0, total=[3, 5, 10][i]),
                )
            )
        )
    api.post.side_effect = replies
    api.get.side_effect = journals
    with patch.object(runner, "uuid4", return_value=Mock(hex="s")):
        runner.run(api, stand, [{"name": "тест", "turns": turns}])
    output = capsys.readouterr().out
    assert "Источники совпали: 1/3" in output and "Заготовки: 1/3 (33.33%)" in output
    assert "медиана 5.00 мс, максимум 10.00 мс" in output
    assert "ответ (n=2): 15.00" in output
