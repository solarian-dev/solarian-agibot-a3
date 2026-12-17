import pytest

from solarian_agibot_a3.common import ros


class FakeFuture:
    def __init__(self):
        self.answer = None

    def done(self):
        return self.answer is not None

    def result(self):
        return self.answer


class FakeClient:
    """With ``answer_on=(i, n)``, answers request ``i`` (0-based) once more than ``n`` are sent."""

    srv_name = "/fake/service"

    def __init__(self, available=True, answer=None, answer_on=None):
        self.available = available
        self.answer = answer
        self.answer_on = answer_on
        self.futures: list[FakeFuture] = []
        self.removed: list[FakeFuture] = []

    def wait_for_service(self, timeout_sec):
        return self.available

    def call_async(self, request):
        self.futures.append(FakeFuture())
        if self.answer_on is not None and len(self.futures) > self.answer_on[1]:
            self.futures[self.answer_on[0]].answer = self.answer
        return self.futures[-1]

    def remove_pending_request(self, future):
        self.removed.append(future)


class Header:
    stamp = None


@pytest.fixture(autouse=True)
def stamps(monkeypatch):
    stamps = iter(range(1000))
    monkeypatch.setattr(ros, "now_msg", lambda: next(stamps))


def test_a_late_answer_to_an_earlier_attempt_counts():
    # The first request is answered once the third is sent.
    client = FakeClient(answer="ok", answer_on=(0, 2))
    header = Header()

    assert ros.call(client, object(), header, attempts=5, timeout_s=0.01) == "ok"

    assert len(client.futures) == 3
    assert header.stamp == 2, "each attempt is stamped afresh"
    assert client.removed == client.futures[1:], "the unanswered ones are dropped"


def test_an_unavailable_service_times_out_before_sending():
    client = FakeClient(available=False)

    with pytest.raises(TimeoutError, match="/fake/service is not available"):
        ros.call(client, object(), Header())

    assert client.futures == []


def test_no_answer_times_out_after_every_attempt_and_drops_them():
    client = FakeClient()

    with pytest.raises(TimeoutError, match="did not answer in 3 attempts"):
        ros.call(client, object(), Header(), attempts=3, timeout_s=0.01, max_timeout_s=0.02)

    assert len(client.futures) == 3
    assert client.removed == client.futures
