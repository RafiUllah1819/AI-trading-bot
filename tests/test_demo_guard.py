from goldbot.domain import AccountSnapshot
from goldbot.safety.demo_guard import DemoAccountGuard


def account(**changes: object) -> AccountSnapshot:
    values = {
        "login": 12345678,
        "server": "Broker-Demo",
        "trade_mode": 0,
        "trade_allowed": True,
        "trade_expert": True,
        "balance": 10_000.0,
        "equity": 10_000.0,
        "currency": "USD",
    }
    values.update(changes)
    return AccountSnapshot(**values)  # type: ignore[arg-type]


def test_real_account_is_rejected_even_when_server_name_says_demo() -> None:
    guard = DemoAccountGuard([12345678], ["Broker-Demo"])
    result = guard.inspect_for_execution(account(trade_mode=2))
    assert not result.allowed
    assert "not DEMO" in " ".join(result.reasons)


def test_allowlists_are_mandatory_for_future_execution() -> None:
    result = DemoAccountGuard([], []).inspect_for_execution(account())
    assert not result.allowed
    assert len(result.reasons) == 2


def test_exact_demo_account_and_allowlists_pass() -> None:
    result = DemoAccountGuard([12345678], ["Broker-Demo"]).inspect_for_execution(account())
    assert result.allowed
    assert result.reasons == ()


def test_server_mismatch_is_rejected() -> None:
    result = DemoAccountGuard([12345678], ["Other-Demo"]).inspect_for_execution(account())
    assert not result.allowed
    assert "server" in " ".join(result.reasons)
