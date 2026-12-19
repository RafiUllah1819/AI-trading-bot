from __future__ import annotations

from collections.abc import Collection

from goldbot.domain import AccountSnapshot, GuardResult

# MetaTrader 5 ENUM_ACCOUNT_TRADE_MODE: demo=0, contest=1, real=2.
MT5_TRADE_MODE_DEMO = 0


class DemoAccountGuard:
    """Fail-closed account policy for the future execution boundary."""

    def __init__(
        self,
        allowed_logins: Collection[int],
        allowed_servers: Collection[str],
    ) -> None:
        self._allowed_logins = frozenset(allowed_logins)
        self._allowed_servers = frozenset(allowed_servers)

    def inspect(self, account: AccountSnapshot | None) -> GuardResult:
        reasons: list[str] = []
        if account is None:
            return GuardResult(False, ("MT5 account information is unavailable",))
        if account.trade_mode != MT5_TRADE_MODE_DEMO:
            reasons.append("MT5 numeric trade mode is not DEMO")
        if not account.trade_allowed:
            reasons.append("account trading permission is disabled")
        if not account.trade_expert:
            reasons.append("expert/automated trading permission is disabled")
        return GuardResult(not reasons, tuple(reasons))

    def inspect_for_execution(self, account: AccountSnapshot | None) -> GuardResult:
        base = self.inspect(account)
        reasons = list(base.reasons)
        if account is None:
            return GuardResult(False, tuple(reasons))
        if not self._allowed_logins:
            reasons.append("demo login allowlist is not configured")
        elif account.login not in self._allowed_logins:
            reasons.append("account login is not allowlisted")
        if not self._allowed_servers:
            reasons.append("demo server allowlist is not configured")
        elif account.server not in self._allowed_servers:
            reasons.append("account server is not allowlisted")
        return GuardResult(not reasons, tuple(reasons))
