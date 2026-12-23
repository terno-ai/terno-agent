"""Which URLs the browser may load.

Checked before every navigation and on every request the browser makes
(``context.route``), so a page cannot reach a blocked address through a
link, a script or a sub-resource either. Standard library only.

Always blocked: non-http(s) schemes such as ``file:`` and ``chrome:``, and
cloud metadata / link-local addresses (169.254.0.0/16). Loopback and private
networks are blocked unless ``allow_localhost`` is set. Optional allow and
block lists match a domain and its subdomains.

Known gap: a hostname is resolved once and cached, so a DNS answer that
changes later (DNS rebinding) is not re-checked.
"""

from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import urlsplit

_METADATA_HOSTS = frozenset({
    "metadata.google.internal", "metadata", "169.254.169.254", "fd00:ec2::254",
    "100.100.100.200",
})
_LINK_LOCAL = (ipaddress.ip_network("169.254.0.0/16"), ipaddress.ip_network("fe80::/10"))


@dataclass(frozen=True)
class UrlPolicy:
    allow_localhost: bool = False
    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()

    def check(self, url: str) -> str | None:
        """Why ``url`` is blocked, or ``None`` when it may load."""
        if url == "about:blank":
            return None
        parts = urlsplit(url)
        scheme = parts.scheme.lower()
        if scheme not in ("http", "https"):
            return f"{scheme or 'that'}: URLs are not allowed"
        host = (parts.hostname or "").lower().rstrip(".")
        if not host:
            return "the URL has no host"
        if host in _METADATA_HOSTS:
            return "cloud metadata addresses are blocked"
        if _matches(host, self.blocked_domains):
            return f"{host} is on the blocked domain list"
        if self.allowed_domains and not _matches(host, self.allowed_domains):
            return f"{host} is not on the allowed domain list"
        for ip in _addresses(host):
            if any(ip in net for net in _LINK_LOCAL):
                return "link-local and metadata addresses are blocked"
            if not self.allow_localhost and (ip.is_loopback or ip.is_private or ip.is_unspecified):
                return (
                    f"{host} is a local or private network address "
                    "(set TERNO_BROWSER_ALLOW_LOCALHOST=true to allow it)"
                )
        return None


def _matches(host: str, domains: tuple[str, ...]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


@lru_cache(maxsize=1024)
def _addresses(host: str) -> tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, ...]:
    try:
        return (ipaddress.ip_address(host),)
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return ()  # unresolvable: the browser will fail to load it anyway
    found = []
    for info in infos:
        try:
            found.append(ipaddress.ip_address(info[4][0].split("%")[0]))
        except ValueError:
            continue
    return tuple(found)
