"""Client-IP resolution behind proxies: forwarding headers must only count from trusted proxies."""
import os, sys, types, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_service(*argv):
    os.environ["ARM01_SECRET"] = "x" * 40
    sys.argv = ["service.py", "--dev-register", *argv]
    path = os.path.join(ROOT, "service.py")
    src = open(path, encoding="utf-8").read()
    src = src[:src.index("class Server(ThreadingHTTPServer)")]      # definitions only, no server start
    m = types.ModuleType("svc")
    m.__file__ = path
    exec(compile(src, path, "exec"), m.__dict__)
    return m


class ClientIp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_service("--trusted-proxies", "10.0.0.0/8,127.0.0.1/32,2001:db8::/32")

    def ip(self, peer, **headers):
        return self.m.resolve_client_ip(peer, headers, self.m.TRUSTED, self.m.IP_HEADERS)

    def test_direct_client_cannot_forge_headers(self):
        self.assertEqual(self.ip("203.0.113.9"), "203.0.113.9")
        self.assertEqual(self.ip("203.0.113.9", **{"CF-Connecting-IP": "1.2.3.4"}), "203.0.113.9")
        self.assertEqual(self.ip("203.0.113.9", **{"X-Forwarded-For": "1.2.3.4"}), "203.0.113.9")

    def test_trusted_proxy_cf_header(self):
        self.assertEqual(self.ip("10.1.2.3", **{"CF-Connecting-IP": "198.51.100.7"}), "198.51.100.7")

    def test_xff_chain_skips_own_proxies_and_ignores_forged_entries(self):
        self.assertEqual(self.ip("10.1.2.3", **{"X-Forwarded-For": "198.51.100.7, 10.9.9.9"}), "198.51.100.7")
        self.assertEqual(self.ip("10.1.2.3", **{"X-Forwarded-For": "6.6.6.6, 198.51.100.7, 10.9.9.9"}), "198.51.100.7")

    def test_garbage_or_missing_header_falls_back_to_peer(self):
        self.assertEqual(self.ip("10.1.2.3", **{"CF-Connecting-IP": "not-an-ip"}), "10.1.2.3")
        self.assertEqual(self.ip("10.1.2.3"), "10.1.2.3")

    def test_ipv6_clients_share_one_limit_per_64(self):
        self.assertEqual(self.ip("127.0.0.1", **{"CF-Connecting-IP": "2a02:1234:5678:9abc::1"}), "2a02:1234:5678:9abc::1")
        self.assertEqual(self.m.limit_key("2a02:1234:5678:9abc::1"), self.m.limit_key("2a02:1234:5678:9abc:ffff::2"))
        self.assertEqual(self.m.limit_key("198.51.100.7"), "198.51.100.7")


if __name__ == "__main__":
    unittest.main()
