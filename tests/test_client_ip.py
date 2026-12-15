"""Client-IP resolution behind proxies: forwarding headers must only count from trusted proxies."""
import os, sys, types, unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_service(*argv, env=None):
    os.environ["WRIST01_ENV_FILE"] = os.devnull            # never pick up a developer's .env in tests
    for k in ("WRIST01_SECRET", "WRIST01_STATIC_TOKEN", "WRIST01_TURNSTILE_SECRET", "WRIST01_TURNSTILE_SITEKEY"):
        os.environ.pop(k, None)
    os.environ.update(env or {"WRIST01_SECRET": "x" * 40})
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


class RequestLog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_service()

    def test_query_string_and_job_ids_are_cut(self):
        f = self.m.log_path
        self.assertEqual(f("/jobs/AAAAAAAAAAAAAAAAAAAAAA"), "/jobs/:id")
        self.assertEqual(f("/setup?token=secret#x"), "/setup")
        self.assertEqual(f("/jobs"), "/jobs")
        self.assertEqual(len(f("/" + "a" * 500)), 80)

    def test_path_cannot_break_the_line(self):
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.m.audit("request", "1.2.3.4", method="GET", path="/a b\nev=fake/x", status=200)
        out = buf.getvalue()
        self.assertEqual(len(out.splitlines()), 1)           # no new line
        self.assertEqual(out.count("ev="), 1)                # no smuggled field
        self.assertIn("path=/a_b_ev_fake/x", out)


class AuditLog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load_service()

    def lines(self, fn):
        import contextlib, io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn()
        return buf.getvalue().splitlines()

    def test_line_has_only_the_fixed_fields(self):
        out = self.lines(lambda: self.m.audit("job_accepted", "203.0.113.9", "abcDEF123", seconds=8.2))
        self.assertEqual(len(out), 1)
        self.assertRegex(out[0], r"^ts=\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ ev=job_accepted ip=203\.0\.113\.9 tid=abcDEF123 seconds=8\.2$")

    def test_values_cannot_inject_lines_or_fields(self):
        out = self.lines(lambda: self.m.audit("ev x\nev=fake", "1.2.3.4 ev=evil\n", "t\r\nid", why="a b\nc=d"))
        self.assertEqual(len(out), 1)                       # one line, no matter what the values contain
        self.assertNotIn("\n", out[0])
        self.assertEqual(len(out[0].split(" ")), 5)         # ts, ev, ip, tid, why: nothing a client sent became a field
        self.assertEqual(out[0].count("ev="), 1)

    def test_denials_are_throttled_per_event_and_address_with_a_count(self):
        m = self.m
        m._audit_seen.clear()
        first = self.lines(lambda: m.audit("auth_failed", "198.51.100.7", throttle=True, where="job"))
        again = self.lines(lambda: [m.audit("auth_failed", "198.51.100.7", throttle=True, where="job") for _ in range(5)])
        other = self.lines(lambda: m.audit("auth_failed", "198.51.100.8", throttle=True, where="job"))
        self.assertEqual((len(first), len(again), len(other)), (1, 0, 1))
        m._audit_seen[("auth_failed", "198.51.100.7")][0] -= 61          # a minute later: line again, with the count
        later = self.lines(lambda: m.audit("auth_failed", "198.51.100.7", throttle=True, where="job"))
        self.assertEqual(len(later), 1)
        self.assertTrue(later[0].endswith("suppressed=5"), later[0])

    def test_can_be_turned_off(self):
        m = load_service("--no-audit-log")
        self.assertEqual(self.lines(lambda: m.audit("register_ok", "1.2.3.4")), [])


class StaticTokenMode(unittest.TestCase):
    TOKEN = "fixed-token-for-my-own-server-0123456789"

    def test_only_the_fixed_token_is_accepted(self):
        m = load_service(env={"WRIST01_STATIC_TOKEN": self.TOKEN})        # no WRIST01_SECRET, no Turnstile keys
        self.assertTrue(m.STATIC_ONLY)
        self.assertEqual(m.verify_token("Bearer " + self.TOKEN), "static")
        for bad in ("", "Bearer ", "Bearer wrong", "Bearer " + self.TOKEN + "x", "Bearer " + self.TOKEN[:-1],
                    "Basic " + self.TOKEN, self.TOKEN):
            self.assertIsNone(m.verify_token(bad), bad)

    def test_signed_tokens_do_not_work_without_a_secret(self):
        pub = load_service(env={"WRIST01_SECRET": "x" * 40, "WRIST01_TURNSTILE_SECRET": "s", "WRIST01_TURNSTILE_SITEKEY": "k"})
        signed = pub.issue_token()
        self.assertIsNotNone(pub.verify_token("Bearer " + signed))
        solo = load_service(env={"WRIST01_STATIC_TOKEN": self.TOKEN})
        self.assertIsNone(solo.verify_token("Bearer " + signed))

    def test_both_modes_together(self):
        m = load_service(env={"WRIST01_SECRET": "y" * 40, "WRIST01_STATIC_TOKEN": self.TOKEN,
                              "WRIST01_TURNSTILE_SECRET": "s", "WRIST01_TURNSTILE_SITEKEY": "k"})
        self.assertFalse(m.STATIC_ONLY)
        self.assertEqual(m.verify_token("Bearer " + self.TOKEN), "static")
        self.assertIsNotNone(m.verify_token("Bearer " + m.issue_token()))

    def test_weak_or_odd_tokens_are_refused_at_start(self):
        for bad in ("short", "has space in it and is long enough 1234", "ümlaut-token-that-is-long-enough-1234"):
            with self.assertRaises(SystemExit):
                load_service(env={"WRIST01_STATIC_TOKEN": bad})


if __name__ == "__main__":
    unittest.main()
