# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `1.0.x` | Yes |
| `< 1.0` | No |

## Privacy-by-Construction Telemetry

Both the `cadence` Python library and the Chrome Manifest V3 `CADENCE Trace Recorder` enforce strict zero-PII invariants:

- Keystrokes are coarsened at capture time into structural `key_class` categories (`alnum`, `modifier`, `navigation_key`, `cursor_key`, `correction`, `whitespace`, `punctuation`); raw key tokens, typed text, clipboard contents, cookies, and URL query/fragment parameters are rejected by `cadence.trace.privacy.assert_privacy_clean`.
- Password and sensitive credential fields suppress timing and modifier metadata at capture time and in the background service worker sanitizer.
- `CADENCE Studio` binds exclusively to loopback (`127.0.0.1`) by default.

## Reporting a Vulnerability

Please report security or privacy vulnerabilities privately via [GitHub Security Advisories](https://github.com/appleweiping/CADENCE/security/advisories/new) rather than opening a public issue.
