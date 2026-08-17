# Security policy

[简体中文](SECURITY.zh-CN.md)

## Supported versions

Security fixes are provided for the latest minor release on the `main` branch.
Older releases may receive a mitigation note but are not guaranteed a patch.

| Version | Supported |
| --- | --- |
| 1.2.x | Yes |
| 1.1.x and older | No |

## Reporting a vulnerability

Do not open a public issue. Use GitHub's **Report a vulnerability** private security
advisory for this repository. Include the affected version, deployment model,
reproduction steps, impact, logs with credentials removed, and a suggested
mitigation when available.

Maintainers will acknowledge a valid report within seven days, coordinate a fix
and disclosure window, and credit the reporter unless anonymity is requested.

## Deployment boundary

- The default listener is loopback. Use a random access token and TLS proxy before
  exposing the application to a network.
- Never commit `.env`, stream credentials, tokens, customer media, model weights,
  or device calibration data.
- Run the web process without root privileges and grant only necessary `video` and
  `dialout` group access.
- Use one WSGI worker because cameras and serial ports are exclusive resources.
- Software E-stop and stale-command handling do not replace a physical E-stop,
  mechanical isolation, limits, or power removal.
