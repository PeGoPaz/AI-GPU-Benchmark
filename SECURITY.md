# Security Policy

## Supported versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1.0 | :x:                |

The project is pre-1.0. Security fixes land in the latest release only; older
versions are not backported.

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately instead, so it can be fixed before it is disclosed. Email
the details to **vl.rai@proton.me**. Include:

- which version and platform you found it on;
- steps to reproduce;
- any proof-of-concept or error output you have.

You will get an acknowledgement within a few days and a resolution or a
timeline as soon as one is known. If the issue is confirmed, you will be
credited when it is disclosed (unless you ask not to be).

## What counts as in scope

- anything that lets an untrusted input reach the benchmark, the report
  generator, the Prometheus endpoint, or the container entrypoint;
- the native sampler extension and anything it parses;
- dependency or supply-chain problems in what the tool installs or runs.

## What is out of scope

- a benchmark run the user started themselves on hardware they control;
- anything that already requires local code execution on the user's machine.
