# Security

Please report a security problem privately: on GitHub, open the **Security** tab and choose **Report a vulnerability**. Please don't open a public issue for it.

A patch runs as the user who started the grader. That is a known limit, described in the [README](README.md#security-read-this-before-you-train), so run the grader as a separate user with no credentials. Reports about reaching the reward server without its token, leaking the API token, or a new way to score without fixing the code are especially useful.
