# Contributing

Bug reports, new tasks and pull requests are welcome.

**Adding a task:** follow [Adding a task](mobileenv/mobile-coding/README.md#adding-a-task). The code before the fix must score 0.0 and the fix 1.0, twice.

**Sending a change:** open an issue first for anything large. Add a test that fails without your change, then run the tests from the repository's top folder:

```sh
for t in mobileenv/tests/*_test.py; do python -I "$t" || break; done
python -I mobileenv/verifier.py check-tasks mobileenv/mobile-coding/tasks
```

Contributions are accepted under the [Apache-2.0 license](LICENSE), as its section 5 describes. There is no separate agreement to sign.
