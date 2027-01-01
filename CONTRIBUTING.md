# Contributing

## Pull requests

Send all changes as pull requests. Do not push to `main`.

## Gates

Each pull request must pass the gates in `.github/workflows/ci.yml`. Run the
same commands on your machine before you open the pull request:

```sh
mise run check
```

The `check` job of the workflow runs this command too, so both have the same
steps. The saved C results were made with `g++` 13.3 and glibc 2.39, as on Ubuntu
24.04. Other machines can give other bits. Two causes are known: a `g++` that uses
FMA instructions by default, and a processor for which glibc picks another `exp` or
`log`. In that case, run the gate on Ubuntu 24.04 and a processor with FMA. Do not
change the saved results.
The task stops at the first failure.

The crate supports only the latest stable Rust. After a new stable release, raise
`rust-version` in `Cargo.toml` and `fuzz/Cargo.toml`, and the version in the README.

## Port code

This project is a Rust port of LIBLINEAR (C++). Before you add or change port code:

1. Freeze a reference from the original C code. The reference holds the
   inputs and the outputs of the original.
2. Show that the Rust code gives the same outputs as the original, with the
   tolerance stated for each output.

A pull request that has no frozen reference and no parity result is not
accepted.

## Licence

Your contribution is licensed under BSD-3-Clause, the licence of this project.
