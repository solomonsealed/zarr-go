# Contributing to zarr-go

Use the Go version in [go.mod](go.mod). The [quick start](README.md#quick-start)
shows how to create and open an array. For concrete changes, start with
[`ExampleReadInto`](example_test.go#L153) for caller-owned buffers and
[`ExampleArray_Set_sharded`](example_test.go#L138) for sharded writes.

## Run the checks

From a clean checkout, run the shared offline check.

```sh
./scripts/check
```

It checks formatting, module tidiness and vet, then runs Go tests under the
race detector. The Go suite replays the committed Python fixtures without
requiring Python. When changing interoperability or recordings, follow the
[live Zarr Python instructions](consistency/README.md#running) and explain
any fixture changes in the PR. The [scheduled fuzz workflow](.github/workflows/fuzz.yml)
runs longer fuzz sessions. See [Testing](README.md#testing) for local reproduction.

## Review a change

- For APIs, document usable zero values, buffer ownership, allocation limits,
  and what callers can use concurrently. Exercise the public paths that change.
- For stores, check absent keys, context cancellation, and typed range errors
  such as `*RangeError`. For a rejected write, reopen the existing metadata
  and verify that earlier data remains readable.
- Target `main` for independent PRs. Target the parent branch for a dependent
  PR and say which PR merges first. After the parent lands, recheck the base,
  incremental diff, and tests. For changes spanning repos, link the provider
  PR and test the consumer with a fetchable module version and `GOWORK=off`.

## Prepare a release candidate

Record the candidate commit, Go version, tested platforms, dependency and
migration notes, and compatibility results. Include a downstream check or
explain why one does not apply. For example, pin the candidate in a disposable
[icezarr](https://github.com/solomonsealed/icechunk-go/tree/main/icezarr)
consumer with `GOWORK=off` and exercise the affected read or write path.
