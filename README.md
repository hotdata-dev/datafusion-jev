# datafusion-jev

[![CI](https://github.com/hotdata-dev/datafusion-jev/actions/workflows/ci.yml/badge.svg)](https://github.com/hotdata-dev/datafusion-jev/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Ask questions about your text from DataFusion SQL. `prompt_jev` sends each row to
the [Jev](https://docs.typesafe.ai) inference service and returns a typed answer:
a probability, a choice from a list, or a score on a scale.

```sql
SELECT id,
       prompt_jev(body, 'What is this about?',
           choice := ['billing', 'technical', 'sales']) AS topic
FROM tickets
WHERE prompt_jev(body, 'Is this urgent?') > 0.8;
```

Works with DataFusion 56. This is an early release, so the interface can still
change.

## Setup

```toml
[dependencies]
datafusion-jev = { git = "https://github.com/hotdata-dev/datafusion-jev", tag = "v0.1.0" }
```

You need a Jev API key from the [TypeSafe console](https://console.typesafe.ai/keys).

**1. Implement `JevClient`** with your own HTTP library. POST the body as JSON to
`https://api.typesafe.ai/v1/systemone` with `Authorization: Bearer <API key>`.

```rust
use datafusion_jev::{JevClient, RequestError};

#[derive(Debug)]              // must not print the API key
struct MyClient { /* http client, api key */ }

#[async_trait::async_trait]
impl JevClient for MyClient {
    async fn request(&self, body: serde_json::Value) -> Result<serde_json::Value, RequestError> {
        //   2xx                 -> Ok(parsed JSON)
        //   429 / 5xx / network -> Err(RequestError::Unavailable)   (retried)
        //   anything else       -> Err(RequestError::Fatal(reason))  (fails the query)
        todo!()
    }
}
```

**2. Register it** once per session.

```rust
let ctx = SessionContext::new();
datafusion_jev::register(&ctx, Arc::new(MyClient::new()));
```

`register` uses the `jev-latest` alias. Answers can shift when the alias moves to
a new release, so pin a version if you rely on thresholds such as `> 0.8`:

```rust
datafusion_jev::register_with_model(&ctx, Arc::new(MyClient::new()), "jev-1.14.0");
```

**3. Run queries with `datafusion_jev::sql`** in place of `ctx.sql`. Plain
`ctx.sql` cannot parse the `prompt_jev` options.

```rust
let df = datafusion_jev::sql(&ctx, "SELECT prompt_jev(body, 'Is this urgent?') FROM tickets").await?;
```

`sql_with_options` takes DataFusion's `SQLOptions`. If you parse SQL yourself,
call `datafusion_jev::rewrite` on the statement before planning it.

## Writing queries

`prompt_jev(text, 'question', options...)`. The text can be any text column or
expression. The question and all options must be literals.

| Form | Returns |
|---|---|
| `prompt_jev(body, 'Is this urgent?')` | `DOUBLE`, the probability of yes, 0 to 1 |
| `prompt_jev(body, 'Topic?', choice := ['billing', 'sales'])` | struct: `choice`, `confidence`, `probabilities` |
| `prompt_jev(body, 'Severity?', score := ['low', 'medium', 'high'])` | struct: `score`, `confidence`, `probabilities` |

- **`choice`** takes 2 to 255 unique labels. `probabilities` is a list of
  `{value, probability}`, in the order you listed the options.
- **`score`** takes 2 to 10 levels, lowest first. `score` is the expected position
  on the scale: with three levels, 0 is low, 2 is high, and 1.5 is between medium
  and high. `probabilities` is a list of `{index, value, probability}`.
- **Descriptions.** Any option can be `{label: '...', description: '...'}` instead
  of a plain string. For a yes/no question, describe the two answers with
  `noul := [{label: 'true', description: '...'}, {label: 'false', description: '...'}]`.
- **`batch_size := n`** sets the rows per request: 1 to 64, default 32. Rows in one
  request share context. Use `batch_size := 1` to judge each row in isolation.

Read struct fields with dot syntax, for example `topic.choice`.

## Behaviour

- **Where it works.** `SELECT`, `WHERE`, `ORDER BY`, `GROUP BY`, `HAVING`, window
  clauses, and join conditions. A call in a join condition must use columns from
  one side only.
- **Filters run first.** Rows removed by ordinary `WHERE` conditions are never
  sent to the service.
- **Fewer requests.** NULL text returns NULL without a request. Repeated text and
  repeated identical calls are asked once.
- **No caching.** Every query calls the service again.
- **Failures.** Each request is tried three times with a 30-second timeout. If
  all tries fail, the affected rows return NULL. Bad credentials, invalid
  options, or a malformed reply fail the query.
- **Concurrency.** At most eight requests are in flight per registered client.
  Cancelling a query cancels its requests.
- **Limits.** Text up to 64 KiB per row after JSON encoding; longer text fails
  the query. Questions up to 4,000 characters, labels 256, descriptions 1,024.
- **Dialects.** The syntax needs DataFusion's default dialect or DuckDB.

## Compatibility

The SQL interface follows a subset of MotherDuck's `prompt_jev`. Not implemented
yet:

- `multiple_choice := ...`
- `box := ...` and image input
- `questions := ...`
- `model := ...` in SQL; use `register_with_model` instead

## Contributing

Contributions are welcome. Report bugs and request features in
[issues](https://github.com/hotdata-dev/datafusion-jev/issues), and open one
before starting a larger change. The unimplemented items above are good places
to start.

Before you open a pull request, run:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

These tests use a mock service, so you do not need an API key. Two end-to-end
tests call the real service and are skipped by default:

```sh
TYPESAFE_API_KEY=... cargo test --test live -- --ignored
```

## License

[Apache License, Version 2.0](LICENSE)
