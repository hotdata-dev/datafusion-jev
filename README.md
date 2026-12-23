# datafusion-jev

[![CI](https://github.com/hotdata-dev/datafusion-jev/actions/workflows/ci.yml/badge.svg)](https://github.com/hotdata-dev/datafusion-jev/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Ask questions about your text from SQL. `prompt_jev` sends each row to the Jev
inference service and returns a typed answer: a probability, a choice from a list
you define, or a score on a scale you define.

Works with DataFusion 56. You bring the HTTP client and API key; the crate handles
the SQL syntax, batching, retries, and result types.

```sql
SELECT conversation_id,
       prompt_jev(transcript, 'Identify the customer''s main complaint',
           choice := [
               {label: 'billing', description: 'Payments, invoices, and refunds'},
               {label: 'technical', description: 'Errors, outages, and integrations'},
               {label: 'sales', description: 'Pricing and upgrades'},
               {label: 'account', description: 'Cancellations and account administration'}
           ]) AS classification
FROM customer_conversations;
```

## Setup

The crate is not on crates.io yet. Add it from Git:

```toml
[dependencies]
datafusion-jev = { git = "https://github.com/hotdata-dev/datafusion-jev" }
```

You also need a Jev API key from the [TypeSafe console](https://console.typesafe.ai/keys).
Then follow three steps.

**1. Provide the HTTP client.** Implement `JevClient` with whatever HTTP library
you already use. POST the request body as JSON to
`https://api.typesafe.ai/v1/systemone` with the header
`Authorization: Bearer <API key>`, and return the parsed JSON response. Keep the key on the server; it never appears in SQL.

```rust
use datafusion_jev::{JevClient, RequestError};

#[derive(Debug)]              // must not print the API key
struct MyClient { /* http client, api key */ }

#[async_trait::async_trait]
impl JevClient for MyClient {
    async fn request(&self, body: serde_json::Value) -> Result<serde_json::Value, RequestError> {
        // Send `body`. Map the outcome:
        //   2xx                 -> Ok(parsed JSON)
        //   429 / 5xx / network -> Err(RequestError::Unavailable)   (retried)
        //   other 4xx / other   -> Err(RequestError::Fatal(reason))  (fails the query)
        todo!()
    }
}
```

**2. Register it once per session.**

```rust
let ctx = SessionContext::new();
datafusion_jev::register(&ctx, Arc::new(MyClient::new()));
```

`register` uses the `jev-latest` alias, which moves when TypeSafe promotes a new
release. Answers and probabilities can shift between releases, so pin a version
if your queries rely on tuned thresholds such as `> 0.8`:

```rust
datafusion_jev::register_with_model(&ctx, Arc::new(MyClient::new()), "jev-1.14.0");
```

**3. Run queries through `datafusion_jev::sql`.**

```rust
let df = datafusion_jev::sql(&ctx, "SELECT prompt_jev(body, 'Is this urgent?') FROM tickets").await?;
```

Use this in place of `ctx.sql`. It accepts the same SQL and returns the same
`DataFrame`, and `sql_with_options` takes DataFusion's `SQLOptions` just like
`ctx.sql_with_options`. Plain `ctx.sql` does not understand the `prompt_jev`
options syntax and will fail on it.

If your application already parses SQL itself, call `datafusion_jev::rewrite` on
the parsed statement before planning it instead.

## Writing queries

`prompt_jev(text, 'question', options...)`. The text can be any column or
expression. The question and all options must be literals.

### Yes/no probability (default)

```sql
SELECT prompt_jev(body, 'Is the customer asking for a refund?') AS p FROM tickets
```

Returns a `DOUBLE` from 0 to 1. Use it directly in filters:

```sql
WHERE prompt_jev(body, 'Is this urgent?') > 0.8
```

Optionally describe what `true` and `false` mean:

```sql
noul := [{label: 'true', description: 'Explicitly requests money back'},
         {label: 'false', description: 'Anything else'}]
```

### Pick one option

```sql
SELECT prompt_jev(body, 'What is this about?', choice := ['billing', 'technical', 'sales']) AS c
FROM tickets
```

Returns a struct. Read its fields with dot syntax:

| Field | Type | Meaning |
|---|---|---|
| `c.choice` | `VARCHAR` | The selected label |
| `c.confidence` | `DOUBLE` | How sure the model is, 0 to 1 |
| `c.probabilities` | list of `{value, probability}` | One entry per option, in the order you listed them |

Two to 255 options. Labels must be unique. Each option can be a plain string or
`{label: '...', description: '...'}`.

### Score on a scale

```sql
SELECT prompt_jev(body, 'How severe is the problem?', score := ['low', 'medium', 'high']) AS s
FROM tickets
```

Returns a struct like `choice`, except the answer is a number:

| Field | Type | Meaning |
|---|---|---|
| `s.score` | `DOUBLE` | Expected position on the scale. With three levels, 0 = low, 2 = high, 1.5 = between medium and high |
| `s.confidence` | `DOUBLE` | How sure the model is, 0 to 1 |
| `s.probabilities` | list of `{index, value, probability}` | One entry per level, in order |

Two to 10 levels, listed from lowest to highest. `choice` and `score` cannot be
combined in one call.

### Batching

```sql
prompt_jev(body, 'question', batch_size := 8)
```

Up to 64 rows are sent per request, default 32. Rows in the same request share
context, which can occasionally influence answers. Use `batch_size := 1` when
each row must be judged in complete isolation.

## What to expect

- **NULL text** returns NULL without calling the service.
- **Repeated text** is asked once and the answer is copied to every matching row.
  Dedup works within each batch of up to 256 rows, so a constant like
  `prompt_jev('hello', ...)` costs about one request per 256 rows scanned.
- **Repeated calls** with identical arguments in one query are evaluated once.
  Reading several fields from one result does not repeat the request.
- **Anywhere in a query.** `prompt_jev` works in `SELECT`, `WHERE`, `ORDER BY`,
  `GROUP BY`, `HAVING`, window `OVER (...)` clauses, and join conditions. A call
  in a join condition must use columns from one side of the join only.
- **Filters run first.** Rows removed by `WHERE` are never sent to the service,
  including when the call sits inside a CTE or subquery. In a `WHERE` that
  combines ordinary conditions with `prompt_jev`, the ordinary conditions are
  applied before inference, so `WHERE region = 'eu' AND prompt_jev(...) > 0.8`
  only asks about the `eu` rows.
- **Limits.** Each row's text may be up to 64 KiB after JSON encoding. Longer text
  fails the query. Requests are capped at 256 KiB. Questions may be up to 4,000
  characters, labels 256, and descriptions 1,024.
- **Outages.** Each request is tried three times with a 30-second timeout and a
  short backoff between tries. This covers network errors, rate limits (429),
  and server errors including overload (529). If all tries fail, the affected
  rows return NULL and the query completes. Bad credentials, invalid options,
  or a malformed reply fail the query instead.
- **Concurrency.** At most eight requests are in flight at a time per registered
  client, across all queries.
- **Cancelling** a query cancels its in-flight requests.
- **No caching.** Every query calls the service again. Store results in a table
  when you want to reuse them.
- **Dialects.** The `:=` and `{label: ...}` syntax works with DataFusion's default
  dialect and with DuckDB. If your session is set to PostgreSQL or MySQL,
  `prompt_jev` queries fail with an error that says so.

Text columns may be `Utf8`, `LargeUtf8`, `Utf8View`, or dictionary-encoded.

## Compatibility

The SQL interface follows MotherDuck's public `prompt_jev` for the supported
subset. This is not MotherDuck code. Not implemented yet:

- `multiple_choice := ...`
- `box := ...` and image input
- `questions := ...` (several questions in one call), including its JSON form
- `model := ...` in SQL. Choose the model with `register_with_model` instead.

## How it works

`prompt_jev` is rewritten at parse time into a private async scalar function
whose options are a validated constant. Inference runs through DataFusion's
`AsyncScalarUDF`, so no blocking threads are involved. A physical optimizer rule
collapses repeated identical calls in one projection into a single evaluation.

Your application stays in charge of credentials, who may run paid inference,
endpoint configuration, and usage accounting.

## Project status

This is an early release (0.1). The SQL interface follows a preview feature, so
it can still change between versions. Pin a Git revision if you need stability.

## Getting help

- **Bugs and feature requests:** open an
  [issue](https://github.com/hotdata-dev/datafusion-jev/issues). For a bug,
  include the query, the DataFusion version, and the error message. Leave out
  API keys and private data.
- **Questions about Jev itself** (models, pricing, rate limits): see the
  [TypeSafe docs](https://docs.typesafe.ai).

## Contributing

Contributions are welcome, from typo fixes to new features. For anything larger
than a small fix, open an issue first so we can agree on the approach.

Good places to start are the items listed under [Compatibility](#compatibility)
as not implemented yet.

Before you open a pull request, run:

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

These tests run real DataFusion plans against a mock service. You do not need
network access, an API key, or a TypeSafe account to contribute. Add a test for
any behaviour you change; `tests/sql/` has examples to copy.

Two end-to-end tests call the real Jev service. They cost a few tokens, so
`cargo test` skips them, and CI runs them only after a change is merged. To run
them yourself:

```sh
TYPESAFE_API_KEY=... cargo test --test live -- --ignored
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
