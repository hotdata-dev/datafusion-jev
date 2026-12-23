//! End-to-end tests against the real Jev service. They cost a few tokens, so
//! they are ignored by default. Run them with:
//!
//! ```sh
//! TYPESAFE_API_KEY=... cargo test --test live -- --ignored
//! ```
use async_trait::async_trait;
use datafusion::{
    arrow::array::{Array, AsArray, RecordBatch},
    arrow::datatypes::Float64Type,
    prelude::SessionContext,
};
use datafusion_jev::{JevClient, RequestError};
use serde_json::Value;
use std::sync::Arc;

struct Live {
    http: reqwest::Client,
    key: String,
}
// Hand-written so the API key can never be printed.
impl std::fmt::Debug for Live {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Live")
    }
}
#[async_trait]
impl JevClient for Live {
    async fn request(&self, body: Value) -> Result<Value, RequestError> {
        let response = self
            .http
            .post("https://api.typesafe.ai/v1/systemone")
            .bearer_auth(&self.key)
            .json(&body)
            .send()
            .await
            .map_err(|_| RequestError::Unavailable)?;
        let status = response.status();
        if status.as_u16() == 429 || status.is_server_error() {
            return Err(RequestError::Unavailable);
        }
        if !status.is_success() {
            return Err(RequestError::Fatal(format!("HTTP {}", status.as_u16())));
        }
        response
            .json()
            .await
            .map_err(|_| RequestError::Fatal("response was not JSON".into()))
    }
}

const TICKETS: &str = "(VALUES \
    ('You charged my card twice this month. Refund the duplicate payment.'), \
    ('There is a small typo in the footer of your pricing page.')) t(body)";

async fn query(model: Option<&str>, sql: &str) -> RecordBatch {
    let key = std::env::var("TYPESAFE_API_KEY").expect("set TYPESAFE_API_KEY");
    let client = Arc::new(Live {
        http: reqwest::Client::new(),
        key,
    });
    let ctx = SessionContext::new();
    match model {
        Some(model) => datafusion_jev::register_with_model(&ctx, client, model),
        None => datafusion_jev::register(&ctx, client),
    }
    let batches = datafusion_jev::sql(&ctx, sql)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    datafusion::arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap()
}
fn floats(batch: &RecordBatch, column: &str) -> Vec<f64> {
    let array = batch.column_by_name(column).unwrap();
    assert_eq!(array.null_count(), 0, "{column} has NULLs: request failed");
    array.as_primitive::<Float64Type>().values().to_vec()
}

/// Two rows share one request, so this exercises the batched request shape
/// (object `state`, structured `instructions`) and all three answer types.
#[tokio::test]
#[ignore = "calls the real Jev service; needs TYPESAFE_API_KEY"]
async fn batched_noul_choice_and_score() {
    let sql = format!(
        "SELECT body, refund, c.choice AS topic, c.confidence AS confidence, s.score AS severity \
         FROM (SELECT body, \
             prompt_jev(body, 'Is the customer asking for a refund?') AS refund, \
             prompt_jev(body, 'What is this about?', choice := [ \
                 {{label: 'billing', description: 'Payments, invoices, and refunds'}}, \
                 {{label: 'website', description: 'Website content and wording'}}]) AS c, \
             prompt_jev(body, 'How severe is the problem for the customer?', \
                 score := ['trivial', 'moderate', 'serious']) AS s \
           FROM {TICKETS}) ORDER BY body DESC"
    );
    // Rows, in order: the double charge, then the typo.
    let batch = query(None, &sql).await;
    assert_eq!(batch.num_rows(), 2);

    let refund = floats(&batch, "refund");
    assert!(refund[0] > 0.5 && refund[1] < 0.5, "refund: {refund:?}");

    let topic = batch.column_by_name("topic").unwrap().as_string::<i32>();
    assert_eq!((topic.value(0), topic.value(1)), ("billing", "website"));
    assert!(
        floats(&batch, "confidence")
            .iter()
            .all(|c| (0.0..=1.0).contains(c))
    );

    let severity = floats(&batch, "severity");
    assert!(severity[0] > severity[1], "severity: {severity:?}");
}

/// A single row uses the plain-string request shape, here with a pinned model.
#[tokio::test]
#[ignore = "calls the real Jev service; needs TYPESAFE_API_KEY"]
async fn single_row_with_pinned_model() {
    let batch = query(
        Some("jev-1.14.0"),
        "SELECT prompt_jev('Please cancel my subscription today.', \
             'Is the customer asking to cancel?') AS p",
    )
    .await;
    let p = floats(&batch, "p");
    assert!(p[0] > 0.5, "p: {p:?}");
}
